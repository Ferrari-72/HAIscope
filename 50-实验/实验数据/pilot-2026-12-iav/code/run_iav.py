"""Run Task 14 on the complete SocialTC test grid, or audit a single T case.

Use the Task 12 --manifest with an "edit" object (the Edit fields) in each
revision. If its Task 11 scope file uses another ID, supply "candidate_id".
"""

import argparse
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory

from hai import iav, llm, prompts, refs, scope as d10
from hai.guide import parse_guide
from hai.rules import neighbors
from hai.schemas import Edit, Guide, Outcome, RuleEntry
from run_base_grid import AGENTS, PILOT, cell_path, guide_path, ledger_by_hash, load_items, read_cell, write_atomic
from run_oracle import Job, WORLDS, load_manifest, old_version, read_world_job, w2_proxy_selection


K_VALUES = (10, 20, 40, 80)
SEEDS = range(200)
ALPHA = 0.05
METHODS = ("iav", "iav_noinfo", "text", "disagree", "flip", "random")
METRICS = ("regress", "fix", "s2_changes")
COMPONENTS = ("scope", "proxy_flip", "cat_hit", "sim", "old_disagree", "proxy_disagree")
KINDS = {"regress", "fix", "still_right", "still_wrong", "invalid"}
OutcomeSource = Mapping[str, Outcome] | Callable[[str, str], Outcome]


@dataclass(frozen=True)
class Case:
    world: str
    revision_id: str
    agent: str
    components: dict[str, dict[str, float]]
    outcomes: dict[str, Outcome]
    provenance: dict


def char_trigram_jaccard(left: str, right: str) -> float:
    left_grams = {left[i:i + 3] for i in range(len(left) - 2)}
    right_grams = {right[i:i + 3] for i in range(len(right) - 2)}
    union = left_grams | right_grams
    return len(left_grams & right_grams) / len(union) if union else 0.0


def _prepare(item_ids: Iterable[str], components: Mapping):
    ids = sorted(item_ids)
    if not ids or len(ids) != len(set(ids)) or components.keys() != set(ids):
        raise ValueError("Expected one component row for each distinct sample ID")
    columns = {name: {} for name in COMPONENTS}
    strata = {}
    for item_id in ids:
        row = components[item_id]
        if row.keys() != columns.keys():
            raise ValueError(f"{item_id}: expected all six IAV components")
        for name, value in row.items():
            if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{item_id}: invalid {name}: {value!r}")
            if name not in {"sim", "scope"} and value not in (0, 1):
                raise ValueError(f"{item_id}: invalid {name}: {value!r}")
            columns[name][item_id] = value
        strata[item_id] = "S1" if row["scope"] >= 0.5 or row["proxy_flip"] == 1 else "S2"
    return ids, strata, iav.scores(ids, **columns)


def _observed(source: OutcomeSource, item_id: str, reference: str, agent: str, revision_id: str | None):
    row = source(item_id, reference) if callable(source) else source[item_id]
    if (
        row.item_id != item_id or row.ref != reference or row.agent != agent
        or (revision_id is not None and row.revision_id != revision_id)
        or row.kind not in KINDS
    ):
        raise ValueError(f"{item_id}: outcome identity, reference or kind mismatch")
    return row


def _ranked_outcomes(ids, source, agent, revision_id):
    for item_id in ids:
        yield _observed(source, item_id, refs.get(item_id, "iav_verify"), agent, revision_id)


def _random_outcomes(ids, source, agent, revision_id):
    for item_id in ids:
        yield _observed(source, item_id, refs.get(item_id, "iav_verify"), agent, revision_id)


def _audit_outcomes(ids, source, agent, revision_id):
    for item_id in ids:
        yield _observed(source, item_id, refs.get(item_id, "iav_verify"), agent, revision_id)


def _events(rows, strata):
    counts = Counter(row.kind for row in rows)
    counts["s2_changes"] = sum(
        row.kind != "invalid" and row.old != row.new and strata[row.item_id] == "S2"
        for row in rows
    )
    return counts


@lru_cache(maxsize=8192)
def _estimate(prefix_count, samples):
    return iav.estimate(prefix_count, dict(samples), alpha=ALPHA)


def _audit_one(ids, strata, scores, source, *, agent, revision_id, k, seed, capture=False):
    prefix, audit = iav.prefix_audit(ids, scores["iav"], strata, k, seed)
    prefix_rows = list(_audit_outcomes(prefix, source, agent, revision_id))
    prefix_events = _events(prefix_rows, strata)
    population = Counter(strata.values())
    population.subtract(strata[item_id] for item_id in prefix)
    audit_rows = {
        h: list(_audit_outcomes(sample, source, agent, revision_id)) for h, sample in audit.items()
    }
    audit_events = {h: _events(rows, strata) for h, rows in audit_rows.items()}
    totals = {
        metric: {
            h: (population[h], len(rows), audit_events[h][metric])
            for h, rows in audit_rows.items() if metric != "s2_changes" or h == "S2"
        }
        for metric in METRICS
    }
    result = {
        "agent": agent, "revision_id": revision_id, "k": k, "seed": seed,
        "prefix": prefix, "audit": audit, "N_S2": sum(h == "S2" for h in strata.values()),
        "estimates": {
            metric: dict(_estimate(prefix_events[metric], tuple(totals[metric].items())))
            for metric in METRICS
        },
        "prefix_events": dict(prefix_events),
        "audit_events": {h: dict(counts) for h, counts in audit_events.items()},
        "audit_totals": totals,
    }
    if capture:
        result.update(
            strata=strata, iav_score=scores["iav"],
            observed=[
                asdict(row)
                for row in prefix_rows + [row for rows in audit_rows.values() for row in rows]
            ],
        )
    return result


def audit_sample(
    item_ids: Iterable[str], components: Mapping[str, Mapping[str, float]],
    outcomes: OutcomeSource, *, agent: str, k: int = 40, seed: int = 0,
    revision_id: str | None = None,
) -> dict:
    """Select and verify one audit. A callable supplies only selected outcomes.

    The callable receives (item_id, reference) after the logged reference read.
    All selected sample IDs, observed outcomes, stratum data and estimates are
    returned for the caller to persist.
    """
    ids, strata, scores = _prepare(item_ids, components)
    result = _audit_one(
        ids, strata, scores, outcomes, agent=agent, revision_id=revision_id, k=k, seed=seed,
        capture=True,
    )
    result["components"] = {item_id: dict(components[item_id]) for item_id in ids}
    return result


def _related_categories(edit: Edit, guide: Guide, rules: list[RuleEntry]) -> set[str]:
    categories = {
        label for label in guide.labels
        if label == edit.target_title or label in edit.text or label in edit.applies_when
    }
    categories.update(rule.category for rule in rules if rule.source_title == edit.target_title)
    ancestors = []
    for section in guide.sections:
        while ancestors and ancestors[-1].level >= section.level:
            ancestors.pop()
        if section.title == edit.target_title:
            categories.update(node.title for node in ancestors if node.title in guide.labels)
        ancestors.append(section)
    return neighbors(rules, categories)


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def _read_scope(path: Path, test, audit, world: str, edit: Edit, guide: str, ledger):
    identity = audit.get("scope_identity") if isinstance(audit, dict) else None
    if not isinstance(identity, dict):
        raise ValueError(f"{path}: missing or incompatible D10 scope identity")
    runtime = identity.get("runtime")
    binaries = identity.get("binary_sha256", {})
    if (
        audit.get("world") != world or identity.get("method") != "D10"
        or identity.get("model") != d10.MODEL or identity.get("endpoint") != d10.ENDPOINT
        or identity.get("parameters") != d10.PARAMS
        or identity.get("prompt_sha256") != hashlib.sha256(prompts.SCOPE_PROMPT.encode("utf-8")).hexdigest()
        or runtime not in ("cpu", "vulkan") or identity.get("gpu_layers") != (99 if runtime == "vulkan" else 0)
        or identity.get("threads") != 8 or identity.get("cache_reuse") != 256
        or identity.get("parallel") not in (2, 4) or type(identity.get("context")) is not int
        or identity["context"] <= 0 or not isinstance(binaries, dict) or "llama-server.exe" not in binaries
        or any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value)
               for value in (identity.get("gguf_sha256"), *binaries.values()))
    ):
        raise ValueError(f"{path}: missing or incompatible D10 scope identity")
    if audit.get("complete") is not True:
        raise ValueError(f"{world}: D10 scope audit is incomplete")
    evidence = {}
    for row in audit["scope"][path.stem]:
        item_id = row["item_id"]
        if item_id in evidence or row["valid"] is not True or row["method"] != "d10_logprobs":
            raise ValueError(f"{path}: invalid D10 scope audit for {item_id}")
        evidence[item_id] = row["request_hashes"]
    if evidence.keys() != test.keys():
        raise ValueError(f"{path}: D10 scope audit must cover exactly the test IDs")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != audit["scope_sha256"][path.stem]:
        raise ValueError(f"{path}: scope result differs from the D10 publication hash")
    scope = {}
    for line in raw.splitlines():
        row = json.loads(line)
        item_id, probability = row["item_id"], row["p"]
        if item_id in scope or item_id not in test or type(probability) not in (int, float) or not 0 <= probability <= 1:
            raise ValueError(f"{path}: invalid scope for {item_id}")
        if probability != _scope_probability(path, test[item_id], edit, guide, identity, evidence[item_id], ledger):
            raise ValueError(f"{path}: published D10 scope differs from the raw probability for {item_id}")
        scope[item_id] = probability
    if scope.keys() != test.keys():
        raise ValueError(f"{path}: scope is missing {len(test.keys() - scope.keys())} test rows")
    return scope


def _scope_probability(path, item, edit, guide, identity, hashes, ledger):
    if not isinstance(hashes, list) or len(hashes) not in (1, 2):
        raise ValueError(f"{path}: invalid D10 attempt count for {item.id}")
    probability = None
    for attempt, digest in enumerate(hashes):
        if probability is not None:
            raise ValueError(f"{path}: valid D10 scope was retried for {item.id}")
        job = d10.scope_job(edit, item, guide, attempt)
        request = {"identity": identity, **job}
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        if hashlib.sha256(canonical).hexdigest() != digest:
            raise ValueError(f"{path}: D10 request hash differs for {item.id}")
        cache = llm.RUNS_DIR / "cache" / digest[:2] / f"{digest}.json"
        source = ledger.get(digest, {})
        if (
            source.get("model") != d10.MODEL or source.get("cache_scope") != job["cache_scope"]
            or source.get("cost_cny") != 0 or cache.with_suffix(".request").read_bytes() != canonical
        ):
            raise ValueError(f"{path}: D10 cache or ledger differs for {item.id}")
        probability, _, _ = d10._score(json.loads(cache.read_bytes()))
    if probability is None:
        raise ValueError(f"{path}: invalid D10 logprobs after retry for {item.id}")
    return probability


def _read_case_outcomes(path, revision_id, old, new):
    outcomes = {agent: {} for agent in AGENTS}
    for raw in _read_jsonl(path):
        row = Outcome(**raw)
        previous, current = old[row.agent][row.item_id], new[row.agent][row.item_id]
        invalid = not (previous.valid and current.valid)
        if (
            row.revision_id != revision_id or row.item_id in outcomes[row.agent]
            or row.kind not in KINDS or (row.kind == "invalid") != invalid
            or (row.old, row.new) != (previous.label, current.label)
            or (row.old == row.new and row.kind in {"regress", "fix"})
        ):
            raise ValueError(f"{path}: invalid outcome for {row.agent}/{row.item_id}")
        outcomes[row.agent][row.item_id] = row
    if any(records.keys() != new[agent].keys() for agent, records in outcomes.items()):
        raise ValueError(f"{path}: expected one outcome per source annotation and Agent")
    return outcomes


def load_cases(path: Path, worlds=WORLDS) -> list[Case]:
    manifest = load_manifest(path, worlds)
    raw_manifest = json.loads(path.read_text(encoding="utf-8"))
    all_items = load_items()
    oracle_items = [item for item in all_items if item.split in {"dev", "test"}]
    test_items = [item for item in oracle_items if item.split == "test"]
    test = {item.id: item for item in test_items}
    ledger = ledger_by_hash()
    cases = []
    for world, (_, revisions) in manifest.items():
        selection = w2_proxy_selection(world, revisions)
        proxy_args = {"proxy_route": selection[1]["route"]} if selection else {}
        old_id = old_version(world)
        old_path = guide_path(old_id)
        old_bytes = old_path.read_bytes()
        guide_text = old_bytes.decode("utf-8")
        guide = parse_guide(guide_text, old_id)
        scope_audit = json.loads((PILOT / "runs/candidates" / f"{world}.json").read_bytes())
        rule_path = old_path.with_name("rules.json")
        rules = [RuleEntry(**row) for row in json.loads(rule_path.read_text(encoding="utf-8"))]
        if not rules or any(rule.category not in guide.labels for rule in rules):
            raise ValueError(f"{rule_path}: invalid world rule table")
        old = {agent: read_cell(old_id, agent, 0, all_items, old_bytes) for agent in AGENTS}
        proxy_before = Job(old_id, old_path, "PROXY", 0, **proxy_args)
        # The existing G-2 PROXY file covers dev and test. D9 PROXY jobs cover test.
        proxy_old_full = read_world_job(world, proxy_before, oracle_items)
        proxy_old = {item_id: proxy_old_full[item_id] for item_id in test}
        entries = raw_manifest[world]["revisions"]
        for revision, entry in zip(revisions, entries, strict=True):
            edit = Edit(**entry["edit"])
            if any(not isinstance(value, str) for value in asdict(edit).values()):
                raise ValueError(f"{revision.id}: expected Edit string fields")
            candidate = entry.get("candidate_id", revision.id)
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", candidate):
                raise ValueError(f"{revision.id}: invalid scope candidate ID")
            scope_path = PILOT / "results/scope" / f"{candidate}.jsonl"
            scope = _read_scope(scope_path, test, scope_audit, world, edit, guide_text, ledger)
            related = _related_categories(edit, guide, rules)
            proxy_after = Job(revision.id, revision.guide, "PROXY", 0, **proxy_args)
            proxy_new = read_world_job(world, proxy_after, oracle_items)
            jobs = {agent: Job(revision.id, revision.guide, agent, 0) for agent in AGENTS}
            new = {
                agent: read_world_job(world, job, oracle_items)
                for agent, job in jobs.items()
            }
            outcome_path = PILOT / "results/outcomes" / f"{revision.id}.jsonl"
            outcomes = _read_case_outcomes(outcome_path, revision.id, old, new)
            for agent in AGENTS:
                components = {
                    item_id: {
                        "scope": scope[item_id],
                        "proxy_flip": int(proxy_old[item_id].label != proxy_new[item_id].label),
                        "cat_hit": int(old[agent][item_id].label in related),
                        "sim": char_trigram_jaccard(item.text, edit.text),
                        "old_disagree": int(old["A"][item_id].label != old["B"][item_id].label),
                        "proxy_disagree": int(proxy_old[item_id].label != old[agent][item_id].label),
                    }
                    for item_id, item in test.items()
                }
                inputs = {
                    "old_guide": old_path, "rule_table": rule_path, "scope": scope_path,
                    "old_a": cell_path(old_id, "A", 0), "old_b": cell_path(old_id, "B", 0),
                    "proxy_old": proxy_before.path, "proxy_new": proxy_after.path,
                    "revision_guide": revision.guide, "new_agent": jobs[agent].path, "outcomes": outcome_path,
                    "items": PILOT / "data/socialtc.jsonl",
                }
                provenance = {
                    "inputs": {key: path.relative_to(PILOT).as_posix() for key, path in inputs.items()},
                    "edit": asdict(edit), "categories": sorted(related),
                }
                if selection:
                    provenance["inputs"]["proxy_route"] = selection[0].relative_to(PILOT).as_posix()
                    provenance["proxy_model"] = selection[1]["model"]
                cases.append(Case(
                    world, revision.id, agent, components,
                    {item_id: outcomes[agent][item_id] for item_id in test}, provenance,
                ))
    return cases


def _detection(rows, regress_truth):
    kinds = [row.kind for row in rows]
    regressions = kinds.count("regress")
    return {
        "regress": regressions,
        "fix": kinds.count("fix"),
        "invalid": kinds.count("invalid"),
        "found": int(regressions > 0) if regress_truth else None,
        "first": kinds.index("regress") + 1 if regressions else None,
    }


def _optional_stat(rows, key, statistic):
    values = [row[key] for row in rows if row[key] is not None]
    return statistic(values) if values else None


def _aggregate_detection(rows):
    counts = {metric: mean(row[metric] for row in rows) for metric in ("regress", "fix", "invalid")}
    return counts | {
        "found": _optional_stat(rows, "found", mean),
        "first": _optional_stat(rows, "first", median),
    }


def _json_line(handle, row):
    handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _run_case(case, trials):
    ids, strata, scores = _prepare(case.outcomes, case.components)
    truth = _events(list(case.outcomes.values()), strata)
    identity = {"world": case.world, "revision_id": case.revision_id, "agent": case.agent}
    for k in K_VALUES:
        for method in METHODS:
            for seed in SEEDS if method == "random" else (None,):
                if method == "random":
                    sample = iav.random_k(ids, k, seed)
                    rows = _random_outcomes(sample, case.outcomes, case.agent, case.revision_id)
                else:
                    sample = list(scores[method])[:k]
                    rows = _ranked_outcomes(sample, case.outcomes, case.agent, case.revision_id)
                result = _detection(rows, truth["regress"])
                _json_line(trials, identity | {
                    "type": "detection", "method": method, "k": k, "seed": seed,
                    "selected": sample, "metrics": result,
                })
        for seed in SEEDS:
            capture = k == 40 and seed == 0
            draw = _audit_one(
                ids, strata, scores, case.outcomes, agent=case.agent, revision_id=case.revision_id,
                k=k, seed=seed, capture=capture,
            )
            if capture:
                handoff = draw | {"world": case.world, "components": case.components, **case.provenance}
                draw = {key: value for key, value in draw.items() if key not in {"strata", "iav_score", "observed"}}
            _json_line(trials, identity | {"type": "estimation", **draw})
    _json_line(trials, identity | {"type": "truth", "counts": dict(truth)})
    return handoff


def _fmt(value, percent=False):
    if value is None:
        return "—"
    return f"{value:.2%}" if percent else f"{value:.2f}"


def _table(detection, estimation, case_count):
    keys = ("regress", "fix", "found", "first", "invalid")
    lines = [
        "# Table 3｜IAV", "",
        "| 方法 | k | 回归检出数 | 修复检出数 | 至少检出 1 条回归的比例 | 首条回归位置中位数 | 无效数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    summary = {key: _aggregate_detection(rows) for key, rows in detection.items()}
    for method in METHODS:
        for k in K_VALUES:
            row = summary[method, k]
            values = " | ".join(_fmt(row[key], key == "found") for key in keys)
            lines.append(f"| {method} | {k} | {values} |")
    lines.extend([
        "", f"检出数按 {case_count} 个修订 × Agent 组合等权平均。随机方法先在组合内汇总 200 次。",
        "回归检出比例的分母为全池存在回归的组合。首条回归位置从 1 开始。",
        "首条回归位置仅统计实际检出的试次。随机方法先在组合内取中位数，再跨组合取中位数。",
        "无效项保留在样本数与分母中，并单列数量。", "",
        "| k | 估计指标 | 平均绝对误差 | 上界覆盖率 | 平均区间宽度 |",
        "| ---: | --- | ---: | ---: | ---: |",
    ])
    for k in K_VALUES:
        for metric in METRICS:
            error, coverage, width = map(mean, zip(*estimation[k, metric], strict=True))
            lines.append(f"| {k} | {metric} | {_fmt(error)} | {_fmt(coverage, True)} | {_fmt(width)} |")
    lines.extend([
        "", "平均区间宽度为同次估计的上界减下界。S2 标签变化计入新旧标签均有效且不同的样本。", "",
        "| k | 回归检出数差 | 修复检出数差 | 至少检出 1 条回归的比例差 | 首条回归位置中位数差 | 无效数差 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k in K_VALUES:
        before, after = summary["iav_noinfo", k], summary["iav", k]
        differences = [
            _fmt(after[key] - before[key], key == "found")
            if after[key] is not None and before[key] is not None else "—"
            for key in keys
        ]
        lines.append(f"| {k} | {' | '.join(differences)} |")
    lines.extend(["", "差值为 iav 减去 iav_noinfo。", ""])
    return "\n".join(lines)


def _file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def run_world(cases: list[Case], world: str):
    revisions = {case.revision_id for case in cases}
    planned_counts = {4, 7} if world == "W3" else {7}
    expected = {(world, revision_id, agent) for revision_id in revisions for agent in AGENTS}
    actual = {(case.world, case.revision_id, case.agent) for case in cases}
    if len(revisions) not in planned_counts or actual != expected or len(cases) != len(expected):
        raise ValueError(f"{world}: expected both agents for each planned revision")
    destination = PILOT / "runs/iav" / world
    destination.mkdir(parents=True, exist_ok=True)
    handoffs = []
    started = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(dir=destination) as temp:
        trial_path = Path(temp) / "trials.jsonl"
        with trial_path.open("w", encoding="utf-8", newline="\n") as trials:
            _json_line(trials, {"type": "start", "started_utc": started})
            for case in cases:
                with refs.access_log_session():
                    handoffs.append(_run_case(case, trials))
                print(f"{case.world}/{case.revision_id}/{case.agent}: {len(case.outcomes)} test items", flush=True)
            finished = datetime.now(timezone.utc).isoformat()
            _json_line(trials, {"type": "end", "finished_utc": finished})
        digest = _file_hash(trial_path)
        trial_path.replace(destination / "trials.jsonl")
        write_atomic(destination / "k40_seed0.json", json.dumps({
            "started_utc": started, "finished_utc": finished, "cases": handoffs,
            "trials_sha256": digest,
        }, ensure_ascii=False, indent=2) + "\n")


def _read_trials(path, expected, world):
    detections, estimates, truth = {}, {}, {}
    for row in _read_jsonl(path):
        kind = row["type"]
        if kind in {"start", "end"}:
            continue
        pair = row["revision_id"], row["agent"]
        if row["world"] != world or pair not in expected:
            raise ValueError(f"{path}: unexpected revision-agent pair {pair}")
        if kind == "truth":
            if pair in truth:
                raise ValueError(f"{path}: duplicate truth for {pair}")
            truth[pair] = row["counts"]
            continue
        if kind == "detection":
            table = detections
            key = (*pair, row["k"], row["method"], row["seed"])
        elif kind == "estimation":
            table = estimates
            key = (*pair, row["k"], row["seed"])
        else:
            raise ValueError(f"{path}: unexpected trial type {kind}")
        if key in table:
            raise ValueError(f"{path}: duplicate trial {key}")
        table[key] = row
    expected_detection = {
        (*pair, k, method, seed) for pair in expected for k in K_VALUES
        for method in METHODS for seed in (SEEDS if method == "random" else (None,))
    }
    expected_estimation = {(*pair, k, seed) for pair in expected for k in K_VALUES for seed in SEEDS}
    if truth.keys() != expected or detections.keys() != expected_detection or estimates.keys() != expected_estimation:
        raise ValueError(f"{path}: incomplete trial grid")
    detection_summary, estimation_summary = {}, {}
    for pair in sorted(expected):
        counts = truth[pair]
        for k in K_VALUES:
            for method in METHODS:
                seeds = SEEDS if method == "random" else (None,)
                rows = [detections[*pair, k, method, seed]["metrics"] for seed in seeds]
                detection_summary.setdefault((method, k), []).append(_aggregate_detection(rows))
            for seed in SEEDS:
                draw = estimates[*pair, k, seed]
                for metric in METRICS:
                    interval = draw["estimates"][metric]
                    actual = counts.get(metric, 0)
                    estimation_summary.setdefault((k, metric), []).append((
                        abs(interval["point"] - actual), interval["upper"] >= actual,
                        interval["upper"] - interval["lower"],
                    ))
    return detection_summary, estimation_summary


def publish_table(manifest_path: Path) -> bool:
    destination = PILOT / "runs/iav"
    shards = {world: destination / world / "k40_seed0.json" for world in WORLDS}
    if any(not path.is_file() for path in shards.values()):
        return False
    manifest = load_manifest(manifest_path, WORLDS)
    manifest_edits = {
        row["revision_id"]: row["edit"]
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")).values()
        for row in entry["revisions"]
    }
    detection, estimation, handoffs = {}, {}, []
    intervals = []
    proxy_notes = []
    for world, path in shards.items():
        selection = w2_proxy_selection(world, manifest[world][1])
        selected_model = selection[1]["model"] if selection else None
        expected = {(revision.id, agent) for revision in manifest[world][1] for agent in AGENTS}
        shard = json.loads(path.read_text(encoding="utf-8"))
        pairs = {(row["revision_id"], row["agent"]) for row in shard["cases"]}
        if (
            len(shard["cases"]) != len(expected) or pairs != expected
            or any(
                row["world"] != world or row["k"] != 40 or row["seed"] != 0
                or row["edit"] != manifest_edits[row["revision_id"]]
                or row.get("proxy_model") != selected_model
                for row in shard["cases"]
            )
        ):
            raise ValueError(f"{path}: handoff does not match the manifest")
        trial_path = path.with_name("trials.jsonl")
        if _file_hash(trial_path) != shard["trials_sha256"]:
            raise ValueError(f"{trial_path}: trial file and handoff belong to different runs")
        detected, estimated = _read_trials(trial_path, expected, world)
        for key, rows in detected.items():
            detection.setdefault(key, []).extend(rows)
        for key, rows in estimated.items():
            estimation.setdefault(key, []).extend(rows)
        handoffs.extend(shard["cases"])
        intervals.append({"world": world, "started_utc": shard["started_utc"], "finished_utc": shard["finished_utc"]})
        if selected_model:
            proxy_notes.append(f"- {world} 的基线和全部修订使用同一翻转代理 `{selected_model}`，均只覆盖 test。")
    write_atomic(destination / "k40_seed0.json", json.dumps({
        "world_runs": intervals, "cases": handoffs,
    }, ensure_ascii=False, indent=2) + "\n")
    table = _table(detection, estimation, len(handoffs))
    if proxy_notes:
        table += "\n" + "\n".join(proxy_notes) + "\n"
    write_atomic(PILOT / "results/table3_iav.md", table)
    print(f"Wrote Table 3 ({len(handoffs)} cases)")
    return True


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, help="Task 12 SocialTC manifest with an Edit per revision")
    parser.add_argument("command", choices=("check", "run", "summarize"))
    parser.add_argument("--world", choices=WORLDS, help="check or run one world independently")
    args = parser.parse_args(argv)
    if args.command == "summarize" and args.world:
        parser.error("summarize requires all three world runs")
    manifest = args.manifest or PILOT / "results/revision_manifest.json"
    try:
        if args.command == "summarize":
            if publish_table(manifest):
                return 0
            print("BLOCKED: incomplete IAV runs for W1–W3")
            return 2
        return _run_command(args.command, manifest, (args.world,) if args.world else WORLDS)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"BLOCKED: {error}")
        return 2


def _run_command(command, manifest, worlds):
    guides = [guide_path(old_version(world)) for world in worlds]
    input_dirs = [PILOT / "results/scope", PILOT / "results/outcomes"]
    missing = [path for path in guides if not path.is_file()]
    missing.extend(path for path in input_dirs if not path.is_dir())
    for path in missing:
        print(f"BLOCKED: missing {path.relative_to(PILOT)}")
    if not manifest.is_file():
        print(f"BLOCKED: missing the SocialTC revision manifest ({manifest})")
        return 2
    if missing:
        return 2
    cases = load_cases(manifest, worlds)
    if command == "run":
        for world in worlds:
            run_world([case for case in cases if case.world == world], world)
        publish_table(manifest)
    else:
        print(f"Verified {len(cases)} revision-agent cases with {len(cases[0].outcomes)} test items each")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

