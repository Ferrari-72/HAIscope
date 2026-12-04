"""Evaluate the fixed acceptance decision and verify ToxiCN execution correction."""

import argparse
import asyncio
import json
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from hai import iav, llm, refs
from hai.accept import decide, truly_good
from hai.annotate import annotate
from hai.guide import render
from hai.outcomes import outcome, read_revision_outcomes
from hai.schemas import Annotation, Guide, Item, Outcome
from run_base_grid import AGENTS, PILOT, load_items as load_socialtc_items, write_atomic
from run_oracle import WORLDS, load_manifest, oracle_coverage
import run_toxicn


K = 40
SEED = 0
REVISION = "exec_config_v1.1"
CONFIG_PATH = PILOT / "deliver" / "T" / f"{REVISION}.txt"
DEFAULT_MANIFEST = PILOT / "results" / "revision_manifest.json"


@dataclass(frozen=True)
class TJob:
    agent: str
    configured: bool

    @property
    def cell(self) -> str:
        return REVISION if self.configured else "base"

    @property
    def path(self) -> Path:
        return llm.RUNS_DIR / "ann" / "toxicn" / "G" / self.agent / f"rep0-{self.cell}.jsonl"

    @property
    def stamp(self) -> Path:
        return self.path.with_suffix(".inputs.sha256")


T_JOBS = (TJob("A", True), TJob("B", True), TJob("PROXY", True), TJob("PROXY", False))


def evaluate(
    world: str,
    revision_id: str,
    audits: dict,
    load_outcomes: Callable[[], dict[str, dict[str, Outcome]]],
) -> dict:
    strata = audits["A"]["strata"]
    n_s2 = sum(stratum == "S2" for stratum in strata.values())
    if strata != audits["B"]["strata"] or any(audits[agent]["N_S2"] != n_s2 for agent in AGENTS):
        raise ValueError(f"{world}/{revision_id}: inconsistent IAV strata")

    decision, failures = decide(audits["A"]["estimates"], audits["B"]["estimates"], len(strata), n_s2)

    full_pool = load_outcomes()
    if any(full_pool[agent].keys() != strata.keys() for agent in AGENTS):
        raise ValueError(f"{world}/{revision_id}: outcomes do not cover the IAV pool")
    truth = truly_good(*[
        [(record, strata[item_id] == "S2") for item_id, record in full_pool[agent].items()]
        for agent in AGENTS
    ])
    return {
        "world": world, "revision_id": revision_id, "decision": decision,
        "failures": failures, "truly_good": truth, "N": len(strata), "N_S2": n_s2,
        "invalid": {
            agent: sum(record.kind == "invalid" for record in full_pool[agent].values())
            for agent in AGENTS
        },
    }


def read_outcomes(
    revision_id: str, expected_ids: dict[str, set[str]], test_ids: set[str],
) -> dict[str, dict[str, Outcome]]:
    path = PILOT / "results" / "outcomes" / f"{revision_id}.jsonl"
    outcomes = read_revision_outcomes(path, revision_id, expected_ids)
    return {agent: {item_id: records[item_id] for item_id in test_ids} for agent, records in outcomes.items()}


def verify_case(case: dict, test_ids: set[str]) -> None:
    from run_iav import ALPHA, METRICS, _events, _prepare

    key = (case["world"], case["revision_id"], case["agent"])
    if (case["k"], case["seed"]) != (K, SEED):
        raise ValueError(f"{key}: expected k=40, seed=0")
    ids, strata, scores = _prepare(test_ids, case["components"])
    prefix, audit = iav.prefix_audit(ids, scores["iav"], strata, K, SEED)
    if (
        prefix != case["prefix"] or audit != case["audit"] or strata != case["strata"]
        or scores["iav"] != case["iav_score"]
        or sum(value == "S2" for value in strata.values()) != case["N_S2"]
    ):
        raise ValueError(f"{key}: IAV sample or stratum differs from the fixed draw")

    selected = [*prefix, *(item_id for sample in audit.values() for item_id in sample)]
    observed = [Outcome(**row) for row in case["observed"]]
    if selected != [row.item_id for row in observed]:
        raise ValueError(f"{key}: sample observation IDs do not match the draw")
    for row in observed:
        reference = refs.get(row.item_id, "iav_verify")
        old, new = (
            Annotation(row.item_id, case["agent"], "", 0, "", label, None, None, label is not None, "")
            for label in (row.old, row.new)
        )
        if (row.revision_id, row.agent, row.ref, row.kind) != (
            case["revision_id"], case["agent"], reference, outcome(old, new, reference),
        ):
            raise ValueError(f"{key}: IAV observation mismatch for {row.item_id}")

    records = {row.item_id: row for row in observed}
    prefix_events = _events([records[item_id] for item_id in prefix], strata)
    population = Counter(strata.values())
    population.subtract(strata[item_id] for item_id in prefix)
    audit_events = {h: _events([records[item_id] for item_id in sample], strata) for h, sample in audit.items()}
    estimates = {
        metric: iav.estimate(prefix_events[metric], {
            h: (population[h], len(sample), audit_events[h][metric])
            for h, sample in audit.items() if metric != "s2_changes" or h == "S2"
        }, alpha=ALPHA)
        for metric in METRICS
    }
    if estimates != case["estimates"]:
        raise ValueError(f"{key}: IAV estimates do not match the verified observations")


def evaluate_socialtc(manifest_path: Path, world: str) -> dict:
    manifest = load_manifest(manifest_path, (world,))
    path = llm.RUNS_DIR / "iav" / world / "k40_seed0.json"
    source = path.read_bytes()
    cases = json.loads(source)["cases"]
    items = load_socialtc_items()
    test_ids = {item.id for item in items if item.split == "test"}
    expected = {
        (world, revision.id, agent)
        for revision in manifest[world][1] for agent in AGENTS
    }
    by_revision = defaultdict(dict)
    for case in cases:
        key = (case["world"], case["revision_id"], case["agent"])
        if key not in expected:
            raise ValueError(f"Unexpected or duplicate IAV case {key}")
        expected.remove(key)
        by_revision[key[:2]][key[2]] = case
    if expected:
        raise ValueError(f"Missing {len(expected)} k=40, seed=0 IAV cases")
    for case in cases:
        verify_case(case, test_ids)
    rows = []
    for revision in manifest[world][1]:
        audits = by_revision[world, revision.id]
        coverage = {agent: {item.id for item in oracle_coverage(world, revision.id, agent, 0, items)} for agent in AGENTS}
        rows.append(evaluate(world, revision.id, audits, lambda: read_outcomes(revision.id, coverage, test_ids)))
    evidence = {
        "world": world, "results": rows, "audits": cases,
        "iav_verify_ids": sorted({row["item_id"] for case in cases for row in case["observed"]}),
        "iav_source": path.relative_to(PILOT).as_posix(), "iav_source_sha256": sha256(source).hexdigest(),
    }
    target = llm.RUNS_DIR / "accept" / f"{world}.json"
    write_atomic(target, json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    return evidence


def load_socialtc_results(manifest_path: Path) -> list[dict]:
    manifest = load_manifest(manifest_path, WORLDS)
    rows = []
    for world in WORLDS:
        path = llm.RUNS_DIR / "accept" / f"{world}.json"
        evidence = json.loads(path.read_text(encoding="utf-8"))
        source = llm.RUNS_DIR / "iav" / world / "k40_seed0.json"
        expected = [(world, revision.id) for revision in manifest[world][1]]
        if (
            evidence["world"] != world
            or evidence["iav_source_sha256"] != sha256(source.read_bytes()).hexdigest()
            or [(row["world"], row["revision_id"]) for row in evidence["results"]] != expected
        ):
            raise ValueError(f"{world}: rerun the acceptance decision for the current audit")
        rows.extend(evidence["results"])
    return rows


def raw_response_path(digest: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid raw response hash")
    path = llm.RUNS_DIR / "cache" / digest[:2] / f"{digest}.json"
    if not path.is_file():
        raise ValueError(f"Missing raw response {digest}")
    return path


def save_t_evidence(result: dict, **evidence) -> None:
    path = llm.RUNS_DIR / "accept" / "T.json"
    write_atomic(path, json.dumps({"result": result, **evidence}, ensure_ascii=False, indent=2) + "\n")


def t_prerequisites() -> tuple[str | None, dict]:
    import run_groups
    import run_triage

    triage_path = run_triage._path("T")
    checkpoint = triage_path.with_suffix(".complete.json")
    checkpoint_bytes = checkpoint.read_bytes()
    triage = run_triage._verify("T", path=triage_path, audit_path=checkpoint)
    triage_audit = json.loads(checkpoint_bytes)
    if (
        checkpoint.read_bytes() != checkpoint_bytes
        or sha256(triage_path.read_bytes()).hexdigest() != triage_audit["run_sha256"]
    ):
        raise ValueError("T: triage evidence changed during verification")

    seed = [row for row in triage if row["source"] == "seed"]
    counts = Counter(row["decision"] for row in seed)
    eligible = sorted(
        (row for row in seed if row["decision"] in {"execution", "mixed"}),
        key=run_toxicn.group_number,
    )
    evidence = {
        "group_completion": (run_groups.AUDIT_DIR / "T.json").relative_to(PILOT).as_posix(),
        "triage_completion": checkpoint.relative_to(PILOT).as_posix(),
        "eligible_group_ids": [row["group_id"] for row in eligible],
        "seed_groups": len(seed),
        "seed_execution": counts["execution"],
        "seed_mixed": counts["mixed"],
        "seed_invalid": counts[None],
    }
    if "d2_source_sha256" in triage_audit:
        evidence.update(
            triage_completion_sha256=sha256(checkpoint_bytes).hexdigest(),
            triage_run_sha256=triage_audit["run_sha256"],
        )
    if not eligible:
        return None, evidence

    path = llm.RUNS_DIR / "exec_config" / "T.jsonl"
    records = run_toxicn.read_jsonl(path)
    if [row["group_id"] for row in records] != evidence["eligible_group_ids"]:
        raise ValueError("T execution checklist does not match the eligible seed groups")
    checklists = []
    for row, group in zip(records, eligible, strict=True):
        raw = json.loads(raw_response_path(row["request_hash"]).read_text(encoding="utf-8"))
        choice = (raw.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if (
            row["world"] != "T" or row["source"] != "seed" or row["decision"] != group["decision"]
            or row["valid"] is not True or row["length"] != len(text) or not 0 < len(text) <= 150
        ):
            raise ValueError(f"Invalid execution checklist evidence for {row['group_id']}")
        checklists.append(text)
    config = CONFIG_PATH.read_text(encoding="utf-8")
    if config != "\n\n".join(checklists) + "\n":
        raise ValueError("T execution config content does not match the Task 8 responses")
    return config.strip(), evidence


def write_t_queue() -> None:
    entrypoint = ["python", "-B", "code/run_accept.py"]
    for job in T_JOBS:
        flags = ["--agent", job.agent, "--cell", job.cell]
        key = f"toxicn-G-{job.agent}-rep0-{job.cell}"
        path = llm.RUNS_DIR / "queue" / f"{key}.json"
        spec = {
            "job_id": key, "argv": [*entrypoint, "run-t", *flags],
            "cwd": str(PILOT), "agent": job.agent, "model": llm.MODELS[job.agent], "concurrency": 16,
            "expected_path": job.path.relative_to(PILOT).as_posix(), "expected_rows": 170,
            "verify_argv": [*entrypoint, "verify-t", *flags], "ledger_path": "runs/ledger.jsonl",
        }
        write_atomic(path, json.dumps(spec, ensure_ascii=False, indent=2) + "\n")
        print(f"{path.relative_to(PILOT).as_posix()}: 170 records")


def t_job_digest(guide: Guide, config: str) -> str:
    return sha256(json.dumps([render(guide), config], ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_t_records(rows: list[dict], labels: tuple[str, ...]) -> None:
    for row in rows:
        raw_response_path(row["request_hash"])
        if (
            type(row["valid"]) is not bool
            or (row["valid"] and row["label"] not in labels)
            or (not row["valid"] and row["label"] is not None)
        ):
            raise ValueError(f"Invalid annotation record for {row['item_id']}")


def read_t_job(job: TJob, items: list[Item], guide: Guide, config: str) -> dict[str, Annotation]:
    if job.stamp.read_text(encoding="ascii").strip() != t_job_digest(guide, config):
        raise ValueError(f"{job.path.relative_to(PILOT)}: rerun with the current inputs")
    rows = run_toxicn.read_jsonl(job.path)
    if (
        len(rows) != len(items) or {row["item_id"] for row in rows} != {item.id for item in items}
        or any(
            (row["agent"], row["version_id"], row["rep"], row["cell"]) != (job.agent, "G", 0, job.cell)
            for row in rows
        )
    ):
        raise ValueError(f"{job.path.relative_to(PILOT)}: incomplete or invalid T job")
    validate_t_records(rows, guide.labels)
    return {row["item_id"]: Annotation(**row) for row in rows}


def evaluate_t(config: str, evidence: dict, items: list[Item], test: list[Item], guide: Guide) -> dict:
    from run_iav import audit_sample, char_trigram_jaccard

    old = {}
    ids = [item.id for item in test]
    for agent in AGENTS:
        rows = run_toxicn.completed_baseline(items, agent, 0)
        if len(rows) != len(items):
            raise ValueError(f"ToxiCN {agent} rep0: {len(rows)}/{len(items)} baseline records")
        validate_t_records([rows[item_id] for item_id in ids], guide.labels)
        old[agent] = {item_id: Annotation(**rows[item_id]) for item_id in ids}

    annotations = {
        (job.agent, job.configured): read_t_job(job, test, guide, config if job.configured else "")
        for job in T_JOBS
    }
    new = {agent: annotations[agent, True] for agent in AGENTS}
    proxy_old = annotations["PROXY", False]
    proxy_new = annotations["PROXY", True]
    similarity = {item.id: char_trigram_jaccard(item.text, config) for item in test}
    aud = {}

    def record(agent: str, item_id: str, ref: str) -> Outcome:
        before, after = old[agent][item_id], new[agent][item_id]
        return Outcome(REVISION, agent, item_id, before.label, after.label, ref, outcome(before, after, ref))

    for agent in AGENTS:
        components = {
            item_id: {
                "scope": 0, "cat_hit": 0, "proxy_flip": int(proxy_old[item_id].label != proxy_new[item_id].label),
                "sim": similarity[item_id], "old_disagree": int(old["A"][item_id].label != old["B"][item_id].label),
                "proxy_disagree": int(old[agent][item_id].label != proxy_old[item_id].label),
            }
            for item_id in ids
        }
        aud[agent] = audit_sample(
            ids, components, lambda item_id, ref: record(agent, item_id, ref),
            agent=agent, k=K, seed=SEED, revision_id=REVISION,
        )

    def full_pool() -> dict[str, dict[str, Outcome]]:
        references = {item_id: refs.get(item_id, "oracle_eval") for item_id in ids}
        return {
            agent: {item_id: record(agent, item_id, references[item_id]) for item_id in ids}
            for agent in AGENTS
        }

    result = {"status": "evaluated", **evaluate("T", REVISION, aud, full_pool)}
    iav_verify_ids = sorted({row["item_id"] for case in aud.values() for row in case["observed"]})
    save_t_evidence(result, prerequisites=evidence, audits=aud, iav_verify_ids=iav_verify_ids)
    return result


def stop_t(evidence: dict) -> dict:
    result = {"status": "no_eligible_groups"}
    save_t_evidence(result, prerequisites=evidence, iav_verify_ids=[])
    print(
        f"T STOPPED: {evidence['seed_groups']} seed groups, "
        f"execution={evidence['seed_execution']}, mixed={evidence['seed_mixed']}, "
        f"invalid triage={evidence['seed_invalid']}"
    )
    return result


def table_row(row: dict) -> str:
    decision = "接受" if row["decision"] == "accept" else "待审"
    truth = "真好" if row["truly_good"] else "不好"
    failures = "<br>".join(row["failures"]) or "—"
    return f"| {row['world']} | {row['revision_id']} | {decision} | {truth} | {failures} |"


def render_table(socialtc: list[dict], t: dict) -> str:
    lines = [
        "# Table 6｜接受决定",
        "",
        "IAV 使用 k=40、seed=0 的样本估计。真好判断使用各数据集全部 test outcome。",
        "",
        "| 世界 | 修订 | 决定 | 全池判定 | 未满足条件 |",
        "| --- | --- | --- | --- | --- |",
        *(table_row(row) for row in socialtc),
        "",
        "## SocialTC 混淆矩阵",
        "",
        "| 决定 | 真好 | 不好 |",
        "| --- | ---: | ---: |",
    ]
    counts = Counter((row["decision"], row["truly_good"]) for row in socialtc)
    for decision, label in (("accept", "接受"), ("pending", "待审")):
        lines.append(f"| {label} | {counts[decision, True]} | {counts[decision, False]} |")

    lines.extend(["", "## ToxiCN 执行修正", ""])
    if t["status"] == "evaluated":
        lines.extend([
            "| 世界 | 执行配置 | 决定 | 全池判定 | 未满足条件 |",
            "| --- | --- | --- | --- | --- |",
            table_row(t),
        ])
    else:
        lines.append("T 的 seed 分流中 execution 和 mixed 组均为 0。执行修正验证停止。")
        lines.append("分流核查记录位于 `runs/accept/T.json`。")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("queue-t")
    commands.add_parser("evaluate-t")
    for name in ("run-t", "verify-t"):
        command = commands.add_parser(name)
        command.add_argument("--agent", choices=(*AGENTS, "PROXY"), required=True)
        command.add_argument("--cell", choices=("base", REVISION), required=True)
    evaluate_world = commands.add_parser("evaluate")
    evaluate_world.add_argument("--world", choices=WORLDS, required=True)
    evaluate_world.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    summary = commands.add_parser("summarize")
    summary.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args()

    try:
        if args.command == "evaluate":
            evidence = evaluate_socialtc(args.manifest, args.world)
            print(f"{args.world}: 7 decisions, {len(evidence['iav_verify_ids'])} distinct audited IDs")
            return 0
        socialtc = load_socialtc_results(args.manifest) if args.command == "summarize" else None
        config, evidence = t_prerequisites()
        if config is None:
            t = stop_t(evidence)
            if args.command in {"run-t", "verify-t"}:
                return 2
        elif args.command == "queue-t":
            write_t_queue()
            return 0
        else:
            items = run_toxicn.load_items()
            test = [item for item in items if item.split == "test"]
            guide = run_toxicn.load_guide()
            if args.command in {"run-t", "verify-t"}:
                permitted = {(job.agent, job.cell): job for job in T_JOBS}
                if (args.agent, args.cell) not in permitted:
                    raise ValueError("Selected job is outside the Task 15 ToxiCN grid")
                job = permitted[args.agent, args.cell]
                job_config = config if job.configured else ""
                if args.command == "run-t":
                    job.stamp.unlink(missing_ok=True)
                    asyncio.run(annotate(test, guide, job.agent, cell=job.cell, exec_config=job_config))
                    write_atomic(job.stamp, t_job_digest(guide, job_config) + "\n")
                rows = read_t_job(job, test, guide, job_config)
                print(f"T {job.agent} {job.cell}: {len(rows)} records, {sum(not row.valid for row in rows.values())} invalid")
                return 0
            t = evaluate_t(config, evidence, items, test, guide)
            print(f"T {REVISION}: {t['decision']}, truly_good={t['truly_good']}, invalid={t['invalid']}")

        if socialtc is not None:
            write_atomic(PILOT / "results" / "table6_accept.md", render_table(socialtc, t))
            print(f"Wrote Table 6 with {len(socialtc)} SocialTC revisions and T status {t['status']}")
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError) as error:
        print(f"BLOCKED: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
