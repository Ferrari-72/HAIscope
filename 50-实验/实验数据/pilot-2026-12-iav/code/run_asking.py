"""Run Task 13 by SocialTC world. Only the reasons command sends requests."""

import argparse
import asyncio
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean

from hai import llm, refs, simuser
from hai.asking import run_session
from hai.candidates import _check_json_strings, _check_prompt, _checked_template
from hai.guide import parse_guide
from hai.prompts import SIM_USER_REASON_PROMPT
from hai.schemas import Item
from run_base_grid import AGENTS, PILOT, guide_path, load_items, write_atomic
from run_candidates import _deletion
from run_oracle import D8_W3_ROLES, Job, WORLDS, load_feedback, load_manifest, old_version, oracle_coverage, read_world_job


GROUPS = ("R", "L")
WIDTHS = ("narrow", "medium", "broad")
METHODS = ("random", "hard", "eig")
EPSILONS = (0, 0.1, 0.2)
SEEDS = range(100)
STOPS = ("posterior", "max_q", "no_boundary")
GRID = tuple(product(GROUPS, METHODS, EPSILONS))


@dataclass
class WorldInputs:
    world: str
    guide: str
    deleted: str
    labels: tuple
    dev_text: dict
    evaluation_items: list[Item]
    feedback_ids: set
    n_fill: int
    candidates: dict
    source_hashes: dict
    outcome_paths: dict
    exact_text: str
    verified_guide: str

    @property
    def directory(self):
        return PILOT / "runs/asking" / self.world

    @property
    def digest(self):
        # The D7 check uses verified deletion metadata without changing the frozen request identity.
        value = {
            "world": self.world, "guide": self.guide, "deleted": self.deleted,
            "labels": self.labels, "dev_text": self.dev_text,
            "splits": {item.id: item.split for item in self.evaluation_items},
            "feedback": sorted(self.feedback_ids), "n_fill": self.n_fill,
            "candidate_predictions": self.candidates, "source_hashes": self.source_hashes,
            "reason_template": SIM_USER_REASON_PROMPT, "reason_model": llm.MODELS["STRONG"],
        }
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False) + "\n")


def check_inputs(world, manifest):
    exact_text, leakage_text, deletion_labels = _deletion(world)
    entry = load_manifest(manifest, (world,))[world]
    if set(entry[0]) != set(deletion_labels):
        raise ValueError(f"{world}: manifest deletion categories differ from guides/deletions.json")
    revisions = {revision.role: revision for revision in entry[1]}
    expected = {"baseline"} | {f"{group}-{width}" for group, width in product(GROUPS, WIDTHS)}
    reduced = world == "W3" and revisions.keys() == D8_W3_ROLES
    if revisions.keys() != expected and not reduced:
        raise ValueError(f"{world}: expected three R candidates, three L candidates, and baseline")
    groups = ("R",) if reduced else GROUPS
    outcome_paths = {
        revision.id: PILOT / "results/outcomes" / f"{revision.id}.jsonl"
        for revision in revisions.values()
    }
    missing = [str(path.relative_to(PILOT)) for path in outcome_paths.values() if not path.is_file()]
    if missing:
        raise ValueError(f"{world}: missing Task 12 outcomes: {', '.join(missing)}")
    if not refs.REFS_PATH.is_file():
        raise ValueError(f"{world}: missing Task 2 refs.jsonl")
    items = [item for item in load_items() if item.split in {"dev", "test"}]
    dev = {item.id: item.text for item in items if item.split == "dev"}
    feedback_path = PILOT / "results/feedback_used.json"
    feedback_ids = load_feedback(feedback_path, items, (world,))[world]
    feedback = read_json(feedback_path)[world]
    n_fill = feedback["n_fill"]
    fill_ids = feedback["fill_ids"]
    baseline_ids = feedback["baseline_ids"]
    if (
        type(n_fill) is not int or not isinstance(fill_ids, list)
        or len(fill_ids) != len(set(fill_ids)) or n_fill != len(fill_ids)
        or not isinstance(baseline_ids, list)
        or (set(fill_ids) | set(baseline_ids)) != feedback_ids
    ):
        raise ValueError(f"{world}: inconsistent feedback fill IDs/count")
    version = old_version(world)
    guide = guide_path(version).read_bytes().decode("utf-8")
    labels = parse_guide(guide, version).labels
    if len(labels) < 2 or len(set(labels)) != len(labels):
        raise ValueError(f"{world}: invalid label set in {version}")
    candidates, sources = {}, {}
    for group in groups:
        candidates[group] = {"none": {}}
        for width in WIDTHS:
            revision = revisions[f"{group}-{width}"]
            job = Job(revision.id, revision.guide, "A", 0)
            records = read_world_job(world, job, items)
            candidates[group][revision.id] = {item_id: records[item_id].label for item_id in dev}
            sources[revision.id] = {item_id: records[item_id].request_hash for item_id in dev}
            if any(value is not None and value not in labels for value in candidates[group][revision.id].values()):
                raise ValueError(f"{world}/{revision.id}: dev predictions outside {version} label set")
    return WorldInputs(world, guide, leakage_text, labels, dev, items,
                       feedback_ids, n_fill, candidates, sources, outcome_paths, exact_text, guide)


def boundary_for(candidates, feedback_ids):
    predictions = [labels for revision, labels in candidates.items() if revision != "none"]
    ids = set(predictions[0])
    if len(predictions) != 3 or any(set(labels) != ids for labels in predictions):
        raise ValueError("Each of the three candidates must cover the same dev IDs")
    boundary, incomplete = [], []
    for item_id in sorted(ids - feedback_ids):
        labels = {prediction[item_id] for prediction in predictions}
        if None in labels:
            incomplete.append(item_id)
        elif len(labels) > 1:
            boundary.append(item_id)
    return boundary, incomplete


def run_label_sessions(inputs):
    boundaries = {group: boundary_for(candidates, inputs.feedback_ids) for group, candidates in inputs.candidates.items()}
    rows = []

    def answer(item_id, eps, rng):
        response = simuser.answer(item_id, eps, rng, mode="label_only", alt_labels=inputs.labels, reason_fn=None)
        if response.label not in inputs.labels:
            raise ValueError(f"{inputs.world}: simulated label outside the guide label set for {item_id}")
        return response

    # Task 9 uses the response label for every decision. R reasons are attached
    # after the deterministic label simulation, for the pairs it actually asked.
    for group, method, eps in product(inputs.candidates, METHODS, EPSILONS):
        for seed in SEEDS:
            eps_m = 0 if method == "hard" else 0.1
            trial = run_session(inputs.candidates[group], boundaries[group][0], method=method,
                                eps_true=eps, eps_m=eps_m, n_labels=len(inputs.labels),
                                rng=Random(seed), answer_fn=answer)
            rows.append({
                **trial, "world": inputs.world, "group": group, "method": method, "eps_true": eps,
                "eps_m": eps_m, "seed": seed, "answers": [asdict(answer) for answer in trial["answers"]],
            })
    return {
        "input_sha256": inputs.digest,
        "boundaries": {group: {"eligible": boundary, "missing_prediction": invalid,
                               "dev_count": len(inputs.dev_text)}
                       for group, (boundary, invalid) in boundaries.items()},
        "trials": rows,
    }


def reason_pairs(label_run):
    return sorted({(answer["item_id"], answer["label"]) for row in label_run["trials"] if row["group"] == "R"
                   for answer in row["answers"]})


def reason_prompt(inputs, item_id, label):
    fields = {"guide": inputs.guide, "text": inputs.dev_text[item_id], "label": label}
    return _checked_template(SIM_USER_REASON_PROMPT, fields, inputs.guide,
                             inputs.deleted, inputs.exact_text, inputs.verified_guide)


def load_reason_cache(inputs, digest):
    path = inputs.directory / "reason_cache.json"
    if path.is_file():
        cache = read_json(path)
        if cache["input_sha256"] == digest:
            return {(row["item_id"], row["label"]): row for row in cache["responses"]}
    return {}


def save_reason_cache(inputs, digest, cache):
    write_json(inputs.directory / "reason_cache.json", {
        "input_sha256": digest, "responses": list(cache.values()),
    })


def parse_reason(text, deleted, *, exact_text=None):
    try:
        _check_prompt(text, deleted, exact_text=exact_text)
    except ValueError:
        return None, True
    try:
        value = json.loads(text)
    except ValueError:
        return None, False
    try:
        _check_json_strings(value, deleted, exact_text)
    except ValueError:
        return None, True
    reason = value.get("reason") if isinstance(value, dict) else None
    valid = (isinstance(reason, str) and reason.strip() and len(reason) <= 60
             and value.keys() == {"reason"})
    return (reason if valid else None), False


async def run_reasons(inputs):
    path = inputs.directory / "label_trials.json"
    label_run = read_json(path)
    digest = inputs.digest
    if label_run["input_sha256"] != digest:
        raise ValueError(f"{inputs.world}: run again with the current inputs to build a reason queue")
    cache = load_reason_cache(inputs, digest)
    pending = {}
    for item_id, label in reason_pairs(label_run):
        key = (item_id, label)
        if key in cache:
            continue
        try:
            prompt = reason_prompt(inputs, *key)
        except ValueError:
            cache[key] = {"item_id": item_id, "label": label, "valid": False, "reason": None,
                          "leaked": True, "errors": ["prompt_leak"], "request_hashes": []}
        else:
            pending[key] = (prompt, {"item_id": item_id, "label": label, "valid": False, "reason": None,
                                     "leaked": False, "errors": [], "request_hashes": []})
    if pending:
        print(f"{inputs.world}: {len(pending)} unique reason requests before any parse retries", flush=True)
    for attempt in range(2):
        if not pending:
            break
        jobs = [
            {"model": llm.MODELS["STRONG"], "system": "", "user": prompt,
             "cache_scope": f"task13:{inputs.world}:{digest}:{item_id}:{label}:{attempt}"}
            for (item_id, label), (prompt, _) in pending.items()
        ]
        for key, response in zip(list(pending), await llm.run_batch(jobs), strict=True):
            record = pending[key][1]
            reason, leaked = parse_reason(response["text"], inputs.deleted, exact_text=inputs.exact_text)
            record["request_hashes"].append(response["request_hash"])
            if reason is None:
                record["errors"].append("response_leak" if leaked else "invalid_reason")
            record.update(valid=reason is not None, reason=reason, leaked=record["leaked"] or leaked)
            if record["valid"] or attempt == 1:
                cache[key] = record
                pending.pop(key)
        save_reason_cache(inputs, digest, cache)
    save_reason_cache(inputs, digest, cache)


def oracle_choice(net):
    best = max(net.values())
    return sorted(revision for revision, score in net.items() if score == best) if best > 0 else ["none"]


def evaluate_oracle(inputs):
    """Read complete Task 12 outcomes solely to score selection on test."""
    test_ids = {item.id for item in inputs.evaluation_items if item.split == "test"}
    net, invalid, hashes = {}, {}, {}
    for revision, path in inputs.outcome_paths.items():
        expected = {
            (agent, item.id) for agent in AGENTS
            for item in oracle_coverage(inputs.world, revision, agent, 0, inputs.evaluation_items)
        }
        raw = path.read_bytes()
        hashes[revision] = hashlib.sha256(raw).hexdigest()
        seen = set()
        net[revision] = invalid[revision] = 0
        for line in raw.decode("utf-8").splitlines():
            row = json.loads(line)
            key = row["agent"], row["item_id"]
            kind = row["kind"]
            if (row["revision_id"] != revision or key not in expected or key in seen
                    or kind not in {"fix", "regress", "invalid", "still_right", "still_wrong"}):
                raise ValueError(f"{path}: invalid or duplicate Task 12 outcome for {key}")
            seen.add(key)
            if row["item_id"] in test_ids:
                net[revision] += (kind == "fix") - (kind == "regress")
                invalid[revision] += kind == "invalid"
        if seen != expected:
            raise ValueError(f"{path}: incomplete Task 12 outcome coverage")
    groups = {}
    for group, candidates in inputs.candidates.items():
        scores = {revision: net[revision] for revision in candidates if revision != "none"}
        correct = oracle_choice(scores)
        groups[group] = {
            "correct": correct,
            "tie_count": len(correct) if len(correct) > 1 else 0,
            "net": scores,
            "invalid": {revision: invalid[revision] for revision in scores},
        }
    return {"outcomes_sha256": hashes, "groups": groups}


def run_world(inputs):
    digest = inputs.digest
    stage = inputs.directory / "label_trials.json"
    label_run = read_json(stage) if stage.is_file() else {}
    if label_run.get("input_sha256") != digest:
        label_run = run_label_sessions(inputs)
        write_json(stage, label_run)
    cache = load_reason_cache(inputs, digest)
    pending = [pair for pair in reason_pairs(label_run) if pair not in cache]
    write_json(inputs.directory / "reason_queue.json", {
        "input_sha256": digest, "world": inputs.world, "model": llm.MODELS["STRONG"],
        "pending": [{"item_id": item_id, "label": label} for item_id, label in pending],
    })
    if pending:
        print(f"{inputs.world}: {len(pending)} pairs in reason_queue.json. "
              f"Run 'reasons --world {inputs.world}', then 'run --world {inputs.world}'.")
        return False

    for row in label_run["trials"]:
        if row["group"] == "R":
            for answer in row["answers"]:
                entry = cache[answer["item_id"], answer["label"]]
                answer.update(reason=entry["reason"], leaked=entry["leaked"])
    label_run["oracle"] = evaluate_oracle(inputs)
    write_json(inputs.directory / "trials.json", label_run)
    seed0 = next(row for row in label_run["trials"]
                 if (row["group"], row["method"], row["eps_true"], row["seed"]) == ("R", "eig", 0.1, 0))
    write_json(inputs.directory / "r_eig_eps01_seed0.json", {
        **seed0, "feedback_ids": sorted(inputs.feedback_ids), "n_fill": inputs.n_fill,
    })
    print(f"{inputs.world}: saved {len(label_run['trials'])} trials")
    return True


def summarize_sessions(rows, correct):
    counts = sorted(row["n_q"] for row in rows)
    stops = Counter(row["stopped_by"] for row in rows)
    return (mean(counts), counts[ceil(0.9 * len(counts)) - 1],
            mean(row["chosen"] in correct for row in rows), mean(row["chosen"] == "none" for row in rows),
            *(stops[stop] / len(rows) for stop in STOPS),
            sum(answer["reason"] is None for row in rows if row.get("group") == "R" for answer in row["answers"]),
            sum(answer["leaked"] for row in rows for answer in row["answers"]))


def publish_table(manifest):
    paths = {world: PILOT / "runs/asking" / world / "trials.json" for world in WORLDS}
    if not all(path.is_file() for path in paths.values()):
        return False
    lines = [
        "# Table 4｜最少提问", "",
        "| 世界 | 候选组 | 方法 | ε | 平均问题数 | 问题数 P90 | 选对率 | 选 none | posterior | max_q | no_boundary | 无效理由答复 | 泄露答复 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    accuracy, boundaries = {}, []
    shared_worlds = []
    main_row_count = 0
    for world, path in paths.items():
        record = read_json(path)
        inputs = check_inputs(world, manifest)
        if record["input_sha256"] != inputs.digest or record["oracle"] != evaluate_oracle(inputs):
            raise ValueError(f"{world}: rerun with current candidate inputs and Task 12 outcomes")
        rows = {(r["group"], r["method"], r["eps_true"], r["seed"]): r for r in record["trials"]}
        grid = tuple(product(inputs.candidates, METHODS, EPSILONS))
        if (len(rows) != len(record["trials"]) or rows.keys() != {(*key, seed) for key, seed in product(grid, SEEDS)}
                or any(row["world"] != world for row in rows.values())):
            raise ValueError(f"{world}: incomplete trial grid")
        if set(inputs.candidates) == set(GROUPS):
            shared_worlds.append(world)
        main_row_count += len(grid)
        for group, method, eps in grid:
            correct = record["oracle"]["groups"][group]["correct"]
            avg, p90, acc, none, post, max_q, no_boundary, invalid, leaked = summarize_sessions(
                [rows[group, method, eps, seed] for seed in SEEDS], correct)
            accuracy[world, group, method, eps] = acc
            lines.append(f"| {world} | {group} | {method} | {eps} | {avg:.2f} | {p90} | {acc:.2%} | "
                         f"{none:.2%} | {post:.2%} | {max_q:.2%} | {no_boundary:.2%} | {invalid} | {leaked} |")
        for group in inputs.candidates:
            info = record["boundaries"][group]
            truth = record["oracle"]["groups"][group]
            dev_missing = len(info["missing_prediction"])
            test_invalid = sum(truth["invalid"].values())
            test_count = len(AGENTS) * len(truth["invalid"]) * sum(
                item.split == "test" for item in inputs.evaluation_items)
            boundaries.append(f"| {world} | {group} | {len(info['eligible'])} | {dev_missing}/{info['dev_count']} | "
                              f"{test_invalid}/{test_count} | {truth['tie_count']} |")

    lines += [
        "", "每行以 100 次试次为分母。P90 取排序后的第 90 个值。正确候选按 test 上 A、B 的"
        "修复数减回归数之和选取。最大值不大于 0 时仅 `none` 算命中。正值并列时选中任一并列候选均算命中。",
        "", "| 方法 | ε | R 平均选对率 | L 平均选对率 | R−L（百分点） |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method, eps in product(METHODS, EPSILONS):
        r, l = (mean(accuracy[world, group, method, eps] for world in shared_worlds) for group in GROUPS)
        lines.append(f"| {method} | {eps} | {r:.2%} | {l:.2%} | {(r - l) * 100:+.2f} |")
    lines += [
        "", f"R−L 汇总使用两个候选组均存在的世界（{'、'.join(shared_worlds)}），各世界等权。"
        "R 和 L 使用各自的候选，提问器均按标签更新后验。",
        "", "| 世界 | 候选组 | 可提问 dev | 未用于反馈且预测缺失的 dev / 全 dev | 无效 test 真值条目 / 全 test 条目 | 正值并列候选数 |",
        "| --- | --- | ---: | ---: | ---: | ---: |", *boundaries, "",
    ]
    write_atomic(PILOT / "results/table4_asking.md", "\n".join(lines))
    print(f"Wrote Table 4 ({main_row_count} rows)")
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "run", "reasons", "summarize"))
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--manifest", type=Path, default=PILOT / "results/revision_manifest.json")
    args = parser.parse_args(argv)
    if args.command == "reasons" and not args.world:
        parser.error("reasons requires --world")
    if args.command == "summarize" and args.world:
        parser.error("summarize requires all three world runs")
    errors = (OSError, ValueError, KeyError, TypeError)
    if args.command == "summarize":
        try:
            if publish_table(args.manifest):
                return 0
            print("BLOCKED: complete trial files for W1–W3 are required")
        except errors as error:
            print(f"BLOCKED: {error}")
        return 2
    status = 0
    for world in (args.world,) if args.world else WORLDS:
        try:
            inputs = check_inputs(world, args.manifest)
            if args.command == "check":
                evaluate_oracle(inputs)
                print(f"{world}: Task 11/12 inputs verified")
            elif args.command == "reasons":
                asyncio.run(run_reasons(inputs))
            elif run_world(inputs):
                publish_table(args.manifest)
            else:
                status = 2
        except errors as error:
            status = 2
            print(f"BLOCKED: {error}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
