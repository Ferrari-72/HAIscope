"""Verify and publish Task 16 SocialTC guides, Table 7, and the ToxiCN changelog."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from hai import llm, refs
from hai.candidates import _parse_reason
from hai.deliver import accuracy, audit_lines, decision_lines, feedback_lines
from hai.deliver import final_version, outcome_lines, table7, verify_audit
from hai.guide import apply_edit, parse_guide, render
from hai.outcomes import outcome, read_revision_outcomes
from hai.schemas import Annotation, Edit, Item, Outcome
from run_base_grid import AGENTS, PILOT, guide_path, load_items, read_cell, write_atomic
from run_candidates import _deletion
from run_iav import _prepare, char_trigram_jaccard, load_cases
from run_oracle import Job, WORLDS, load_manifest, old_version, oracle_coverage, read_world_job
import run_accept
import run_toxicn


MANIFEST = PILOT / "results/revision_manifest.json"
FEEDBACK = PILOT / "results/feedback_used.json"
DELIVER = PILOT / "deliver"


@dataclass(frozen=True)
class WorldDelivery:
    world: str
    old_id: str
    version: str
    guide_text: str
    session: dict
    used: dict
    excluded_audit: set[str]
    selection: Edit | None
    decision: dict | None
    audits: dict
    pools: dict
    tied_candidates: tuple[str, ...]


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def response_text(digest: str) -> str:
    raw = read_json(run_accept.raw_response_path(digest))
    text = raw["choices"][0]["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Empty raw response {digest}")
    return text.strip()


def distinct_ids(value, allowed: set[str], label: str) -> set[str]:
    if not isinstance(value, list) or any(not isinstance(item_id, str) for item_id in value):
        raise ValueError(f"{label}: expected an ID list")
    ids = set(value)
    if len(ids) != len(value) or not ids <= allowed:
        raise ValueError(f"{label}: repeated or foreign ID")
    return ids


def checked_session(world: str, items: list[Item], labels: tuple[str, ...]) -> tuple[dict, dict]:
    seed_ids = {item.id for item in items if item.split == "seed"}
    dev_ids = {item.id for item in items if item.split == "dev"}
    used = read_json(FEEDBACK)[world]
    seed = distinct_ids(used["seed_ids"], seed_ids, f"{world} seed feedback")
    fill = distinct_ids(used["fill_ids"], dev_ids, f"{world} fill feedback")
    baseline = distinct_ids(used["baseline_ids"], dev_ids, f"{world} baseline feedback")
    feedback = distinct_ids(used["feedback_ids"], dev_ids, f"{world} feedback_used")
    if (
        type(used["n_fill"]) is not int or used["n_fill"] != len(fill)
        or len(fill) != max(0, 5 - len(seed)) or len(seed) > 8
        or len(baseline) != len(fill) + 40 + 10 or feedback != fill | baseline
    ):
        raise ValueError(f"{world}: inconsistent Task 11 feedback evidence")

    path = llm.RUNS_DIR / "asking" / world / "r_eig_eps01_seed0.json"
    session = read_json(path)
    if (
        (session["world"], session["group"], session["method"], session["eps_true"], session["seed"])
        != (world, "R", "eig", 0.1, 0)
        or session["n_fill"] != len(fill)
    ):
        raise ValueError(f"{world}: wrong fixed Task 13 delivery session")
    session_feedback = distinct_ids(session["feedback_ids"], dev_ids, f"{world} session feedback")
    if session_feedback != feedback:
        raise ValueError(f"{world}: Task 13 feedback does not match Task 11")
    asked = distinct_ids(session["asked"], dev_ids, f"{world} questions")
    if type(session["n_q"]) is not int or session["n_q"] != len(asked) or len(asked) > 10 or asked & feedback:
        raise ValueError(f"{world}: wrong question count")
    answers = session["answers"]
    if not isinstance(answers, list) or [row["item_id"] for row in answers] != session["asked"]:
        raise ValueError(f"{world}: answers and questions differ")
    for row in answers:
        if (
            row["label"] not in labels or type(row["flipped"]) is not bool or type(row["leaked"]) is not bool
            or (row["reason"] is not None and not isinstance(row["reason"], str))
        ):
            raise ValueError(f"{world}: invalid answer for {row['item_id']}")
    return session, used


def social_evaluation(world: str, chosen: str | None, revisions, items: list[Item], manifest: Path) -> tuple:
    audit_path = llm.RUNS_DIR / "iav" / world / "k40_seed0.json"
    accept_path = llm.RUNS_DIR / "accept" / f"{world}.json"
    acceptance = read_json(accept_path)
    test = {item.id for item in items if item.split == "test"}
    oracle = {item.id for item in items if item.split in {"test", "dev"}}
    revision_ids = {revision.id for revision in revisions}
    audit_bytes = audit_path.read_bytes()
    cases = json.loads(audit_bytes)["cases"]
    if (
        acceptance["world"] != world or acceptance["audits"] != cases
        or acceptance["iav_source"] != audit_path.relative_to(PILOT).as_posix()
        or acceptance["iav_source_sha256"] != sha256(audit_bytes).hexdigest()
    ):
        raise ValueError(f"{world}: Task 15 acceptance differs from the current Task 14 handoff")
    expected = {(revision_id, agent) for revision_id in revision_ids for agent in AGENTS}
    keys = [(case["revision_id"], case["agent"]) for case in cases]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError(f"{world}: Task 14 audit cases are incomplete")
    sampled = set()
    by_revision = {revision_id: {} for revision_id in revision_ids}
    for case in cases:
        sample = [*case["prefix"], *(item_id for ids in case["audit"].values() for item_id in ids)]
        if (
            (case["world"], case["k"], case["seed"]) != (world, 40, 0)
            or len(case["prefix"]) != 20 or len(sample) != 40
            or case["strata"].keys() != test
        ):
            raise ValueError(f"{world}: wrong Task 14 audit sample")
        sampled.update(distinct_ids(sample, test, f"{world} IAV sample"))
        by_revision[case["revision_id"]][case["agent"]] = case
    excluded = distinct_ids(acceptance["iav_verify_ids"], test, f"{world} Task 15 verified IDs")
    if excluded != sampled:
        raise ValueError(f"{world}: Task 15 verified IDs differ from the fixed audit samples")

    result_list = acceptance["results"]
    results = {row["revision_id"]: row for row in result_list}
    if (
        set(results) != revision_ids or len(results) != len(result_list)
        or any(row["world"] != world or row["decision"] not in {"accept", "pending"} for row in result_list)
    ):
        raise ValueError(f"{world}: Task 15 decisions do not cover all candidates")
    sources = {(case.revision_id, case.agent): case for case in load_cases(manifest, (world,))}
    full_test = {revision_id: {} for revision_id in revision_ids}
    for (revision_id, agent), source in sources.items():
        case = by_revision[revision_id][agent]
        if case["components"] != source.components or any(case[key] != value for key, value in source.provenance.items()):
            raise ValueError(f"{world}/{revision_id}/{agent}: IAV handoff differs from verified inputs")
        _, strata, scores = _prepare(test, source.components)
        verify_audit(case, source.outcomes, scores["iav"], strata)
        full_test[revision_id][agent] = source.outcomes
    for revision_id, audits in by_revision.items():
        result = run_accept.evaluate(world, revision_id, audits, lambda: full_test[revision_id])
        if result != results[revision_id]:
            raise ValueError(f"{world}: recomputed Task 15 decision differs for {revision_id}")
    if chosen is None:
        return set(), None, {}, {}
    expected = {agent: {item.id for item in oracle_coverage(world, chosen, agent, 0, items)} for agent in AGENTS}
    full = read_revision_outcomes(PILOT / "results/outcomes" / f"{chosen}.jsonl", chosen, expected)
    dev_test = {agent: rows for agent, rows in full.items() if expected[agent] == oracle}
    selected = by_revision[chosen]
    selected_ids = {row["item_id"] for audit in selected.values() for row in audit["observed"]}
    return selected_ids, results[chosen], selected, {"dev + test": dev_test, "test": full_test[chosen]}


def load_world(world: str, items: list[Item], manifest: Path) -> WorldDelivery:
    _deletion(world)
    old_id = old_version(world)
    old_text = guide_path(old_id).read_bytes().decode("utf-8")
    old = parse_guide(old_text, old_id)
    session, used = checked_session(world, items, old.labels)
    _, revisions = load_manifest(manifest, (world,))[world]
    chosen = session["chosen"]
    posterior = session["posterior"]
    expected_candidates = {row.id for row in revisions if row.role in {"R-narrow", "R-medium", "R-broad"}} | {"none"}
    if not isinstance(posterior, dict) or posterior.keys() != expected_candidates or any(
        type(probability) not in (int, float) or not isfinite(probability) or not 0 <= probability <= 1
        for probability in posterior.values()
    ):
        raise ValueError(f"{world}: invalid fixed Task 13 posterior")
    best = max(posterior.values())
    leaders = tuple(sorted(candidate for candidate, probability in posterior.items() if probability == best))
    if chosen not in leaders:
        raise ValueError(f"{world}: fixed Task 13 choice is not a posterior maximum")
    tied_candidates = leaders if len(leaders) > 1 else ()
    if chosen == "none":
        chosen = None
    selected = next((row for row in revisions if row.id == chosen), None)
    edit = None
    updated = None
    if chosen is not None:
        if selected is None or selected.role not in {"R-narrow", "R-medium", "R-broad"}:
            raise ValueError(f"{world}: fixed session chose an unknown R candidate")
        entry = next(row for row in read_json(manifest)[world]["revisions"] if row["revision_id"] == chosen)
        edit = Edit(**entry["edit"])
        if edit.edit_id != chosen:
            raise ValueError(f"{world}: candidate edit has a different ID")
        updated = render(apply_edit(old, edit, chosen))
        if updated.encode("utf-8") != selected.guide.read_bytes():
            raise ValueError(f"{world}: applying {chosen} does not reproduce the evaluated guide")

    excluded, result, audits, pools = social_evaluation(world, chosen, revisions, items, manifest)
    if tied_candidates:
        excluded.clear()
    version = final_version(chosen, result["decision"] if result else None, posterior_tied=bool(tied_candidates))
    guide_text = updated if version == "v1.1" else old_text
    return WorldDelivery(world, old_id, version, guide_text, session, used, excluded, edit, result, audits, pools, tied_candidates)


def feedback_for(delivery: WorldDelivery) -> list[dict]:
    world = delivery.world
    exact_text, leakage, _ = _deletion(world)
    audit = read_json(llm.RUNS_DIR / "candidates" / f"{world}.json")
    if audit["world"] != world or audit["complete"] is not True:
        raise ValueError(f"{world}: Task 11 generation evidence is incomplete")
    rows = []
    for source, purpose, ids in (
        ("候选生成 seed", "seed", delivery.used["seed_ids"]),
        ("候选生成 fill", "sim_user", delivery.used["fill_ids"]),
    ):
        for item_id in ids:
            record = audit["generation"][f"task11:{world}:reason:{item_id}"]
            if record["valid"] is not True or not 1 <= len(record["request_hashes"]) <= 2:
                raise ValueError(f"{world}: missing valid Task 11 reason for {item_id}")
            reason = _parse_reason(response_text(record["request_hashes"][-1]), leakage, exact_text=exact_text)
            rows.append({"source": source, "item_id": item_id, "label": refs.get(item_id, purpose), "reason": reason})
    rows.extend({"source": "交付会话", **answer} for answer in delivery.session["answers"])
    return rows


def social_changelog(delivery: WorldDelivery, feedback: list[dict]) -> str:
    world, version, edit = delivery.world, delivery.version, delivery.selection
    previous = delivery.old_id if version == "v1.0" else f"v1.0（{delivery.old_id}）"
    lines = [
        f"# {world} CHANGELOG", "",
        f"交付版本为 `guide_{version}.md`。上一版标识为 `{previous}`。", "",
        "## 使用的反馈", "", *feedback_lines(feedback), "",
        "候选生成来源为 `results/feedback_used.json` 和 `runs/candidates/`。",
        f"提问记录为 `runs/asking/{world}/r_eig_eps01_seed0.json`。", "",
        "## 修订", "",
    ]
    if edit:
        lines.extend([
            f"会话选择 `{edit.edit_id}`，目标章节为「{edit.target_title}」，操作为 `{edit.op}`。",
            f"- 修订文字为「{edit.text}」。",
            f"- 适用条件为「{edit.applies_when}」。",
            f"- 排除条件为「{edit.excludes}」。" if edit.excludes else "- 无排除条件。",
        ])
    else:
        lines.append("会话选择 `none`，交付初始版本。")
    if delivery.tied_candidates:
        tied = "、".join(f"`{candidate}`" for candidate in delivery.tied_candidates)
        lines.append(f"后验并列未决（{tied}），交付初始版本。")
    lines.extend(["", "## IAV", ""])
    lines.extend(audit_lines(delivery.audits, delivery.decision) if edit else ["交付会话无候选可核查。"])
    lines.extend(["", "## 接受决定", ""])
    lines.extend(decision_lines(delivery.decision) if edit else ["交付会话无候选接受决定。"])
    lines.extend(["", "## 评估对照（部署时不可见）", ""])
    if edit:
        lines.extend(outcome_lines(delivery.pools, delivery.decision,
                                   f"逐条 outcome 位于 `results/outcomes/{edit.edit_id}.jsonl`。"))
    else:
        lines.append("交付会话无候选 outcome 或 `truly_good`。")
    return "\n".join(lines) + "\n"


def social_guide(delivery: WorldDelivery) -> Path:
    return DELIVER / delivery.world / f"guide_{delivery.version}.md"


def deliver_world(world: str, items: list[Item], manifest: Path) -> None:
    delivery = load_world(world, items, manifest)
    changelog = social_changelog(delivery, feedback_for(delivery))
    destination = social_guide(delivery)
    write_atomic(destination, delivery.guide_text)
    write_atomic(destination.with_name("CHANGELOG.md"), changelog)
    print(f"{world}: {destination.relative_to(PILOT)} and CHANGELOG.md")


def publish_table(items: list[Item], manifest: Path) -> None:
    worlds = [load_world(world, items, manifest) for world in WORLDS]
    manifest_rows = load_manifest(manifest, WORLDS)
    test = {item.id for item in items if item.split == "test"}
    upper = {agent: read_cell("G", agent, 0, items, guide_path("G").read_bytes()) for agent in AGENTS}
    rows, notes = [], []
    for delivery in worlds:
        world, old_id = delivery.world, delivery.old_id
        path = social_guide(delivery)
        if path.read_bytes() != delivery.guide_text.encode("utf-8"):
            raise ValueError(f"{world}: published guide differs from the verified delivery")
        if not path.with_name("CHANGELOG.md").is_file():
            raise ValueError(f"{world}: missing delivery CHANGELOG.md")
        revisions = manifest_rows[world][1]
        baseline = next(row for row in revisions if row.role == "baseline")
        selected = next((row for row in revisions if delivery.selection and row.id == delivery.selection.edit_id), None)
        feedback_test = set(delivery.used["feedback_ids"]) & test
        eligible = test - feedback_test - delivery.excluded_audit
        if not eligible:
            raise ValueError(f"{world}: no test samples remain after Task 16 exclusions")
        reference = {item_id: refs.get(item_id, "oracle_eval") for item_id in sorted(eligible)}
        baseline_dev = len(set(delivery.used["fill_ids"]) | set(delivery.used["baseline_ids"]))
        for agent in AGENTS:
            old = read_cell(old_id, agent, 0, items, guide_path(old_id).read_bytes())
            delivered = read_world_job(world, Job(selected.id, selected.guide, agent, 0), items) if delivery.version == "v1.1" else old
            compared = read_world_job(world, Job(baseline.id, baseline.guide, agent, 0), items)
            metrics = [accuracy(predictions, reference) for predictions in (old, upper[agent], delivered, compared)]
            audit_count = len(delivery.audits[agent]["observed"]) if delivery.excluded_audit else 0
            method_budget = 60 + delivery.used["n_fill"] + delivery.session["n_q"] + audit_count
            rows.append((world, agent, metrics, method_budget, 60 + baseline_dev))
        audit_reads = sum(len(case["observed"]) for case in delivery.audits.values()) if delivery.excluded_audit else 0
        baseline_reads = len(delivery.used["fill_ids"]) + len(delivery.used["baseline_ids"])
        notes.append(
            f"- {world} 共用 {len(eligible)}/{len(test)} 条 test。按 `feedback_used` 排除 {len(feedback_test)} 条，"
            f"按固定交付会话的 `iav_verify` 排除 {len(delivery.excluded_audit)} 条不同样本（{audit_reads} 次模拟核查）。"
            f"交付 {delivery.version}。baseline 使用 {baseline_dev} 条不同的 dev 样本，"
            f"补样和随机抽样共 {baseline_reads} 次模拟判读。"
        )
    path = PILOT / "results/table7_e2e.md"
    write_atomic(path, table7(rows, notes))
    print(f"{path.relative_to(PILOT)}: {len(rows)} world-agent rows")


def evaluate_t(config: str, evidence: dict) -> tuple[dict, dict, dict]:
    items = run_toxicn.load_items()
    test = [item for item in items if item.split == "test"]
    guide = run_toxicn.load_guide()
    old = {}
    for agent in AGENTS:
        rows = run_toxicn.completed_baseline(items, agent, 0)
        if len(rows) != len(items):
            raise ValueError(f"ToxiCN {agent} rep0: {len(rows)}/{len(items)} baseline records")
        run_accept.validate_t_records([rows[item.id] for item in test], guide.labels)
        old[agent] = {item.id: Annotation(**rows[item.id]) for item in test}
    annotations = {
        (job.agent, job.configured): run_accept.read_t_job(job, test, guide, config if job.configured else "")
        for job in run_accept.T_JOBS
    }
    proxy_old, proxy_new = annotations["PROXY", False], annotations["PROXY", True]
    revision = run_accept.REVISION
    references = {item.id: refs.get(item.id, "oracle_eval") for item in test}
    full = {agent: {} for agent in AGENTS}
    audits = evidence["audits"]
    if set(audits) != set(AGENTS):
        raise ValueError("T: wrong IAV agent coverage")
    similarity = {item.id: char_trigram_jaccard(item.text, config) for item in test}
    for agent in AGENTS:
        components = {}
        after = annotations[agent, True]
        for item_id, ref in references.items():
            before = old[agent][item_id]
            full[agent][item_id] = Outcome(
                revision, agent, item_id, before.label, after[item_id].label, ref, outcome(before, after[item_id], ref)
            )
            components[item_id] = {
                "scope": 0, "cat_hit": 0, "sim": similarity[item_id],
                "proxy_flip": int(proxy_old[item_id].label != proxy_new[item_id].label),
                "old_disagree": int(old["A"][item_id].label != old["B"][item_id].label),
                "proxy_disagree": int(before.label != proxy_old[item_id].label),
            }
        case = audits[agent]
        if (case["agent"], case["revision_id"], case["components"]) != (agent, revision, components):
            raise ValueError(f"T/{agent}: IAV components differ from the verified annotations")
        _, strata, scores = _prepare(references, components)
        verify_audit(case, full[agent], scores["iav"], strata)
    sampled = {row["item_id"] for case in audits.values() for row in case["observed"]}
    audited = distinct_ids(evidence["iav_verify_ids"], references.keys(), "T Task 15 verified IDs")
    if audited != sampled:
        raise ValueError("T: Task 15 verified IDs differ from the fixed audit samples")
    result = {"status": "evaluated", **run_accept.evaluate("T", revision, audits, lambda: full)}
    if result != evidence["result"]:
        raise ValueError("T: recomputed result differs from runs/accept/T.json")
    return result, audits, {"test": full}


def t_feedback(prerequisites: dict) -> list[dict]:
    from run_triage import _path

    groups = {
        row["group_id"]: row for row in run_toxicn.read_jsonl(_path("T")) if row["source"] == "seed"
    }
    feedback = []
    for group_id in prerequisites["eligible_group_ids"]:
        group = groups[group_id]
        answers = {}
        for row in group["pairs"]:
            if answers.setdefault(row["item_id"], row["reference"]) != row["reference"]:
                raise ValueError(f"T/{group_id}: source answers differ between agents")
        feedback.extend({
            "source": f"{group_id}（{group['decision']}）", "item_id": item_id, "label": answers[item_id],
            "reason": None,
        } for item_id in group["item_ids"])
    return feedback


def t_delivery() -> tuple[str, str | None]:
    config, prerequisites = run_accept.t_prerequisites()
    evidence = read_json(llm.RUNS_DIR / "accept/T.json")
    if evidence["prerequisites"] != prerequisites:
        raise ValueError("T: verification record differs from the current triage")
    lines = [
        "# ToxiCN CHANGELOG", "",
        f"依据为 `{prerequisites['group_completion']}`、"
        f"`{prerequisites['triage_completion']}` 和 `runs/accept/T.json`。", "",
    ]
    if config is None:
        if (
            evidence["result"] != {"status": "no_eligible_groups"} or evidence["iav_verify_ids"] != []
            or run_accept.CONFIG_PATH.exists() or (llm.RUNS_DIR / "exec_config/T.jsonl").exists()
        ):
            raise ValueError("T: no eligible seed group, but configuration or evaluation evidence exists")
        lines.extend([
            "交付 `guide_v1.0.md`，来源为完整原指南 `guides/T/G.md`。本轮无 v1.1 执行配置。", "",
            "## 分流与反馈", "",
            f"seed 组共 {prerequisites['seed_groups']} 组。"
            f"execution 为 {prerequisites['seed_execution']} 组，mixed 为 {prerequisites['seed_mixed']} 组，"
            f"分流无效为 {prerequisites['seed_invalid']} 组。无组进入清单生成。", "",
            "## 修订与 IAV", "",
            "本轮在生成配置之前停止，未开展配置 IAV。", "",
            "## 接受决定", "",
            "本轮无配置可供裁决。", "",
            "## 评估对照（部署时不可见）", "",
            "本轮无修订 outcome 或 `truly_good`。", "",
        ])
        original = (PILOT / "guides/T/G.md").read_bytes().decode("utf-8")
        return "\n".join(lines), original

    result, audits, pools = evaluate_t(config, evidence)
    lines.extend([
        "执行配置为 `exec_config_v1.1.txt`。上一版标识为原始执行方式（`guides/T/G.md`）。", "",
        "## 使用的反馈", "",
        *feedback_lines(t_feedback(prerequisites)), "",
        "Task 8 采用 seed 参考标签和 A/B 原始标注生成执行清单。", "",
        "## 修订", "",
        "执行配置用于 ToxiCN 的 seed 分流所识别的 execution 或 mixed 问题。"
        "每条清单的具体适用条件及排除条件以原文为准。", "",
        *[f"> {line}" for line in config.splitlines()], "",
        "## IAV", "", *audit_lines(audits, result), "",
        "## 接受决定", "", *decision_lines(result), "",
        "## 评估对照（部署时不可见）", "",
        *outcome_lines(pools, result, "全 test outcome 来自 Task 5 原始标注与 Task 15 配置标注。"),
        "",
    ])
    return "\n".join(lines), None


def t_changelog() -> str:
    changelog, _ = t_delivery()
    return changelog


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="check SocialTC inputs without publishing")
    world = commands.add_parser("world", help="publish one SocialTC guide and changelog")
    world.add_argument("--world", required=True, choices=WORLDS)
    commands.add_parser("table", help="publish Table 7 for all SocialTC worlds")
    tox = commands.add_parser("t", help="verify and publish the ToxiCN delivery independently")
    tox.add_argument("--check", action="store_true", help="verify evidence without publishing")
    args = parser.parse_args(argv)

    errors = (OSError, ValueError, KeyError, TypeError, IndexError)
    try:
        if args.command == "t":
            changelog, original = t_delivery()
            destination = DELIVER / "T/CHANGELOG.md"
            if not args.check:
                if original is not None:
                    write_atomic(destination.with_name("guide_v1.0.md"), original)
                write_atomic(destination, changelog)
            action = "verified T inputs" if args.check else str(destination.parent.relative_to(PILOT))
            print(f"T: {action}")
            return 0

        items = load_items()
        if args.command == "world":
            deliver_world(args.world, items, args.manifest)
        elif args.command == "table":
            publish_table(items, args.manifest)
        else:
            blocked = False
            for world in WORLDS:
                try:
                    load_world(world, items, args.manifest)
                    print(f"{world}: verified delivery inputs")
                except errors as error:
                    print(f"BLOCKED: {error}")
                    blocked = True
            return 2 if blocked else 0
    except errors as error:
        print(f"BLOCKED: {error}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
