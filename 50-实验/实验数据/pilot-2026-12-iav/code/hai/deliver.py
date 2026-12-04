"""Render Task 16 artifacts from verified upstream evidence."""

from collections import Counter
from collections.abc import Mapping

from .iav import estimate, prefix_audit
from .schemas import Annotation, Outcome


AUDIT_K = 40
AUDIT_SEED = 0
METRICS = ("regress", "fix", "s2_changes")
KINDS = ("fix", "regress", "still_right", "still_wrong", "invalid")
AGENTS = ("A", "B")


def final_version(chosen: str | None, decision: str | None, *, posterior_tied: bool = False) -> str:
    if chosen in {None, "none"} and decision is None:
        return "v1.0"
    if chosen not in {None, "none"} and decision in {"accept", "pending"}:
        return "v1.1" if decision == "accept" and not posterior_tied else "v1.0"
    raise ValueError("Selection and Task 15 decision do not match")


def accuracy(records: Mapping[str, Annotation], references: Mapping[str, str]) -> tuple[int, int, int]:
    if not references or not references.keys() <= records.keys():
        raise ValueError("Missing annotations or empty eligible test set")
    correct = sum(records[item_id].valid and records[item_id].label == ref for item_id, ref in references.items())
    invalid = sum(not records[item_id].valid for item_id in references)
    return correct, len(references), invalid


def _counts(rows: list[Outcome], strata: dict[str, str]) -> Counter:
    counts = Counter(row.kind for row in rows)
    counts["s2_changes"] = sum(
        row.kind != "invalid" and row.old != row.new and strata[row.item_id] == "S2"
        for row in rows
    )
    return counts


def verify_audit(case: dict, records: Mapping[str, Outcome], scores: dict, strata: dict) -> None:
    """Recompute the fixed sample and estimates from the verified outcomes."""
    if (
        (case["k"], case["seed"]) != (AUDIT_K, AUDIT_SEED)
        or case["strata"] != strata or case["iav_score"] != scores
        or records.keys() != strata.keys() or scores.keys() != strata.keys()
        or case["N_S2"] != sum(value == "S2" for value in strata.values())
    ):
        raise ValueError("IAV pool, scores, or parameters do not match")

    prefix, audits = prefix_audit(strata, scores, strata, AUDIT_K, AUDIT_SEED)
    observed_ids = prefix + [item_id for ids in audits.values() for item_id in ids]
    if (
        case["prefix"] != prefix or case["audit"] != audits
        or [Outcome(**row) for row in case["observed"]] != [records[item_id] for item_id in observed_ids]
    ):
        raise ValueError("IAV selected IDs or observed outcomes do not match")

    population = Counter(strata.values())
    population.subtract(strata[item_id] for item_id in prefix)
    prefix_counts = _counts([records[item_id] for item_id in prefix], strata)
    audit_counts = {
        stratum: _counts([records[item_id] for item_id in ids], strata)
        for stratum, ids in audits.items()
    }
    expected_estimates = {
        metric: estimate(prefix_counts[metric], {
            stratum: (population[stratum], len(ids), audit_counts[stratum][metric])
            for stratum, ids in audits.items() if metric != "s2_changes" or stratum == "S2"
        })
        for metric in METRICS
    }
    if case["estimates"] != expected_estimates:
        raise ValueError("IAV estimates do not match the audited outcomes")


def md_cell(value: object) -> str:
    if value is None or value == "":
        return "—"
    return (
        str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace("|", "&#124;").replace("\r\n", "<br>").replace("\n", "<br>")
    )


def feedback_lines(rows: list[dict]) -> list[str]:
    if not rows:
        return ["无反馈记录。"]
    columns = ("source", "item_id", "label", "reason")
    return [
        "| 来源 | 样本 ID | 回答 | 理由 |",
        "| --- | --- | --- | --- |",
        *["| " + " | ".join(md_cell(row[key]) for key in columns) + " |" for row in rows],
    ]


def audit_lines(audits: dict, result: dict) -> list[str]:
    lines = [
        f"k = {AUDIT_K}，seed = {AUDIT_SEED}，test 池 {result['N']} 条，S2 {result['N_S2']} 条。",
        "",
        "| Agent | 事件 | 估计值 | 下界 | 上界 |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for agent in AGENTS:
        for event in METRICS:
            row = audits[agent]["estimates"][event]
            lines.append(f"| {agent} | {event} | {row['point']:.8g} | {row['lower']} | {row['upper']} |")
    return lines


def outcome_lines(pools: dict, result: dict, source: str) -> list[str]:
    lines = ["| 样本池 | Agent | 总数 | " + " | ".join(KINDS) + " |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for pool, agents in pools.items():
        for agent, outcomes in agents.items():
            counts = Counter(row.kind for row in outcomes.values())
            values = " | ".join(str(counts[kind]) for kind in KINDS)
            lines.append(f"| {pool} | {agent} | {sum(counts.values())} | {values} |")
    truth = str(result["truly_good"]).lower()
    return [*lines, "", f"test 池的 `truly_good` 为 `{truth}`。", source]


def decision_lines(result: dict) -> list[str]:
    return [
        f"Task 15 决定为 `{result['decision']}`。",
        *(["未满足的条件", "", *[f"- `{failure}`" for failure in result["failures"]]]
          if result["failures"] else ["所有接受条件均满足。"]),
    ]


def table7(rows: list[tuple], exclusions: list[str]) -> str:
    lines = [
        "# Table 7｜端到端比较",
        "",
        "准确率为 rep0 的正确数 / 共用 test 样本数。无效输出计入分母并单列。",
        "",
        "| 世界 | Agent | G-i | G | 交付版本 | baseline | 本方法预算 | baseline 预算 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for world, agent, metrics, budget, baseline_budget in rows:
        cells = [
            f"{correct / total:.2%} ({correct}/{total}，无效 {invalid})"
            for correct, total, invalid in metrics
        ]
        lines.append(f"| {world} | {agent} | {' | '.join(cells)} | {budget} | {baseline_budget} |")
    return "\n".join([*lines, "", *exclusions]) + "\n"
