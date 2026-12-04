"""Build a review protocol for a category pair observed in local triage."""

from itertools import product
import json

from compile_guide_revision import require_text
from replay_diagnostic_selection import digest
from replay_policy_feedback import DEFER_RULE, conditions_for, replay


def propose_protocol(triage_path, guide_path, task, first, second, *, conditions_path=None):
    from haiscope import validate_clauses

    require_text(task, "Task")
    for category in (first, second):
        require_text(category, "Category")
    if first == second or DEFER_RULE in (first, second):
        raise ValueError("Supply two distinct category names")
    categories = sorted((first, second))
    triage_raw, guide_raw = triage_path.read_bytes(), guide_path.read_bytes()
    triage = json.loads(triage_raw)
    if triage["input_sha256"]["guide"] != digest(guide_raw):
        raise ValueError("Triage does not match the frozen guide")
    matches = [pair for pair in triage["category_pair_candidates"]
               if pair["task"] == task and pair["categories"] == categories]
    if len(matches) != 1:
        raise ValueError("Choose one observed category pair for the supplied task")

    examples = matches[0]["cases"]
    clauses = list(dict.fromkeys(clause for case in examples for label in categories
                                 for row in case["evidence_by_category"][label] for clause in row["guide_clauses"]))
    validate_clauses(clauses, guide_raw.decode("utf-8-sig"), "Category pair")
    protocol = {"categories": categories, "guide_clauses": clauses, "cases": [],
                "triage_source": {"sha256": digest(triage_raw), "task": task,
                                  "guide_sha256": digest(guide_raw),
                                  "candidate_case_ids": [case["id"] for case in examples]}}
    if conditions_path is not None:
        protocol["conditions"] = json.loads(conditions_path.read_bytes())
    conditions = conditions_for(protocol)
    if len(conditions) > 5:
        raise ValueError("Enumerate at most five conditions automatically; supply policies directly for larger protocols")
    decisions = product((*categories, DEFER_RULE), repeat=len(conditions))
    protocol["policies"] = [{"id": f"policy-{number:02d}", "decisions": dict(zip(conditions, values, strict=True))}
                            for number, values in enumerate(decisions, 1)]
    replay(protocol, [])
    return protocol
