"""Prepare a blank, source-bound qualification worksheet for one reviewer."""

import json

from compile_guide_revision import require_text
from replay_diagnostic_selection import digest
from replay_policy_feedback import conditions_for, replay
from scope_consensus import index_cases


def prepare_qualification(protocol_path, guide_path, cases_path, reviewer_id, case_ids):
    from haiscope import validate_clauses

    require_text(reviewer_id, "Reviewer ID")
    protocol_raw, guide_raw, cases_raw = (path.read_bytes() for path in (protocol_path, guide_path, cases_path))
    protocol = json.loads(protocol_raw)
    replay(protocol, [])
    clauses = protocol["guide_clauses"]
    validate_clauses(clauses, guide_raw.decode("utf-8-sig"), "Policy protocol")
    source = protocol.get("triage_source", {})
    guide_hash = digest(guide_raw)
    if source.get("guide_sha256", guide_hash) != guide_hash:
        raise ValueError("The protocol does not match the frozen guide")
    cases = index_cases(json.loads(cases_raw), "Case pool")
    selected = case_ids or source.get("candidate_case_ids") or list(cases)
    if not selected or len(selected) != len(set(selected)):
        raise ValueError("Select at least one distinct case ID for qualification")
    assessed_ids = {row["id"] for row in protocol["cases"]}
    categories = protocol["categories"]
    task = source.get("task")
    case_sources, reviews = [], []
    for case_id in selected:
        case = cases.get(case_id)
        if case is None or case_id in assessed_ids or (task is not None and case.get("task") != task):
            raise ValueError(f"{case_id}: case is absent, already assessed or outside the protocol task")
        require_text(case["text"], f"{case_id}: case text")
        case_sources.append({key: case[key] for key in ("id", "task", "text") if key in case})
        reviews.append({"id": case_id, "qualifications": dict.fromkeys(categories, "unknown"),
                        "third_competitor": "unknown", "function": "unknown",
                        "evidence": {"qualifications": {label: [] for label in categories},
                                     "third_competitor": [], "function": []}})
    return {"reviewer_id": reviewer_id, "guide_sha256": guide_hash, "cases_sha256": digest(cases_raw),
            "protocol_sha256": digest(protocol_raw), "guide_clauses": clauses, "case_sources": case_sources,
            "conditions": conditions_for(protocol), "reviews": reviews}
