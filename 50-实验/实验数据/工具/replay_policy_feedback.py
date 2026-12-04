"""Replay choice feedback for a two-category boundary without modifying the guide."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


DEFAULT_CONDITIONS = {"action": "主要功能为操作指导", "explanation": "主要功能为解释说明", "balanced": "操作指导和解释说明并重"}
DEFER_RULE = "defer_rule"
CHOICES = ("choose", DEFER_RULE, "unresolved", "reject_options")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def index(rows, name):
    values = {row["id"]: row for row in rows}
    if len(values) != len(rows) or any(not key for key in values):
        raise ValueError(f"Duplicate or empty ID in {name}")
    return values


def conditions_for(protocol):
    conditions = protocol.get("conditions", DEFAULT_CONDITIONS)
    if not isinstance(conditions, dict) or not conditions or any(
            not isinstance(key, str) or not key.strip() or key == "unknown" or key.splitlines() != [key]
            or not isinstance(text, str) or not text.strip() or text.splitlines() != [text]
            for key, text in conditions.items()):
        raise ValueError("conditions must map nonempty condition IDs to single-line descriptions; unknown is reserved")
    return conditions


def gate(case, categories, *, task=None, conditions=DEFAULT_CONDITIONS):
    if task is not None and case.get("task") != task:
        return "outside_protocol_task"
    qualifications = case["qualifications"]
    if set(qualifications) != set(categories):
        raise ValueError(f"{case['id']}: qualification categories differ from the protocol")
    if any(value not in ("yes", "no", "unknown") for value in qualifications.values()):
        raise ValueError(f"{case['id']}: invalid qualification")
    if case["third_competitor"] not in ("yes", "no", "unknown"):
        raise ValueError(f"{case['id']}: invalid competitor state")
    if case["function"] not in (*conditions, "unknown"):
        raise ValueError(f"{case['id']}: invalid condition")
    if case["third_competitor"] == "yes":
        return "third_competitor"
    if "no" in qualifications.values():
        return "one_or_more_ineligible"
    if "unknown" in qualifications.values() or case["third_competitor"] == "unknown":
        return "qualification_or_competition_unresolved"
    if case["function"] == "unknown":
        return "function_unresolved"
    return "applicable"


def validate_policies(policies, categories, conditions):
    if len(policies) < 2:
        raise ValueError("Expected at least two candidate policies")
    for policy_id, policy in policies.items():
        decisions = policy["decisions"]
        if set(decisions) != set(conditions) or any(
                value is not None and value not in (*categories, DEFER_RULE) for value in decisions.values()):
            raise ValueError(f"{policy_id}: invalid function-to-decision map")


def question(case_id, predictions, unknown):
    if unknown:
        return {"id": case_id, "status": unknown}
    counts = Counter(predictions.values())
    undecided = counts.pop(None, 0)
    if undecided and len(counts) < 2:
        state = "scope_unresolved" if counts else "no_label_prediction"
        return {"id": case_id, "status": state, "predictions": predictions}
    if len(counts) < 2:
        return {"id": case_id, "status": "same_prediction", "predictions": predictions}
    return {"id": case_id, "status": "choice_candidate", "predictions": predictions,
            "worst_case_eliminated": len(predictions) - undecided - max(counts.values())}


def replay(protocol, feedback):
    categories = protocol["categories"]
    if len(categories) != 2 or len(set(categories)) != 2 or DEFER_RULE in categories:
        raise ValueError("Expected two distinct categories")
    cases = index(protocol["cases"], "cases")
    policies = index(protocol["policies"], "policies")
    conditions = conditions_for(protocol)
    validate_policies(policies, categories, conditions)
    task = protocol.get("triage_source", {}).get("task")
    gates = {i: gate(case, categories, task=task, conditions=conditions) for i, case in cases.items()}
    predictions = {
        i: {p: policy["decisions"][case["function"]] for p, policy in policies.items()}
        for i, case in cases.items() if gates[i] == "applicable"
    }
    events = []
    seen = set()
    active = list(policies)
    review_needed = False
    for entry in feedback:
        case_id, kind = entry["case_id"], entry["kind"]
        if case_id in seen or case_id not in cases or kind not in CHOICES:
            raise ValueError(f"{case_id}: invalid or duplicate feedback")
        budget = entry.get("seconds")
        if budget is not None and (type(budget) is not int or budget <= 0):
            raise ValueError(f"{case_id}: review time must be a positive count of seconds")
        seen.add(case_id)
        eliminated = []
        if kind in ("choose", DEFER_RULE):
            label = entry.get("label")
            decision = label if kind == "choose" else DEFER_RULE
            if ((kind == "choose" and label not in categories) or (kind == DEFER_RULE and label is not None)
                    or gates[case_id] != "applicable"
                    or entry.get("accepted_both_categories") is not True):
                raise ValueError(f"{case_id}: a policy choice requires the accepted dual-qualification premise")
            eliminated = [p for p in active if predictions[case_id][p] not in (None, decision)]
            active = [p for p in active if p not in eliminated]
        elif entry.get("label") is not None:
            raise ValueError(f"{case_id}: unresolved or rejected options cannot include a label")
        elif kind == "reject_options":
            review_needed = True
        event = {"case_id": case_id, "kind": kind, "label": entry.get("label"),
                 "eliminated": eliminated, "remaining": list(active), "seconds": budget}
        if "source_kind" in entry:
            event["source_kind"] = entry["source_kind"]
        events.append(event)

    queue = []
    for case_id in cases:
        if case_id in seen:
            continue
        selected = {p: predictions[case_id][p] for p in active} if case_id in predictions else {}
        queue.append(question(case_id, selected, None if gates[case_id] == "applicable" else gates[case_id]))
    choose = [item for item in queue if item["status"] == "choice_candidate"]
    choose.sort(key=lambda item: (-item["worst_case_eliminated"], item["id"]))
    if not active or review_needed:
        outcome = "reconsider_candidates"
    elif choose:
        outcome = "eligible_choice_available"
    else:
        outcome = "no_separating_choice_in_pool"
    return {
        "prediction_table": predictions, "gate_by_case": gates, "feedback_trace": events,
        "remaining_candidates": active, "unreviewed_pool": queue,
        "next_choice_id": choose[0]["id"] if outcome == "eligible_choice_available" else None,
        "outcome": outcome, "observations": len(events),
        "timed_observations": sum(row["seconds"] is not None for row in events),
        "guide_state": "candidate_only",
    }


def reference_label(raw, case_id, text_sha256):
    source = json.loads(raw)
    if not isinstance(source["source"], str) or not source["source"].strip():
        raise ValueError("Reference bank must identify its source")
    matches = [row for row in source["labels"] if row["id"] == case_id]
    if len(matches) != 1 or matches[0]["text_sha256"] != text_sha256:
        raise ValueError(f"{case_id}: reference bank must contain one answer for the exact source text")
    return matches[0]["label"]


def source_hashes(entries, workspace):
    hashes = {}
    for row in entries:
        ref = row["record"]
        location = (workspace / ref["path"]).resolve()
        if not location.is_relative_to(workspace):
            raise ValueError("Feedback record must be inside the workspace")
        raw = location.read_bytes()
        if row.get("source_kind") == "existing_reference":
            if ref["sha256"] != sha256(raw) or reference_label(raw, row["case_id"], ref["text_sha256"]) != row["label"]:
                raise ValueError(f"{row['case_id']}: reference answer differs from the recorded source")
        elif not ref["excerpt"].strip() or ref["excerpt"] not in raw.decode("utf-8-sig"):
            raise ValueError(f"{row['case_id']}: feedback excerpt not found")
        hashes[ref["path"]] = sha256(raw)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("protocol", "feedback", "guide", "workspace", "output"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        protocol, feedback = read(args.protocol), read(args.feedback)
        guide = args.guide.read_bytes()
        text = guide.decode("utf-8-sig")
        if not protocol["guide_clauses"] or any(not span.strip() or span not in text for span in protocol["guide_clauses"]):
            raise ValueError("The boundary clauses do not match the frozen guide")
        result = replay(protocol, feedback)
        result["input_sha256"] = {"protocol": sha256(args.protocol.read_bytes()),
                                  "feedback": sha256(args.feedback.read_bytes()),
                                  "guide": sha256(guide), "tool": sha256(Path(__file__).read_bytes()),
                                  "sources": source_hashes(feedback, args.workspace.resolve())}
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(result, output, ensure_ascii=False, indent=2)
            output.write("\n")
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
