"""Merge separately authored scope assessments into an existing policy protocol."""

from compile_guide_revision import require_text
from replay_policy_feedback import DEFAULT_CONDITIONS, conditions_for


ELIGIBILITY = ("yes", "no", "unknown")


def records(value, name):
    if not isinstance(value, list) or any(not isinstance(row, dict) for row in value):
        raise ValueError(f"{name} must be an array of objects")
    return value


def index_cases(rows, name):
    indexed = {}
    for row in records(rows, name):
        case_id = row["id"]
        require_text(case_id, f"{name}: case ID")
        if case_id in indexed:
            raise ValueError(f"{name}: duplicate case ID {case_id}")
        indexed[case_id] = row
    return indexed


def checked_map(value, keys, name):
    if not isinstance(value, dict) or value.keys() - set(keys):
        raise ValueError(f"{name}: unexpected fields")
    return value


def assess(value, choices, quotes, text, name, minimum=0):
    if value is not None and value not in choices:
        raise ValueError(f"{name}: invalid assessment {value!r}")
    if not isinstance(quotes, list):
        raise ValueError(f"{name}: evidence must be an array of quotes")
    for quote in quotes:
        require_text(quote, f"{name}: quote")
        if quote not in text:
            raise ValueError(f"{name}: quote is not in the case text")
    if value is None:
        return {"reported": None, "effective": "unknown", "quotes": quotes, "status": "missing_field"}
    if len(set(quotes)) < minimum:
        return {"reported": value, "effective": "unknown", "quotes": quotes, "status": "missing_evidence"}
    return {"reported": value, "effective": value, "quotes": quotes, "status": "recorded"}


def reviewer_assessment(row, categories, text, name, conditions=DEFAULT_CONDITIONS):
    qualifications = checked_map(row.get("qualifications", {}), categories, f"{name}: qualifications")
    evidence = checked_map(row.get("evidence", {}), ("qualifications", "third_competitor", "function"), name)
    qualification_quotes = checked_map(evidence.get("qualifications", {}), categories, f"{name}: qualification evidence")
    for field in ("third_competitor", "function"):
        if field in row and row[field] is None:
            raise ValueError(f"{name}/{field}: use the 'unknown' assessment for an unresolved field")
    for category, value in qualifications.items():
        if value is None:
            raise ValueError(f"{name}/{category}: use the 'unknown' assessment for an unresolved field")
    competitor, function = row.get("third_competitor"), row.get("function")
    return {
        "qualifications": {category: assess(qualifications.get(category), ELIGIBILITY,
                                             qualification_quotes.get(category, []), text, f"{name}/{category}",
                                             minimum=int(qualifications.get(category) == "yes"))
                           for category in categories},
        "third_competitor": assess(competitor, ELIGIBILITY, evidence.get("third_competitor", []), text,
                                  f"{name}/third_competitor", minimum=int(competitor == "yes")),
        "function": assess(function, (*conditions, "unknown"), evidence.get("function", []), text, f"{name}/function",
                           minimum=2 if conditions is DEFAULT_CONDITIONS and function == "balanced" else int(function in conditions)),
    }


def consensus(values):
    distinct = set(values)
    return distinct.pop() if len(distinct) == 1 else "unknown"


def merge_reviews(protocol, cases, packets, hashes):
    categories = protocol["categories"]
    if (not isinstance(categories, list) or len(categories) != 2
            or any(not isinstance(label, str) or not label.strip() for label in categories)
            or categories[0] == categories[1]):
        raise ValueError("The protocol must define two distinct category names")
    previous = index_cases(protocol["cases"], "Protocol")
    conditions = conditions_for(protocol)
    by_case = index_cases(cases, "Case pool")
    task_scoped = protocol.get("triage_source", {}).get("task") is not None
    for case_id, case in by_case.items():
        if case_id in previous:
            raise ValueError(f"{case_id}: case ID is already in the protocol")
        require_text(case["text"], f"{case_id}: case text")
        if task_scoped:
            require_text(case.get("task"), f"{case_id}: task for scoped policy")

    reviewers, seen = {}, set()
    for packet in records(packets, "Review packets"):
        reviewer = packet["reviewer_id"]
        require_text(reviewer, "Reviewer ID")
        identifier = reviewer.strip().casefold()
        if identifier in seen:
            raise ValueError(f"{reviewer}: duplicate reviewer ID")
        seen.add(identifier)
        for source in ("guide", "cases"):
            if packet[f"{source}_sha256"] != hashes[source]:
                raise ValueError(f"{reviewer}: review packet does not match the frozen {source}")
        if "protocol_sha256" in packet and packet["protocol_sha256"] != hashes["protocol"]:
            raise ValueError(f"{reviewer}: review packet does not match the frozen protocol")
        review_rows = index_cases(packet["reviews"], f"Reviewer {reviewer}")
        reviewers[reviewer] = review_rows
        if review_rows.keys() - by_case.keys():
            raise ValueError(f"{reviewer}: review contains unknown case IDs")
    if len(reviewers) < 2:
        raise ValueError("At least two distinct reviewer IDs are required")

    appended, audit_cases = [], []
    for case_id, case in by_case.items():
        missing = [reviewer for reviewer, rows in reviewers.items() if case_id not in rows]
        assessments = {reviewer: reviewer_assessment(rows.get(case_id, {}), categories, case["text"],
                                                     f"{case_id}/{reviewer}", conditions)
                       for reviewer, rows in reviewers.items()}
        votes = assessments.values()
        merged = {
            "qualifications": {category: consensus(row["qualifications"][category]["effective"] for row in votes)
                               for category in categories},
            "third_competitor": consensus(row["third_competitor"]["effective"] for row in votes),
            "function": consensus(row["function"]["effective"] for row in votes),
        }
        entry = {"id": case_id, **merged}
        if task_scoped:
            entry["task"] = case["task"]
        appended.append(entry)
        audit_cases.append({"id": case_id, "consensus": merged, "missing_reviewers": missing, "reviewers": assessments})
    return {**protocol, "cases": [*protocol["cases"], *appended]}, audit_cases
