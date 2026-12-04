"""Verify and score a completed SocialTC scope-patch development run."""

import argparse
from collections import Counter
import json
from pathlib import Path

from local_trial_request_log import digest, read, verify_stage
from run_local_socialtc_scope_pair import FIELDS, GUIDE, apply_scope, body, parse_fields
from run_local_socialtc_name_check import INSTRUCTION, category_ids
from score_attribution_pairs import TRANSITIONS, score


def anchors(fields, article):
    evidence = fields.get("evidence") if isinstance(fields, dict) else None
    evidence = evidence if isinstance(evidence, dict) else {}
    result = {}
    for field in FIELDS:
        quote = evidence.get(field)
        if not isinstance(quote, str) or not quote.strip():
            result[field] = "missing_or_empty"
        else:
            result[field] = "verbatim" if quote in article else "not_verbatim"
    return result


def audit(directory):
    filenames = ("preset.json", "old.json", "old.requests.jsonl", "scope-freeze.json",
                 "scope-evaluation-references.json", "scope.json", "scope.requests.jsonl",
                 "scope.responses.jsonl")
    files = {name: directory / name for name in filenames}
    hashes = {name: digest(path.read_bytes()) for name, path in files.items()}
    preset, old, freeze, reference, output = (read(files[name]) for name in (
        "preset.json", "old.json", "scope-freeze.json", "scope-evaluation-references.json", "scope.json",
    ))
    if (freeze["baseline_manifest"] != old["manifest"]
            or any(hashes[name] != freeze["sha256"][name] for name in ("old.json", "old.requests.jsonl"))
            or hashes["preset.json"] != old["manifest"]["preset_sha256"]
            or hashes["scope-freeze.json"] != output["scope_freeze_sha256"]
            or files["scope-evaluation-references.json"].stat().st_mtime_ns
            >= files["scope.requests.jsonl"].stat().st_mtime_ns):
        raise ValueError("The completed pair differs from the frozen run")

    cases = {case["id"]: case for case in preset["cases"]}
    ids = freeze["case_ids"]
    guide = GUIDE.read_text(encoding="utf-8-sig")
    if digest(GUIDE.read_bytes()) != preset["guide_sha256"]:
        raise ValueError("Guide revision differs from the paired run")
    settings = preset["generation"]
    old_records, records = old["records"], output["records"]
    verified = verify_stage(files["old.requests.jsonl"], [
        (i, body(guide, case, settings, INSTRUCTION)) for i, case in cases.items()
    ], old_records)
    verified_scope = verify_stage(files["scope.requests.jsonl"], [
        (i, body(guide, cases[i], settings, freeze["scope_instruction"])) for i in ids
    ], records)
    if verified != freeze["verified_old_requests"] or verified_scope != output["verified_scope_requests"]:
        raise ValueError("A request verification result differs from the recorded run")
    response_rows = [json.loads(line) for line in files["scope.responses.jsonl"].read_bytes().splitlines()]
    if response_rows != [{"id": i, **records[i]} for i in ids] or ids != [row["id"] for row in reference["rows"]]:
        raise ValueError("Scope outputs or scoring references differ from the frozen cohort")

    categories = ["生活常识", "百科知识"]
    names = category_ids(guide)
    cohort, before, after, rows = [], {}, {}, []
    blocked_with_conflict = []
    for ref in reference["rows"]:
        case_id, expected = ref["id"], ref["label"]
        record = records[case_id]
        fields = parse_fields(record["visible"])
        old_label = old_records[case_id].get("emitted_category")
        label, route = apply_scope(fields, cases[case_id]["text"], old_label, categories)
        if (old_label, label, route, fields) != tuple(record[key] for key in ("old", "new", "route", "fields")):
            raise ValueError(f"{case_id}: scope replay differs from the saved outcome")
        conflict = (ref["scope_expectation"] == "life_knowledge_fails_professional_advice_exclusion"
                    and isinstance(fields, dict) and fields["everyday"] == "yes")
        if conflict and route != "applicable":
            blocked_with_conflict.append(case_id)
        changed = old_label != label
        outcome = None
        if expected is not None:
            cohort.append({"id": case_id, "expected": expected, "stratum": ref["stratum"]})
            before[case_id], after[case_id] = old_label, label
            if old_label is not None and label is not None:
                outcome = TRANSITIONS[old_label == expected, label == expected]
        rows.append({"id": case_id, "old": old_label, "new": label, "route": route, "changed": changed,
                     "reference": expected, "reference_source": ref["label_source"],
                     "label_outcome": outcome, "scope_expectation": ref["scope_expectation"],
                     "scope_review_conflict": conflict, "anchors": anchors(fields, cases[case_id]["text"])})

    fixed = [row["id"] for row in rows if row["label_outcome"] == "fixed"]
    regressed = [row["id"] for row in rows if row["label_outcome"] == "regressed"]
    target_fixed = [case["id"] for case in cohort if case["id"] in fixed and case["stratum"] == "target"]
    return {"scope": reference["scope"], "independent_policy_holdout": reference["available_independent_policy_holdout"],
            "verified_request_counts": {"old": len(verified), "scope": len(verified_scope)},
            "route_counts": dict(Counter(row["route"] for row in rows)),
            "changed_ids": [row["id"] for row in rows if row["changed"]],
            "target_fixed": target_fixed, "fixed_ids": fixed, "regressed_ids": regressed,
            "blocked_with_scope_review_conflict": blocked_with_conflict,
            "decision": "no_target_fix" if not target_fixed else "review_development_result",
            "score_by_stratum": score(cohort, before, after, valid_label=lambda value: value in names),
            "input_sha256": hashes, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    report = audit(args.directory)
    result = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode()
    path = args.directory / "scope-pair-audit.json"
    if path.exists():
        if path.read_bytes() != result:
            raise ValueError("Existing scope audit differs from replay")
    else:
        with path.open("xb") as output:
            output.write(result)
    print(json.dumps({key: report[key] for key in (
        "verified_request_counts", "route_counts", "changed_ids", "target_fixed",
        "regressed_ids", "blocked_with_scope_review_conflict", "decision",
    )}, ensure_ascii=False))


if __name__ == "__main__":
    main()
