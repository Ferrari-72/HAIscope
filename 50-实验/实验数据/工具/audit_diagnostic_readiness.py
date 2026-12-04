"""Count documented human diagnoses against the existing trial entry criteria."""

import argparse
from pathlib import Path

from compile_guide_revision import referenced_span
from replay_diagnostic_selection import digest, encode, read


MIN_CASES = 8
MIN_FAMILIES = 2


def audit(scope, records):
    task, behavior = scope["task"], scope["behavior"]
    if not task.strip() or not behavior.strip():
        raise ValueError("A task and one behavior dimension are required")
    counted = {}
    observed = {}
    flags = ("confirmed", "decidable", "actionable", "family_confirmed", "label_confirmed")
    for row in records:
        if row["task"] != task or row["behavior"] != behavior:
            raise ValueError("Every record must use the same task and behavior dimension")
        case = row["id"]
        if not isinstance(case, str) or not case.strip() or case in observed:
            raise ValueError(f"Duplicate or invalid case ID: {case!r}")
        if row["decision"] not in {"observed", "rejected", "unresolved", "pending"}:
            raise ValueError(f"{case}: invalid decision")
        if any(row.get(flag) is not None and type(row[flag]) is not bool for flag in flags):
            raise ValueError(f"{case}: decision flags must be boolean or empty")
        if row.get("confirmed") is True and row["decision"] != "observed":
            raise ValueError(f"{case}: human confirmation requires an observed diagnosis")
        if any(row.get(key) is True for key in ("confirmed", "family_confirmed", "label_confirmed")) and not row.get("source"):
            raise ValueError(f"{case}: human confirmation requires its source")
        if row.get("family_confirmed") is True and (row.get("confirmed") is not True or not row.get("family", "").strip()):
            raise ValueError(f"{case}: a confirmed family requires a confirmed diagnosis and family name")
        observed[case] = row
        if row["decision"] == "observed" and all(row.get(key) is True for key in ("confirmed", "decidable", "actionable")):
            counted[case] = row

    families = sorted({row["family"] for row in counted.values() if row.get("family_confirmed") is True})
    return {
        "task": task, "behavior": behavior,
        "audited_case_ids": list(observed),
        "human_confirmed_diagnosis_ids": [i for i, r in observed.items() if r.get("confirmed") is True],
        "human_confirmed_label_ids": [i for i, r in observed.items() if r.get("label_confirmed") is True],
        "eligible_case_ids": list(counted),
        "eligible_confirmed_families": families,
        "pending_case_ids": [i for i, r in observed.items() if r["decision"] == "pending"],
        "minimum_cases": MIN_CASES, "minimum_families": MIN_FAMILIES,
        "diagnosis_gate_met": len(counted) >= MIN_CASES and len(families) >= MIN_FAMILIES,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "records", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        records = read(args.records)
        report = audit(records, records["cases"])
        report["source_checks"] = {r["id"]: referenced_span(args.workspace.resolve(), r["source"])
                                   for r in records["cases"] if r.get("source")}
        report["records_sha256"] = digest(args.records.read_bytes())
        with args.output.open("xb") as output:
            output.write(encode(report))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
