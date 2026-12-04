"""Report paired binary performance, regression opportunity, and missing-output bounds."""

import argparse
from collections import Counter
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from score_attribution_pairs import STRATA, score


def ratio(numerator, denominator):
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def prediction(record):
    if record is None:
        return None, "not_returned"
    status, label = record["status"], record.get("label")
    if status == "valid" and type(label) is int and label in (0, 1):
        return label, status
    if status in ("invalid", "missing") and label is None:
        return None, status
    raise ValueError(f"Inconsistent saved response: {status}, {label}")


def summarize(cases, unresolved, old_records, new_records):
    ids = [row["id"] for row in cases] + unresolved
    if len(set(ids)) != len(ids):
        raise ValueError("Resolved and unresolved case IDs must form separate sets")
    snapshots = [
        {case: prediction(records.get(case)) for case in ids}
        for records in (old_records, new_records)
    ]
    expected = {row["id"]: row["expected"] for row in cases}
    old, new = [{i: staged[i][0] for i in expected} for staged in snapshots]
    counts = score(cases, old, new)
    report = {}
    for stratum in STRATA:
        selected = [row["id"] for row in cases if row["stratum"] == stratum]
        n = len(selected)
        c = counts[stratum]
        fixed, regressed = [], []
        lower, upper = 0, 0
        for i in selected:
            a, b = old[i], new[i]
            a_correct = int(a == expected[i])
            b_correct = int(b == expected[i])
            lower += b_correct - (1 if a is None else a_correct)
            upper += (1 if b is None else b_correct) - a_correct
            if a is not None and b is not None:
                if b_correct > a_correct:
                    fixed.append(i)
                elif a_correct > b_correct:
                    regressed.append(i)
        quality = {
            name: dict(Counter(snapshot[i][1] for i in selected))
            for name, snapshot in zip(("old", "new"), snapshots)
        }
        report[stratum] = {
            "counts": c,
            "complete_pair_coverage": ratio(c["paired"], n),
            "complete_pair_net_change": ratio(len(fixed) - len(regressed), c["paired"]),
            "regression_among_old_correct_comparable": ratio(len(regressed), c["old_correct"]),
            "all_decidable_net_change_bounds": {"lower": ratio(lower, n), "upper": ratio(upper, n)},
            "fixed_ids": fixed, "regressed_ids": regressed, "status_counts": quality,
        }
    unresolved_status = {
        name: dict(Counter(snapshot[i][1] for i in unresolved))
        for name, snapshot in zip(("old", "new"), snapshots)
    }
    return {"planned_decidable": len(expected), "unresolved_case_ids": unresolved,
            "unresolved_status_counts": unresolved_status, "strata": report}


def report_pair(trial):
    freeze_path = trial / "freeze.json"
    old_path, new_path = (trial / name for name in ("old.json", "new.json"))
    freeze, old, new = map(read, (freeze_path, old_path, new_path))
    if (old["stage"] != "old" or new["stage"] != "new"
            or not old["manifest"] == new["manifest"] == freeze["manifest"]
            or digest(old_path.read_bytes()) != freeze["old_sha256"]):
        raise ValueError("Outputs do not match the frozen comparison")
    ids = freeze["run_new"]
    cases, unresolved = freeze["score_cases"], freeze["uncertain"]
    if len(ids) != len(set(ids)) or set(ids) != ({row["id"] for row in cases} | set(unresolved)):
        raise ValueError("Reference and unresolved cases do not cover the frozen comparison")
    if not new["records"].keys() <= set(ids):
        raise ValueError("Revised answers contain cases that are outside the freeze")
    if (trial / "paired.json").is_file():
        paired = read(trial / "paired.json")
        if (paired["freeze_sha256"] != digest(freeze_path.read_bytes())
                or paired["new_sha256"] != digest(new_path.read_bytes())):
            raise ValueError("Inputs differ from archived paired scoring")
    result = summarize(cases, unresolved, old["records"], new["records"])
    result.update({
        "status": "source_labeled_paired_metrics",
        "expected_author": freeze["expected_author"],
        "bounds_interpretation": "All missing labels allowed to be correct or incorrect; sensitivity bounds, not confidence intervals.",
        "input_sha256": {"freeze": digest(freeze_path.read_bytes()), "old": digest(old_path.read_bytes()),
                         "new": digest(new_path.read_bytes()), "tool": digest(Path(__file__).read_bytes())},
    })
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        result = report_pair(args.trial)
        with args.output.open("xb") as output:
            output.write(encode(result))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
