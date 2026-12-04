"""Compare archived A/B/C labels on the same cases and repeat slots for each agent."""

import argparse
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from score_attribution_pairs import STRATA, score


CONDITIONS = ("A", "B", "C")
COMPARISONS = (("A", "B"), ("A", "C"), ("B", "C"))


def baseline_outcomes(resolved, predictions):
    baseline = predictions["A"]
    outcomes = {}
    for stratum in STRATA:
        expected = {row["id"]: row["expected"] for row in resolved if row["stratum"] == stratum}
        unavailable = sorted(case_id for case_id in expected if baseline.get(case_id) is None)
        repair = sorted(case_id for case_id, label in expected.items()
                        if baseline.get(case_id) is not None and baseline[case_id] != label)
        preserve = sorted(case_id for case_id, label in expected.items() if baseline.get(case_id) == label)
        conditions = {}
        for condition in ("B", "C"):
            revised = predictions[condition]
            conditions[condition] = {
                "repaired_ids": [case_id for case_id in repair if revised.get(case_id) == expected[case_id]],
                "repair_unavailable_ids": [case_id for case_id in repair if revised.get(case_id) is None],
                "regressed_ids": [case_id for case_id in preserve
                                  if revised.get(case_id) is not None and revised[case_id] != expected[case_id]],
                "preserve_unavailable_ids": [case_id for case_id in preserve if revised.get(case_id) is None],
            }
        outcomes[stratum] = {
            "repair_opportunity_ids": repair,
            "preserve_opportunity_ids": preserve,
            "baseline_unavailable_ids": unavailable,
            "conditions": conditions,
        }
    return outcomes


def evaluate(compiled, cohort, runs, cohort_sha256):
    labels = cohort["labels"]
    if (not isinstance(labels, list) or len(labels) < 2
            or any(type(label) not in (int, str) or label == "" for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError("Declare at least two distinct integer or text labels")

    def valid_label(value):
        return any(type(value) is type(label) and value == label for label in labels)

    cases = cohort["cases"]
    if not isinstance(cases, list) or not cases:
        raise ValueError("The evaluation cohort must contain a nonempty case list")
    by_id = {row["id"]: row for row in cases}
    if len(by_id) != len(cases):
        raise ValueError("The evaluation cohort must contain unique cases")
    if set(by_id) & set(compiled["development_case_ids"]):
        raise ValueError("Feedback exercise cases cannot be used for evaluation")
    for case_id, row in by_id.items():
        if (not isinstance(case_id, str) or not case_id.strip() or row["stratum"] not in STRATA
                or (row["expected"] is not None and not valid_label(row["expected"]))):
            raise ValueError(f"Invalid evaluation case: {case_id}")
    resolved = [row for row in cases if row["expected"] is not None]
    unresolved = {s: sum(row["stratum"] == s and row["expected"] is None for row in cases) for s in STRATA}
    if not isinstance(runs, list) or not runs:
        raise ValueError("At least one agent and repeat slot are required")

    agents = {}
    for run in runs:
        agent, slot, outputs = run["agent"], run["slot"], run["conditions"]
        if not isinstance(agent, str) or not agent.strip() or type(slot) is not int or slot < 1:
            raise ValueError("Each run must identify an agent and a positive repeat slot")
        slots = agents.setdefault(agent, {})
        if slot in slots or set(outputs) != set(CONDITIONS) or run["cohort_sha256"] != cohort_sha256:
            raise ValueError(f"{agent}/{slot}: duplicate slot, incomplete conditions, or different cohort")
        predictions = {}
        for condition in CONDITIONS:
            output = outputs[condition]
            if output["prompt_sha256"] != compiled["prompt_sha256"][condition]:
                raise ValueError(f"{agent}/{slot}/{condition}: prompt differs from the compiled version")
            predictions[condition] = output["labels"]
            for case_id, value in output["labels"].items():
                if case_id not in by_id or (value is not None and not valid_label(value)):
                    raise ValueError(f"{agent}/{slot}/{condition}: invalid prediction for {case_id}")
        slots[slot] = predictions

    results = {}
    for agent, slots in sorted(agents.items()):
        stability = {s: {"cases_with_two_or_more_common_slots": 0,
                         "label_changed": dict.fromkeys(CONDITIONS, 0)} for s in STRATA}
        complete_by_slot = {
            slot: {i for i in by_id if all(predictions[c].get(i) is not None for c in CONDITIONS)}
            for slot, predictions in slots.items()
        }
        for case_id, row in by_id.items():
            common_slots = [slot for slot in slots if case_id in complete_by_slot[slot]]
            if len(common_slots) < 2:
                continue
            counts = stability[row["stratum"]]
            counts["cases_with_two_or_more_common_slots"] += 1
            for condition in CONDITIONS:
                distinct = {slots[slot][condition][case_id] for slot in common_slots}
                counts["label_changed"][condition] += len(distinct) > 1
        slot_reports = []
        for slot, predictions in sorted(slots.items()):
            complete = complete_by_slot[slot]
            comparable = {c: {row["id"]: predictions[c][row["id"]] for row in resolved if row["id"] in complete}
                          for c in CONDITIONS}
            changes = {}
            for old, new in COMPARISONS:
                fixed, regressed = [], []
                for row in resolved:
                    case_id, expected = row["id"], row["expected"]
                    if case_id not in complete or comparable[old][case_id] == comparable[new][case_id]:
                        continue
                    if comparable[new][case_id] == expected:
                        fixed.append(case_id)
                    elif comparable[old][case_id] == expected:
                        regressed.append(case_id)
                changes[f"{new}_vs_{old}"] = {
                    "by_stratum": score(resolved, comparable[old], comparable[new], valid_label=valid_label),
                    "fixed_ids": sorted(fixed), "regressed_ids": sorted(regressed),
                }
            slot_reports.append({
                "slot": slot,
                "missing_ids_by_condition": {c: sorted(i for i in by_id if predictions[c].get(i) is None)
                                             for c in CONDITIONS},
                "baseline_outcomes_by_stratum": baseline_outcomes(resolved, predictions),
                "comparisons": changes,
            })
        results[agent] = {"slots": slot_reports, "within_agent_label_stability": stability}

    return {"status": compiled["status"], "cohort_sha256": cohort_sha256,
            "unresolved_expectations_by_stratum": unresolved, "agents": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("compiled_directory", "cohort", "runs", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        compiled = read(args.compiled_directory / "report.json")
        for condition in CONDITIONS:
            prompt = (args.compiled_directory / f"{condition}.md").read_bytes()
            if digest(prompt) != compiled["prompt_sha256"][condition]:
                raise ValueError(f"{condition}: archived prompt differs from the compilation report")
        report = evaluate(compiled, read(args.cohort), read(args.runs), digest(args.cohort.read_bytes()))
        report["compiled_report_sha256"] = digest((args.compiled_directory / "report.json").read_bytes())
        report["runs_sha256"] = digest(args.runs.read_bytes())
        with args.output.open("xb") as output:
            output.write(encode(report))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
