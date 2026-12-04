"""Score a frozen old/new retest against separately supplied reference labels."""

import argparse
import json
from pathlib import Path

from compile_guide_revision import workspace_path
from replay_diagnostic_selection import digest, encode
from score_attribution_pairs import STRATA, TRANSITIONS, score


def read_with_hash(path):
    raw = path.read_bytes()
    return json.loads(raw), digest(raw)


def unique_names(values):
    return (isinstance(values, list) and bool(values)
            and all(isinstance(value, str) and value.strip() for value in values)
            and len(set(values)) == len(values))


def verify_pair(frozen_directory, run_directory):
    frozen, frozen_hash = read_with_hash(frozen_directory / "manifest.json")
    run, run_hash = read_with_hash(run_directory / "manifest.json")
    pairs, pairs_hash = read_with_hash(run_directory / "pairs.json")
    if (run["frozen_manifest_sha256"] != frozen_hash or run["pairs_sha256"] != pairs_hash
            or any(run[key] != frozen[key] for key in ("case_ids", "agents", "method", "input_sha256"))):
        raise ValueError("The pair archive does not match the frozen retest")
    for root, manifest in ((frozen_directory, frozen), (run_directory, run)):
        for name, expected in manifest.get("artifacts", {}).items():
            if digest(workspace_path(root, name).read_bytes()) != expected:
                raise ValueError(f"The paired retest artifact changed: {name}")
    cases, agents = frozen["case_ids"], frozen["agents"]
    if not unique_names(cases) or not unique_names(agents):
        raise ValueError("The frozen pair must identify distinct agents and cases")
    if not isinstance(pairs, list) or [(row["id"], row["agent"]) for row in pairs] != [
            (case, agent) for case in cases for agent in agents]:
        raise ValueError("Paired records must cover each frozen case and Agent once, in order")
    bound_ref_hash = run.get("references_sha256")
    if bound_ref_hash is not None and run.get("artifacts", {}).get("references.json") != bound_ref_hash:
        raise ValueError("The frozen references receipt does not match the paired run")
    return frozen, frozen_hash, run_hash, pairs, pairs_hash, bound_ref_hash


def references(reference_path, frozen_hash, case_ids):
    document, ref_hash = read_with_hash(reference_path)
    source, labels, rows = (document[key] for key in ("reference_source", "labels", "cases"))
    if document["frozen_manifest_sha256"] != frozen_hash or not isinstance(source, str) or not source.strip():
        raise ValueError("Reference judgments must identify the frozen retest and their source")
    if (not isinstance(labels, list) or len(labels) < 2
            or any(type(label) not in (str, int) or label == "" for label in labels) or len(labels) != len(set(labels))):
        raise ValueError("Declare at least two distinct integer or text labels")

    def valid_label(value):
        return any(type(value) is type(label) and value == label for label in labels)

    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(by_id) or by_id.keys() != set(case_ids):
        raise ValueError("Each frozen case must have one reference row, including unresolved cases")
    if any(row["stratum"] not in STRATA or (row["expected"] is not None and not valid_label(row["expected"]))
           for row in rows):
        raise ValueError("A reference label or stratum is outside the declared domain")
    return source, ref_hash, by_id, valid_label


def score_agent(pairs, reference, valid_label):
    groups = {name: {key: [] for key in ("repair_opportunity_ids", "preserve_opportunity_ids",
              "repaired_ids", "regressed_ids", "baseline_unavailable_ids", "repair_unavailable_ids",
              "preserve_unavailable_ids", "unresolved_reference_ids")} for name in STRATA}
    details, old, new = {}, {}, {}
    for row in pairs:
        case_id = row["id"]
        before, after = row["old"], row["new"]
        for response in (before, after):
            label, status = response["label"], response["status"]
            if (status not in ("ok", "invalid", "missing") or (status == "missing" and label is not None)
                    or (label is not None and not valid_label(label))):
                raise ValueError(f"{case_id}: inconsistent paired label or status")
        ref = reference[case_id]
        expected, group = ref["expected"], groups[ref["stratum"]]
        a, b = before["label"], after["label"]
        if expected is None:
            group["unresolved_reference_ids"].append(case_id)
            transition = "unresolved_reference"
        else:
            old[case_id], new[case_id] = a, b
            if a is None:
                group["baseline_unavailable_ids"].append(case_id)
                transition = "baseline_unavailable"
            else:
                opportunity = "preserve" if a == expected else "repair"
                group[f"{opportunity}_opportunity_ids"].append(case_id)
                if b is None:
                    transition = f"{opportunity}_unavailable"
                    group[f"{transition}_ids"].append(case_id)
                else:
                    transition = TRANSITIONS[a == expected, b == expected]
                    if transition == "fixed":
                        group["repaired_ids"].append(case_id)
                    elif transition == "regressed":
                        group["regressed_ids"].append(case_id)
        details[case_id] = {"old_label": a, "new_label": b, "transition": transition,
                            "old_status": before["status"], "new_status": after["status"],
                            "new_reason_present": bool(after["reason"])}
        for version, response in (("old", before), ("new", after)):
            for field in ("issues", "guide_evidence_issues"):
                issues = response.get(field, [])
                if not isinstance(issues, list) or any(not isinstance(issue, str) or not issue.strip() for issue in issues):
                    raise ValueError(f"{case_id}: invalid {version} response issue list")
                if issues:
                    details[case_id][f"{version}_{field}"] = issues
    counts = score([reference[i] for i in old], old, new, valid_label=valid_label)
    return {"by_stratum": groups, "complete_pair_counts": counts, "cases": details}


def score_reason_review(path, pairs, pairs_hash, reference):
    document, review_hash = read_with_hash(path)
    reviewer, source = document["reviewer_id"], document["source"]
    if document["pairs_sha256"] != pairs_hash or not all(
            isinstance(value, str) and value.strip() for value in (reviewer, source)):
        raise ValueError("Reason review must identify the paired outputs, reviewer and source")
    judgments = document["judgments"]
    if not isinstance(judgments, list) or not judgments:
        raise ValueError("Reason review must contain at least one judgment")
    by_pair = {(row["id"], row["agent"]): row for row in judgments}
    pair_ids = {(row["id"], row["agent"]) for row in pairs}
    if len(by_pair) != len(judgments) or not by_pair.keys() <= pair_ids:
        raise ValueError("Reason judgments must identify distinct pairs in the retest")

    agents = {}
    for row in pairs:
        case_id, agent = row["id"], row["agent"]
        if agent not in agents:
            agents[agent] = {name: {f"{status}_ids": [] for status in (
                "repaired", "regressed", "same_label_regressed", "supported", "unsupported",
                "unavailable", "unresolved", "unreviewed")} for name in STRATA}
        group = agents[agent][reference[case_id]["stratum"]]
        judgment = by_pair.get((case_id, agent))
        ratings = []
        for version in ("old", "new"):
            reason = row[version]["reason"]
            present = isinstance(reason, str) and bool(reason.strip())
            rating = judgment[version] if judgment is not None else None
            if rating not in (None, "supported", "unsupported") or (not present and rating is not None):
                raise ValueError(f"{case_id}/{agent}: invalid reason rating for {version}")
            ratings.append(rating if present else "unavailable")
        if "unavailable" in ratings:
            status = "unavailable"
        elif judgment is None:
            status = "unreviewed"
        elif None in ratings:
            status = "unresolved"
        else:
            status = {("unsupported", "supported"): "repaired", ("supported", "unsupported"): "regressed",
                      ("supported", "supported"): "supported", ("unsupported", "unsupported"): "unsupported"}[
                          tuple(ratings)]
        group[f"{status}_ids"].append(case_id)
        if status == "regressed" and row["old"]["label"] is not None and row["old"]["label"] == row["new"]["label"]:
            group["same_label_regressed_ids"].append(case_id)
    return {"reviewer_id": reviewer, "source": source, "agents": agents}, review_hash


def evaluate(frozen_directory, run_directory, reference_path, *, reason_review=None):
    frozen, frozen_hash, run_hash, pairs, pairs_hash, bound_ref_hash = verify_pair(
        frozen_directory.resolve(), run_directory.resolve())
    source, ref_hash, reference, valid_label = references(reference_path, frozen_hash, frozen["case_ids"])
    if bound_ref_hash is not None and bound_ref_hash != ref_hash:
        raise ValueError("Reference judgments differ from the references bound before inference")
    agents = {name: [] for name in frozen["agents"]}
    for row in pairs:
        agents[row["agent"]].append(row)
    reports = {name: score_agent(rows, reference, valid_label) for name, rows in agents.items()}
    cross_agent = {"unanimously_repaired_ids": [], "any_regression_ids": []}
    alignment = {name: {key: [] for key in ("old_all_match_ids", "new_all_match_ids", "new_agreed_wrong_ids",
                 "new_unavailable_ids", "unresolved_reference_ids", "fixed_to_all_match_ids")}
                 for name in STRATA}
    for condition in ("old", "new"):
        for metric in ("all_labels_available", "complete_agreement", "label_disagreement"):
            cross_agent[f"{condition}_{metric}_ids"] = []
    for case_id in frozen["case_ids"]:
        rows = [agent["cases"][case_id] for agent in reports.values()]
        transitions = {row["transition"] for row in rows}
        label_sets = {side: {row[f"{side}_label"] for row in rows} for side in ("old", "new")}
        if transitions == {"fixed"}:
            cross_agent["unanimously_repaired_ids"].append(case_id)
        if "regressed" in transitions:
            cross_agent["any_regression_ids"].append(case_id)
        for condition, labels in label_sets.items():
            if None not in labels:
                cross_agent[f"{condition}_all_labels_available_ids"].append(case_id)
                if len(labels) == 1:
                    cross_agent[f"{condition}_complete_agreement_ids"].append(case_id)
            if len(labels.difference({None})) > 1:
                cross_agent[f"{condition}_label_disagreement_ids"].append(case_id)
        ref = reference[case_id]
        expected = ref["expected"]
        group = alignment[ref["stratum"]]
        if expected is None:
            group["unresolved_reference_ids"].append(case_id)
            continue
        before, after = label_sets["old"], label_sets["new"]
        if before == {expected}:
            group["old_all_match_ids"].append(case_id)
        if after == {expected}:
            group["new_all_match_ids"].append(case_id)
            if "fixed" in transitions and None not in before:
                group["fixed_to_all_match_ids"].append(case_id)
        elif None in after:
            group["new_unavailable_ids"].append(case_id)
        elif len(after) == 1:
            group["new_agreed_wrong_ids"].append(case_id)
    cross_agent["reference_alignment_by_stratum"] = alignment
    report = {"status": "paired_label_report", "reference_source": source, "requires_independent_reason_review": True,
            "selection_method": frozen["method"], "reference_by_case": reference,
            "agents": reports, "cross_agent": cross_agent,
            "input_sha256": {"frozen_manifest": frozen_hash, "run_manifest": run_hash,
                             "pairs": pairs_hash, "references": ref_hash}}
    if bound_ref_hash is not None:
        report["reference_bound_before_requests"] = True
    if reason_review is not None:
        report["reason_review"], report["input_sha256"]["reason_review"] = score_reason_review(
            reason_review, pairs, pairs_hash, reference)
        report["requires_independent_reason_review"] = any(
            group["unreviewed_ids"] or group["unresolved_ids"]
            for strata in report["reason_review"]["agents"].values() for group in strata.values())
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frozen", "run", "references", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        payload = encode(evaluate(args.frozen, args.run, args.references))
        with args.output.open("xb") as stream:
            stream.write(payload)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
