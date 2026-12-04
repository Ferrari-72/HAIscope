"""Replay equal-count ToxiCN queues against published labels on their frozen union."""

import argparse
from math import comb
from pathlib import Path

from local_trial_request_log import verify_pair
from prepare_impact_development import REVISION, TRAIN
from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import curve
from score_impact_development import load_cohort, paired_runs


def evaluate(workspace, trial, run_dir):
    ranking, cases, prompts, hashes = load_cohort(workspace, trial)
    corpus = workspace / TRAIN
    guide = workspace / read(workspace / REVISION)["guide"]
    pair = verify_pair(run_dir, guide, corpus)
    prediction_path = run_dir / "paired-predictions.json"
    predictions = read(prediction_path)
    if predictions["audit"] != pair:
        raise ValueError("Exported audit differs from the saved requests")
    ids = {case_id for case_id, _ in cases.values()}
    source = read(corpus)
    expected = {i: source[int(i)]["toxic"] for i in ids}
    if any(type(label) is not int or label not in (0, 1) for label in expected.values()):
        raise ValueError("Published reference contains an invalid binary label")
    budget = ranking["budget"]
    orders = ranking["orders"]
    if not orders or not 1 <= budget <= len(ids) or any(
        len(order) != budget or len(set(order)) != budget or not set(order) <= ids
        for order in orders.values()
    ):
        raise ValueError("Invalid matched-budget queues")
    raw = {stage: read(run_dir / f"{stage}.json")["records"] for stage in ("old", "new")}
    if len(predictions["runs"]) != 1:
        raise ValueError("A saved local trial must contain exactly one model pair")

    agent, slot, _, labels = next(paired_runs(predictions, hashes["preset"], prompts, ids))
    for stage, values in labels.items():
        if raw[stage].keys() != ids or values != {
            i: raw[stage][i]["label"] if raw[stage][i]["status"] == "valid" else None for i in ids
        }:
            raise ValueError(f"{stage}: exported labels differ from saved outputs")
    old, new = labels["old"], labels["new"]
    complete = curve(sorted(ids), expected, old, new, len(ids))[-1]
    eligible = len(ids) - len(complete["missing_pair"])
    total = len(complete["regressed"])
    return {
        "scope": "frozen_union_of_top_k_queues",
        "reference": "published_binary_labels; no new adjudication",
        "agent": agent, "slot": slot, "pool_size": len(ids), "valid_pairs": eligible,
        "observed_label_changes": sorted(i for i in ids if None not in (old[i], new[i]) and old[i] != new[i]),
        "full_pool_observed": complete,
        "decision": "detection_comparison_available" if total else "no_regression_event_observed",
        "curves": {method: curve(order, expected, old, new, budget) for method, order in orders.items()},
        "uniform_random_conditional_on_this_union": [
            {"budget": k, "mean_observed_regressions": k * total / len(ids),
             "probability_of_at_least_one_observed_regression": 1 - comb(len(ids) - total, k) / comb(len(ids), k)}
            for k in range(1, budget + 1)
        ],
        "input_sha256": {**hashes, **{name: digest((run_dir / name).read_bytes())
                                    for name in ("freeze.json", "old.json", "new.json", prediction_path.name)}},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "run_dir", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    result = evaluate(args.workspace.resolve(), args.trial.resolve(), args.run_dir.resolve())
    data = encode(result)
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("The saved report differs from replay")
    else:
        with args.output.open("xb") as report:
            report.write(data)
    print(result["decision"], result["pool_size"], result["valid_pairs"], result["observed_label_changes"])


if __name__ == "__main__":
    main()
