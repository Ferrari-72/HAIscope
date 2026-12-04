"""Compute exact random hit probabilities and unresolved-label sensitivity."""

import argparse
from itertools import product
from math import comb
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import valid_labels
from score_masked_impact_review import score_labels


def random_hits(pool_size, events, budget):
    if not 0 <= events <= pool_size or not 1 <= budget <= pool_size:
        raise ValueError("Invalid event count or budget")
    return 1 - comb(pool_size - events, budget) / comb(pool_size, budget)


def audit(trial):
    transfer = trial / "transfer-qwen15-v1"
    ranking, review, prior = (read(trial / name) for name in (
        "ranking.json", "blind-agent-review-report-v1.json", "cross-agent-blind-review-v1.json",
    ))
    if (prior["answers_sha256"] != digest((trial / "blind-agent-review-report-v1.json").read_bytes())
            or prior["cross_agent"]["transfer_pair_sha256"]
            != digest((transfer / "verified-pair.json").read_bytes())):
        raise ValueError("Review or transfer audit differs from the archived score")
    ids = read(trial / "freeze.json")["run_new"]
    votes = {row["case_id"]: row["labels"] for row in review["items"]}
    if set(votes) != set(ids) or len(votes) != len(review["items"]):
        raise ValueError("The review does not cover the frozen pool")
    known = {i: pair[0] for i, pair in votes.items() if pair[0] is not None and pair[0] == pair[1]}
    unresolved = sorted(votes.keys() - known.keys())
    result = []
    for directory, archive in ((trial, prior), (transfer, prior["cross_agent"]["transfer"])):
        a, b = (valid_labels(read(directory / f"{stage}.json")["records"], ids) for stage in ("old", "new"))
        scored = score_labels(ids, ranking, known, a, b)
        if any(scored[key] != archive[key] for key in scored):
            raise ValueError("Saved score differs from the reference replay")
        full = scored["full_pool"]
        # Binary labels on an unchanged pair cannot create a fix or a regression.
        # Vary only unresolved cases whose outputs can change those outcomes.
        variable = [i for i in unresolved if None not in (a[i], b[i]) and a[i] != b[i]]
        scenarios = []
        for values in product((0, 1), repeat=len(variable)):
            assignment = dict(zip(variable, values, strict=True))
            sensitivity = score_labels(ids, ranking, {**known, **assignment}, a, b)
            scenarios.append({"assigned_reference": assignment, "full_pool": sensitivity["full_pool"]})
        first_hits = {}
        for method, series in scored["curves"].items():
            first = next((point["budget"] for point in series if point["regressed"]), None)
            first_hits[method] = {"first_hit_at": first, "uniform_probability_by_that_budget":
                                  random_hits(len(ids), len(full["regressed"]), first) if first else None}
        result.append({"model": read(directory / "preset.json")["model"],
                       "fixed_ids": full["fixed"], "regressed_ids": full["regressed"],
                       "methods": first_hits, "changing_unresolved_ids": variable,
                       "reference_sensitivity": scenarios,
                       "uniform_curve": [{"budget": k, "hit_probability": random_hits(len(ids), len(full["regressed"]), k)}
                                         for k in range(1, ranking["budget"] + 1)]})
    return {"scope": "exact_uniform_conditional_on_frozen_18_case_development_pool",
            "reference": "two_blind_agents; disagreements remain unresolved", "pool_size": len(ids),
            "unresolved_ids": unresolved, "agents": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    payload = encode(audit(args.trial))
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Saved audit differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(payload)


if __name__ == "__main__":
    main()
