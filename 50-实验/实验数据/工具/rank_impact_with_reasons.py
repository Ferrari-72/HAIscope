"""Rank an impact queue with a separate lane for old reasoning touched by a revision."""

import argparse
from collections import Counter
from hashlib import sha256
from math import log1p
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import ngrams
from select_impact_candidates import project_revision, rank


def rank_impact(pool, spec, old_reasons, seed, budget):
    result = rank(pool, spec, seed, len(pool))
    case_ids = {row["id"] for row in pool}
    if (not isinstance(old_reasons, dict) or not old_reasons.keys() <= case_ids
            or any(reason is not None and not isinstance(reason, str) for reason in old_reasons.values())):
        raise ValueError("Supply only old reason text or null for IDs in the pool")
    if type(budget) is not int or not 1 <= budget <= len(pool):
        raise ValueError("Budget must be inside the pool")
    scope = project_revision(spec)
    query = set().union(*(ngrams(s) for s in (
        scope["trigger"], scope["behavior"], scope["patch"], scope["preserve"], *scope["clauses"],
    )))
    terms = {i: ngrams(reason) & query for i, reason in old_reasons.items() if reason}
    frequency = Counter(token for matches in terms.values() for token in matches)
    scores = {i: sum(log1p((len(pool) - frequency[t] + 0.5) / (frequency[t] + 0.5))
                     for t in sorted(matches)) for i, matches in terms.items() if matches}
    reason_queue = iter(sorted(scores, key=lambda i: (
        -scores[i], sha256(f"{seed}\n{i}".encode()).hexdigest(), i,
    )))
    text_queue = iter(result["orders"]["automatic_impact"])
    picks = {}
    while len(picks) < budget:
        for lane, queue in (("old_reason", reason_queue), ("text_scope", text_queue)):
            case_id = next((i for i in queue if i not in picks), None)
            if case_id is not None:
                picks[case_id] = lane
            if len(picks) == budget:
                break
    return {
        "budget": budget, "seed": seed, "pool_size": len(pool),
        "orders": {**{name: order[:budget] for name, order in result["orders"].items()},
                   "impact_with_reasons": list(picks)},
        "impact_trace": [
            {"id": i, "lane": lane, "old_reason_overlap_score": round(scores.get(i, 0), 8),
             "matching_terms": sorted(terms.get(i, ()))}
            for i, lane in picks.items()
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("pool", "revision", "old_reasons", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args()
    sources = {name: getattr(args, name) for name in ("pool", "revision", "old_reasons")}
    result = rank_impact(*(read(path) for path in sources.values()), args.seed, args.budget)
    result["input_sha256"] = {name: digest(path.read_bytes()) for name, path in sources.items()}
    with args.output.open("xb") as file:
        file.write(encode(result))


if __name__ == "__main__":
    main()
