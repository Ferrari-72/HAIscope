"""Replay frozen diagnostic queues under equal human time budgets."""

import argparse
from collections import Counter
from pathlib import Path

from replay_diagnostic_selection import digest, encode, measure, read


def prefix_at_budget(order, reviews, seconds, preparation_seconds):
    """Charge preparation once and count only completed, in-order reviews."""
    if preparation_seconds is None:
        return {"status": "preparation_time_unknown", "completed": None, "actionable": None}
    if preparation_seconds > seconds:
        return {"status": "preparation_exceeds_budget", "completed": 0, "actionable": 0}

    elapsed = preparation_seconds
    completed = []
    states = Counter()
    exposure = Counter()
    actionable = []
    unknown_actionability = []
    status = "queue_exhausted"
    next_case = None
    for case_id in order:
        if elapsed == seconds:
            status = "budget_exhausted"
            break
        review = reviews.get(case_id)
        if review is None or review.get("seconds") is None:
            status = "blocked_by_missing_review" if review is None else "blocked_by_missing_time"
            next_case = case_id
            break
        if elapsed + review["seconds"] > seconds:
            status = "next_review_exceeds_budget"
            next_case = case_id
            break
        elapsed += review["seconds"]
        completed.append(case_id)
        states[review["state"]] += 1
        exposure[review.get("prior_exposure") or "unknown"] += 1
        if review["state"] == "confirmed":
            if review.get("actionable") is True:
                actionable.append(case_id)
            elif review.get("actionable") is None:
                unknown_actionability.append(case_id)
    partial = status in {"blocked_by_missing_review", "blocked_by_missing_time"}
    return {
        "status": status,
        "completed": len(completed) if not partial else None,
        "actionable": len(actionable) if not partial else None,
        "completed_prefix_case_ids": completed,
        "known_actionable_case_ids": actionable,
        "unknown_actionability_case_ids": unknown_actionability,
        "completed_prefix_states": {s: states[s] for s in ("confirmed", "cleared", "unresolved")},
        "completed_prefix_exposure": {s: exposure[s] for s in ("seen", "unseen", "unknown")},
        "next_case": next_case,
        "observed_prefix_review_seconds": elapsed - preparation_seconds,
    }


def replay(manifest, rows, budgets, preparation):
    # Validate classifications, case IDs, answer positions, and timing using the same rules as the count replay.
    measure(manifest, rows)
    if not budgets or any(type(t) is not int or t <= 0 for t in budgets):
        raise ValueError("Time budgets must be positive seconds")
    arms = manifest["arm_order"]
    if set(preparation) != set(arms) or any(
            n is not None and (type(n) is not int or n < 0) for n in preparation.values()):
        raise ValueError("Preparation must specify nonnegative human seconds or null for each arm")
    case_ids = {ref: case for case, ref in manifest["review_ids"].items()}
    reviews = {case_ids[row["review_id"]]: row for row in rows}
    if any(row.get("prior_exposure") not in (None, "seen", "unseen") for row in rows):
        raise ValueError("Prior exposure must be seen, unseen, or null")
    results = []
    for budget in sorted(set(budgets)):
        results.append({
            "budget_seconds": budget,
            "review_time_only": {arm: prefix_at_budget(order, reviews, budget, 0)
                                 for arm, order in arms.items()},
            "including_preparation": {arm: prefix_at_budget(order, reviews, budget, preparation[arm])
                                     for arm, order in arms.items()},
        })
    unique_times = [row["seconds"] for row in rows if row.get("seconds") is not None]
    return {
        "mode": "offline_replay_using_recorded_per_case_review_seconds",
        "queue_status": manifest["status"],
        "preparation_human_seconds_by_arm": preparation,
        "unique_reviews_recorded": len(rows),
        "unique_reviews_timed": len(unique_times),
        "known_unique_review_seconds": sum(unique_times) if unique_times else None,
        "budget_results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "packet", "reviews", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seconds", type=int, nargs="+", required=True)
    parser.add_argument("--preparation", type=Path, help="JSON object mapping each arm to measured human seconds or null")
    args = parser.parse_args()
    try:
        manifest_bytes = args.manifest.read_bytes()
        manifest = read(args.manifest)
        packet_hash = digest(args.packet.read_bytes())
        reviews = read(args.reviews)
        if (packet_hash != manifest["review_packet_sha256"]
                or reviews["manifest_sha256"] != digest(manifest_bytes)):
            raise ValueError("The packet and answers must refer to the same frozen manifest")
        preparation = (read(args.preparation) if args.preparation
                       else dict.fromkeys(manifest["arm_order"]))
        result = replay(manifest, reviews["items"], args.seconds, preparation)
        result["input_sha256"] = {
            "manifest": digest(manifest_bytes), "packet": packet_hash,
            "reviews": digest(args.reviews.read_bytes()),
            "preparation": digest(args.preparation.read_bytes()) if args.preparation else None,
            "tool": digest(Path(__file__).read_bytes()),
        }
        with args.output.open("xb") as output:
            output.write(encode(result))
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
