"""Use a saved label to narrow rule candidates only when its premises are supported."""

import argparse
from collections import Counter
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read


def unmet_premises(required, facts):
    return sorted(key for key, value in required.items()
                  if key not in facts or type(facts[key]) is not type(value) or facts[key] != value)


def replay(hypotheses, cases, lookup, *, budget, verified_facts=None):
    """With preverified facts, only reveal labels on cases whose premises already hold."""
    remaining = list(hypotheses)
    pool = {row["id"]: row for row in cases}
    if (len(pool) != len(cases) or not remaining or len(set(remaining)) != len(remaining)
            or type(budget) is not int or budget < 0):
        raise ValueError("Invalid candidates, cases, or question budget")
    trace = []
    applied = 0
    while len(remaining) > 1 and len(trace) < budget:
        eligible = []
        for i, row in pool.items():
            required = row["required"]
            predictions = {name: row["predictions"].get(name) for name in remaining}
            if not required or None in predictions.values() or len(set(predictions.values())) < 2:
                continue
            if verified_facts is not None and unmet_premises(required, verified_facts.get(i, {})):
                continue
            values = Counter(predictions.values())
            eligible.append((max(values.values()), i, predictions))
        if not eligible:
            break
        _, case_id, predictions = min(eligible)
        required = pool.pop(case_id)["required"]
        answer = lookup(case_id)
        before = remaining
        label = answer and answer.get("label")
        saved_facts = answer.get("facts", {}) if answer else {}
        prior_facts = verified_facts.get(case_id, {}) if verified_facts is not None else {}
        # Retain any contradiction in the trace and reject that feedback.
        facts = {**prior_facts, **saved_facts}
        differences = unmet_premises(required, facts)
        if answer is None or label is None:
            outcome = "label_unavailable"
        elif differences:
            outcome = "premise_unconfirmed_or_conflicting"
        else:
            remaining = [name for name in remaining if predictions[name] == label]
            applied += 1
            outcome = "applied" if remaining else "answer_conflicts_with_all_candidates"
        trace.append({"id": case_id, "candidates_before": before, "predictions": predictions,
                      "label": label, "required": required, "facts": facts, "unmet": differences,
                      "outcome": outcome, "candidates_after": remaining})
    stop = ("conflicting_feedback" if not remaining else "one_candidate_left" if len(remaining) == 1
            else "budget_exhausted" if len(trace) == budget else "no_answerable_distinction")
    return {"asked": len(trace), "applied": applied, "trace": trace, "remaining": remaining, "stop": stop}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "answers", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    protocol, answers = read(args.protocol), read(args.answers)
    result = replay(protocol["hypotheses"], protocol["cases"], answers.get, budget=args.budget,
                    verified_facts=protocol.get("verified_facts"))
    result["input_sha256"] = {path.name: digest(path.read_bytes()) for path in (args.protocol, args.answers)}
    payload = encode(result)
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Saved report differs from replay")
    else:
        with args.output.open("xb") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
