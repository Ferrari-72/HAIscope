"""Reveal saved review judgments in frozen queue order until a regression is found."""

import argparse
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import valid_labels
from replay_revision_workflow import decide
from report_prospective_impact import evaluate


def review_prefix(order, lookup, old, new, *, domain=(0, 1)):
    if (not order or len(order) != len(set(order))
            or not set(order) <= old.keys() & new.keys()):
        raise ValueError("The review queue must contain distinct IDs from the paired pool")
    accepted = {(type(label), label) for label in domain}
    if not accepted or any(kind not in (int, str) for kind, _ in accepted):
        raise ValueError("The label domain must contain integer or string labels")

    def valid(label):
        return label is None or (type(label) in (int, str) and (type(label), label) in accepted)

    if any(not valid(labels[i]) for labels in (old, new) for i in order):
        raise ValueError("A model label does not belong to the declared domain")
    trace, regressions = [], []
    for case_id in order:
        reference = lookup(case_id)
        before, after = old[case_id], new[case_id]
        if not valid(reference):
            raise ValueError(f"{case_id}: invalid reference label")
        if before is None or after is None:
            outcome = "missing_pair"
        elif reference is None:
            outcome = "unresolved"
        elif before == reference and after != reference:
            outcome = "regressed"
            regressions.append(case_id)
        elif before != reference and after == reference:
            outcome = "fixed"
        else:
            outcome = "stayed_correct" if after == reference else "stayed_wrong"
        trace.append({"id": case_id, "reference": reference, "old": before, "new": after, "outcome": outcome})
        if regressions:
            break
    return {"decision": decide(remaining=None, regressions=regressions),
            "revealed_count": len(trace), "trace": trace}


def replay(workspace, directory):
    files = {name: directory / name for name in (
        "ranking.json", "freeze.json", "old.json", "new.json", "blind-review-packet-v1.json",
        "blind-review-key-v1.json", "blind-agent-review-report-v1.json", "published-impact-report.json",
    )}
    ranking, freeze, old, new, packet, key, review, _ = (read(path) for path in files.values())
    hashes = {name: digest(path.read_bytes()) for name, path in files.items()}
    if (encode(evaluate(workspace, directory)) != files["published-impact-report.json"].read_bytes()
            or hashes["published-impact-report.json"] != review["published_report_sha256"]
            or hashes["blind-review-packet-v1.json"] != key["packet_sha256"]
            or key["packet_sha256"] != review["packet_sha256"]):
        raise ValueError("The saved rankings, model pair or masked review differ from their audit")

    ids = freeze["run_new"]
    before, after = (valid_labels(run["records"], ids) for run in (old, new))
    texts = {case["id"]: case["text"] for case in packet["cases"]}
    if set(texts) != key["to_corpus"].keys() or set(key["to_corpus"].values()) != set(ids):
        raise ValueError("Masked review does not match the frozen pool")
    # Index saved answers without revealing them to the queue replay.
    bank = {row["case_id"]: row for row in review["items"]}
    if len(bank) != len(review["items"]) or bank.keys() != set(ids):
        raise ValueError("Review must contain one entry per frozen case")

    def lookup(case_id):
        row = bank[case_id]
        masked = row["review_id"]
        votes, quotes = row["labels"], row["quotes"]
        if (key["to_corpus"].get(masked) != case_id or len(votes) != 2 or len(quotes) != 2
                or any(v is not None and (type(v) is not int or v not in (0, 1)) for v in votes)
                or any(not isinstance(q, str) or not q.strip() or q not in texts[masked] for q in quotes)):
            raise ValueError(f"{case_id}: review votes or source quotes differ")
        return votes[0] if votes[0] == votes[1] else None

    queues = {}
    for method, order in ranking["orders"].items():
        result = review_prefix(order, lookup, before, after)
        final = review["curves"][method][result["revealed_count"] - 1]
        if ([row["id"] for row in result["trace"] if row["outcome"] == "regressed"] != final["regressed"]
                or [row["id"] for row in result["trace"] if row["outcome"] == "fixed"] != final["fixed"]):
            raise ValueError(f"{method}: prefix result differs from the full-pool review")
        queues[method] = result
    return {"scope": "development_replay_with_masked_agent_judgments",
            "source_limit": "Two model reviewers. Human adjudication is pending.",
            "max_queue_budget": ranking["budget"], "queues": queues, "input_sha256": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    report = replay(args.workspace.resolve(), args.directory.resolve())
    payload = encode(report)
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("The saved report differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(payload)
    for method, row in report["queues"].items():
        print(method, row["revealed_count"], row["decision"])


if __name__ == "__main__":
    main()
