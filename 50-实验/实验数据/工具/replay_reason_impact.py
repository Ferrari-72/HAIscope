"""Check whether frozen retest queues expose paired attribution regressions."""

import argparse
from pathlib import Path

from local_trial_request_log import verify_pair
from prepare_impact_development import REVISION, TRAIN, hash_file
from replay_diagnostic_selection import encode, read
from replay_revision_workflow import decide


def reason_outcome(pair):
    if pair is None:
        return "unreviewed"
    old, new = pair
    if old not in ("C", "O", "W", "U") or new not in ("C", "O", "W", "U"):
        raise ValueError("Unknown reason assessment")
    if "U" in pair:
        return "unresolved"
    if old == new == "C":
        return "stayed_correct"
    if old == "C":
        return "regressed"
    if new == "C":
        return "fixed"
    return "still_incorrect"


def replay(workspace, trial):
    packet_path, key_path, report_path = (trial / name for name in (
        "attribution-blind-packet-v1.json", "attribution-blind-key-v1.json", "attribution-blind-reason-report-v1.json",
    ))
    packet, key, review = map(read, (packet_path, key_path, report_path))
    if (hash_file(packet_path) != key["packet_sha256"] or key["packet_sha256"] != review["packet_sha256"]
            or hash_file(key_path) != review["key_sha256"]):
        raise ValueError("The reason review differs from its masked packet")
    corpus_key = read(trial / "blind-review-key-v1.json")["to_corpus"]
    ratings = {(r["review_id"], r["output_id"]): r for r in review["items"]}
    hits = set()
    reports = {}
    revision = read(workspace / REVISION.with_name("attribution.json"))

    for model in ("attribution-qwen35-v1", "attribution-qwen15-v1"):
        directory = trial / model
        if (verify_pair(directory, workspace / revision["guide"], workspace / TRAIN)
                != read(directory / "verified-pair.json")):
            raise ValueError(f"{model}: pair differs from audit")
        old, new = (read(directory / f"{stage}.json")["records"] for stage in ("old", "new"))
        ranking = read(directory / "ranking.json")
        freeze = read(directory / "freeze.json")
        if hash_file(directory / "ranking.json") != freeze["ranking_sha256"] or (
                directory / "ranking.json").stat().st_mtime_ns >= (
                directory / "new.requests.jsonl").stat().st_mtime_ns:
            raise ValueError(f"{model}: ranking differs from pre-run freeze")
        rows = {}
        for case in packet["cases"]:
            masked = case["id"]
            i = corpus_key[masked]
            stages = {}
            for answer in case["reasons"]:
                identity = (masked, answer["id"])
                owner, stage = key["mapping"][masked][answer["id"]]
                if owner != model:
                    continue
                if stage in stages or stage not in ("old", "new"):
                    raise ValueError("Repeated or invalid reason stage")
                run = old if stage == "old" else new
                rating = ratings[identity]
                a, b = rating["votes"]
                if (a not in review["codes"] or b not in review["codes"]
                        or rating["consensus"] != (a if a == b else "U")
                        or answer["reason"] != run[i]["reason"]):
                    raise ValueError("Reason or recorded votes do not match")
                hits.add(identity)
                stages[stage] = rating["consensus"]
            pair = [stages[s] for s in ("old", "new")]
            rows[i] = {"review_id": masked, "codes": pair, "outcome": reason_outcome(pair),
                       "labels": [old[i]["label"], new[i]["label"]]}
        queues = {}
        for name, order in ranking["orders"].items():
            if (len(order) != ranking["budget"] or len(order) != len(set(order))
                    or not set(order) <= old.keys()):
                raise ValueError("Invalid queue")
            trace = [{"id": i, "outcome": rows.get(i, {}).get("outcome", "unreviewed")} for i in order]
            stop = next((n for n, row in enumerate(trace, 1) if row["outcome"] == "regressed"), None)
            prefix = trace[:stop]
            detected = [row["id"] for row in prefix if row["outcome"] == "regressed"]
            queues[name] = {"first_observed_reason_regression_at": stop,
                            "decision": decide(remaining=None, regressions=detected),
                            "evaluated_prefix": prefix,
                            "unreviewed_count": sum(row["outcome"] == "unreviewed" for row in prefix)}
        regressions = [i for i, row in rows.items() if row["outcome"] == "regressed"]
        reports[model] = {"decision": decide(remaining=None, regressions=regressions),
                          "known_reason_regressions": regressions, "reviewed_pairs": rows, "queues": queues}
    if hits != ratings.keys() or len(ratings) != len(review["items"]):
        raise ValueError("The masked ratings contain unmatched or duplicate results")
    return {"scope": "partial_challenge_review_two_blind_agents", "models": reports,
            "input_sha256": {path.name: hash_file(path) for path in (packet_path, key_path, report_path)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    payload = encode(replay(args.workspace.resolve(), args.trial.resolve()))
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Saved result differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(payload)


if __name__ == "__main__":
    main()
