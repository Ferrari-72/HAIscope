"""Score the frozen prospective impact queues against a submitted human review."""

import argparse
import json
from pathlib import Path

from compare_impact_agents import compare_labels
from compile_guide_revision import workspace_path
from local_trial_request_log import verify_pair
from prepare_impact_development import REVISION, TRAIN
from replay_diagnostic_selection import digest, encode, read
from replay_impact_reviews import replay, review_prefix
from replay_regression_selection import curve, valid_labels
from report_prospective_impact import evaluate
from score_impact_development import validate_reviews


def score_review(workspace, trial, answers, *, require_complete=True, transfer=None):
    evaluate(workspace, trial)
    packet_path = trial / "blind-review-packet-v1.json"
    packet, key, cohort, ranking, old, new = (read(trial / name) for name in (
        packet_path.name, "blind-review-key-v1.json", "cohort.json", "ranking.json", "old.json", "new.json",
    ))
    packet_hash = digest(packet_path.read_bytes())
    guide_path = workspace_path(workspace, packet["guide_file"])
    revision = read(workspace / REVISION)
    if (packet_hash != key["packet_sha256"] or guide_path != (workspace / revision["guide"]).resolve()
            or digest(guide_path.read_bytes()) != packet["guide_sha256"]):
        raise ValueError("The review packet differs from the old guide or key")
    ids = [row["id"] for row in cohort["cases"]]
    source = read(workspace / TRAIN)
    cases = {row["id"]: (key["to_corpus"][row["id"]], row["text"]) for row in packet["cases"]}
    if (len(cases) != len(packet["cases"]) or len(cases) != len(ids)
            or {i for i, _ in cases.values()} != set(ids)
            or any(source[int(i)]["content"] != text for i, text in cases.values())):
        raise ValueError("Masked review text differs from the paired pool")
    review = validate_reviews(answers, cases, packet_hash)
    missing = sorted(set(ids) - review.keys())
    if require_complete and missing:
        raise ValueError("Submit a judgment or an explicit unresolved reason for every case")
    expected = {i: row["label"] for i, row in review.items() if row["label"] is not None}
    before, after = (valid_labels(record["records"], ids) for record in (old, new))
    result = {
        "scope": "submitted_review_on_frozen_development_pool",
        "reviewer_id": answers["reviewer_id"].strip(),
        "packet_sha256": packet_hash,
        "reviewed_count": len(review),
        "unreviewed_ids": missing,
        "unresolved_ids": sorted(review.keys() - expected.keys()),
        "published_reference_disagreements": [i for i in ids if i in expected and expected[i] != source[int(i)]["toxic"]],
        **score_labels(ids, ranking, expected, before, after),
    }
    if transfer is not None:
        pair = verify_pair(transfer, guide_path, workspace / TRAIN)
        freeze = read(transfer / "freeze.json")
        other_preset, primary_preset = (read(path / "preset.json") for path in (transfer, trial))
        model_fields = {"model", "weights_sha256"}
        if (pair != read(transfer / "verified-pair.json")
                or freeze["ranking_sha256"] != digest((trial / "ranking.json").read_bytes())
                or freeze["run_new"] != ids
                or {k: v for k, v in other_preset.items() if k not in model_fields}
                != {k: v for k, v in primary_preset.items() if k not in model_fields}
                or other_preset["weights_sha256"] == primary_preset["weights_sha256"]):
            raise ValueError("The second Agent does not match the frozen trial and ranking")
        other = {stage: valid_labels(read(transfer / f"{stage}.json")["records"], ids)
                 for stage in ("old", "new")}
        agents = [{"old": before, "new": after}, other]
        result["cross_agent"] = {
            "agent_order": [primary_preset["model"], other_preset["model"]],
            "comparison": compare_labels(expected, agents),
            "transfer": score_labels(ids, ranking, expected, other["old"], other["new"]),
            "transfer_pair_sha256": digest((transfer / "verified-pair.json").read_bytes()),
        }
    return result


def score_labels(ids, ranking, expected, before, after):
    return {
        "full_pool": curve(ids, expected, before, after, len(ids))[-1],
        "curves": {name: curve(order, expected, before, after, ranking["budget"])
                   for name, order in ranking["orders"].items()},
        "queue_decisions": {name: review_prefix(order, expected.get, before, after)
                            for name, order in ranking["orders"].items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("workspace", "trial", "answers", "output"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--transfer", type=Path, help="verified pair for a second Agent on the same pool")
    parser.add_argument("--blind-agent-replay", action="store_true",
                        help="replay the archived blind Agent judgments instead of a human submission")
    args = parser.parse_args()
    answer_bytes = args.answers.read_bytes()
    answers = json.loads(answer_bytes)
    workspace, trial = args.workspace.resolve(), args.trial.resolve()
    if args.blind_agent_replay:
        archived = trial / "blind-agent-review-report-v1.json"
        if args.answers.resolve() != archived:
            parser.error("Use the archived blind Agent review for replay")
        replay(workspace, trial)
        answers = {
            "reviewer_id": "blind_a + blind_b",
            "packet_sha256": answers["packet_sha256"],
            "reviews": [
                {"review_id": row["review_id"], "label": row["labels"][0]
                 if row["labels"][0] == row["labels"][1] else None,
                 "quote": row["quotes"][0], "basis": "Archived blind Agent judgment.", "seconds": None}
                for row in answers["items"]
            ],
        }
    report = score_review(workspace, trial, answers, transfer=args.transfer)
    if args.blind_agent_replay:
        report["scope"] = "blind_agent_judgments_on_frozen_development_pool"
    report["answers_sha256"] = digest(answer_bytes)
    with args.output.open("xb") as output:
        output.write(encode(report))


if __name__ == "__main__":
    main()
