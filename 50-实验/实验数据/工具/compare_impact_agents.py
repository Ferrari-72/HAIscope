"""Compare matched revision outcomes on the same frozen ToxiCN cohort."""

import argparse
from pathlib import Path

from prepare_impact_development import TRAIN
from replay_diagnostic_selection import digest, encode, read
from score_impact_published_reference import evaluate


def compare_labels(expected, agents):
    ids = sorted(expected)
    shared = [i for i in ids if all(None not in (a["old"][i], a["new"][i]) for a in agents)]
    opportunities = [[i for i in ids if a["old"][i] == expected[i] and a["new"][i] is not None]
                     for a in agents]
    return {
        "own_old_correct_opportunities": [len(rows) for rows in opportunities],
        "shared_old_correct_opportunity_ids": sorted(set.intersection(*(set(rows) for rows in opportunities))),
        "shared_paired_ids": shared,
        "transition_disagreement_ids": [
            i for i in shared if len({(a["old"][i], a["new"][i]) for a in agents}) > 1
        ],
        "regressed_ids_by_agent": [
            [i for i in rows if agent["new"][i] != expected[i]]
            for agent, rows in zip(agents, opportunities, strict=True)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    if len(args.runs) < 2 or len({p.resolve() for p in args.runs}) != len(args.runs):
        parser.error("Select at least two distinct run directories")
    workspace, trial = args.workspace.resolve(), args.trial.resolve()
    reports = [evaluate(workspace, trial, p.resolve()) for p in args.runs]
    versions = [read(p / "paired-predictions.json") for p in args.runs]
    labels = [{stage: condition["labels"] for stage, condition in v["runs"][0]["conditions"].items()}
              for v in versions]
    corpus = read(workspace / TRAIN)
    expected = {i: corpus[int(i)]["toxic"] for i in labels[0]["old"]}
    result = {
        "scope": "same_development_cohort_and_revision_across_agents",
        "reference": "published_labels_without_new_adjudication",
        "runs": reports,
        "comparison": compare_labels(expected, labels),
        "prediction_sha256": [digest((p / "paired-predictions.json").read_bytes()) for p in args.runs],
    }
    data = encode(result)
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("The saved comparison differs from replay")
    else:
        with args.output.open("xb") as file:
            file.write(data)
    print(result["comparison"])


if __name__ == "__main__":
    main()
