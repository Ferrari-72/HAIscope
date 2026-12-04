"""Replay the archived diagnosis, feedback, impact review and guide delivery."""

import argparse
from pathlib import Path

from export_revision_review import export
from queue_premise_review import queue
from replay_diagnostic_selection import digest, encode, read
from replay_impact_reviews import replay as replay_impact
from replay_reason_impact import replay as replay_reason
from reproduce_haiscope import DATA
from revision_diagnosis import replay as diagnose


def replay(workspace, output):
    data = workspace / DATA
    trial = data / "ToxiCN-impact-prospective-shared-v1"
    stages = (
        ("diagnosis", diagnose(workspace, include_toxic_premises=True),
         data / "archived-revision-diagnosis-v2.json"),
        ("premise_review_queue", queue(workspace), data / "toxic-premise-review-queue-v1.json"),
        ("label_impact", replay_impact(workspace, trial), trial / "blind-review-queue-replay-v1.json"),
        ("reason_impact", replay_reason(workspace, trial), trial / "reason-impact-queue-replay-v1.json"),
    )
    artifacts = {}
    for name, actual, archived in stages:
        payload = encode(actual)
        if payload != archived.read_bytes():
            raise ValueError(f"{name}: the archived workflow stage differs from replay")
        artifacts[f"{name}.json"] = payload
    output.mkdir()
    guides = output / "guide-delivery"
    export(workspace, guides, include_reason_review=True)
    for name in ("manifest.json", "SocialTC.md", "ToxiCN.md"):
        if (guides / name).read_bytes() != (data / "guide-review-delivery-v2" / name).read_bytes():
            raise ValueError(f"Guide delivery differs from replay: {name}")
    for name, payload in artifacts.items():
        with (output / name).open("xb") as file:
            file.write(payload)
    result = {
        "scope": "reproducible_archived_development_workflow",
        "source_limits": [
            "Recorded human feedback and published labels remain distinct.",
            "Contextual model assessments and masked Agent judgments are development evidence.",
            "Independent validation of selection advantage and candidate adoption is pending.",
        ],
        "stage_sha256": {name: digest(payload) for name, payload in artifacts.items()},
        "guide_delivery_sha256": digest((guides / "manifest.json").read_bytes()),
        "published_guides": {
            task: {"file": "guide-delivery/" + row["filename"],
                   "version": row["version"], "adopted_revisions": row["adopted_revisions"]}
            for task, row in read(guides / "manifest.json")["guides"].items()
        },
    }
    with (output / "workflow-manifest.json").open("xb") as file:
        file.write(encode(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    replay(args.workspace.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
