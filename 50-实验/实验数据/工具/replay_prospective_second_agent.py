"""Test whether frozen queues transfer to a second Agent on the same revision."""

import argparse
import os
from pathlib import Path
import sys

from compare_impact_agents import compare_labels
from local_trial_request_log import expected_requests, verify_pair, verify_stage
from prepare_impact_development import REVISION, TRAIN, hash_file
from prepare_impact_local_pair import save
from replay_diagnostic_selection import read
from replay_regression_selection import curve, valid_labels
from report_prospective_impact import evaluate
import run_local_toxicity_trial as local


def run(workspace, primary, directory, weights, server):
    primary_result = evaluate(workspace, primary)
    preset = read(primary / "preset.json")
    ranking = read(primary / "ranking.json")
    revision = read(workspace / REVISION)
    guide = workspace / revision["guide"]
    corpus_path = workspace / TRAIN
    corpus = read(corpus_path)
    ids = [case["id"] for case in preset["cases"]]
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    weights_hash = hash_file(weights)
    if weights_hash != "183715c435899236895da3869489cc30ac241476b4971a20285b1a462818a5b4":
        raise ValueError("Unexpected second Agent weights")
    preset.update(model=model, weights_sha256=weights_hash)
    directory.mkdir()
    save(directory / "preset.json", preset)
    os.environ["LLAMA_ARG_REASONING"] = preset["reasoning_mode"]

    def stage(name):
        sys.argv = [local.__file__, str(directory), name, str(weights), str(server), "--record-requests"]
        local.main()

    stage("old")
    old_path, old_log = (directory / n for n in ("old.json", "old.requests.jsonl"))
    old = read(old_path)
    verify_stage(old_log, expected_requests(preset, "old", guide.read_text(encoding="utf-8-sig"), corpus, ids),
                 old["records"])
    save(directory / "freeze.json", {
        "manifest": old["manifest"], "old_sha256": hash_file(old_path),
        "old_requests_sha256": hash_file(old_log), "run_new": ids,
        "ranking_sha256": hash_file(primary / "ranking.json"),
    })
    stage("new")
    pair = verify_pair(directory, guide, corpus_path)
    save(directory / "verified-pair.json", pair)
    labels = [{name: valid_labels(read(path / (name + ".json"))["records"], ids)
               for name in ("old", "new")} for path in (primary, directory)]
    expected = {i: corpus[int(i)]["toxic"] for i in ids}
    before, after = (labels[-1][name] for name in ("old", "new"))
    save(directory / "cross-agent-transfer-report.json", {
        "scope": "development_cross_agent_transfer_of_primary_frozen_queues",
        "reference": "published_labels_without_human_adjudication",
        "ranking_agent": primary_result["agent"], "transfer_agent": model,
        "ranking_sha256": hash_file(primary / "ranking.json"),
        "verified_pair_sha256": hash_file(directory / "verified-pair.json"),
        "primary_full_pool": primary_result["full_pool"],
        "transfer_full_pool": curve(ids, expected, before, after, len(ids))[-1],
        "comparison": compare_labels(expected, labels),
        "transfer_curves": {method: curve(order, expected, before, after, ranking["budget"])
                            for method, order in ranking["orders"].items()},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "primary", "directory", "weights", "server"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(path.resolve() for path in vars(args).values()))
