"""Replay verified old requests against another revision on the same pool."""

import argparse
import os
from pathlib import Path
import shutil
import sys

from local_trial_request_log import expected_requests, verify_pair, verify_stage
from prepare_impact_development import TRAIN, hash_file
from prepare_impact_local_pair import save
from rank_impact_with_reasons import rank_impact
from replay_diagnostic_selection import read
from replay_regression_selection import curve, valid_labels
import run_local_toxicity_trial as local


def run(root, trial, baseline, revision_path, output, weights, server):
    revision = read(revision_path)
    guide = root / revision["guide"]
    corpus_path = root / TRAIN
    corpus = read(corpus_path)
    old_audit = verify_pair(baseline, guide, corpus_path)
    if old_audit != read(baseline / "verified-pair.json"):
        raise ValueError("The reused baseline does not match its saved audit")
    preset = read(baseline / "preset.json")
    ids = [case["id"] for case in preset["cases"]]
    if preset["instruction"] != revision["comparison_input"]:
        raise ValueError("The new revision expects a different common instruction")
    if hash_file(guide) != revision["guide_sha256"] or hash_file(weights) != preset["weights_sha256"]:
        raise ValueError("The guide or model differs from the saved inputs")
    old = read(baseline / "old.json")
    if hash_file(server) != old["manifest"]["llama_server_sha256"]:
        raise ValueError("The local runtime differs from the old request environment")
    preset["patch"] = revision["patch"]
    old_requests = baseline / "old.requests.jsonl"
    guide_text = guide.read_text(encoding="utf-8-sig")
    rows = expected_requests(preset, "old", guide_text, corpus, ids)
    verify_stage(old_requests, rows, old["records"])
    pool = [{"id": i, "text": corpus[int(i)]["content"]} for i in ids]
    reasons = {i: row.get("reason") if row["status"] == "valid" else None
               for i, row in old["records"].items()}
    prior_ranking = read(trial / "ranking.json")
    ranking = rank_impact(pool, revision, reasons, prior_ranking["seed"], prior_ranking["budget"])

    output.mkdir()
    save(output / "preset.json", preset)
    save(output / "ranking.json", ranking)
    save(output / "baseline-reuse.json", {
        "source": baseline.relative_to(root).as_posix(),
        "revision_sha256": hash_file(revision_path),
        "original_old_sha256": hash_file(baseline / "old.json"),
        "original_pair_sha256": hash_file(baseline / "verified-pair.json"),
        "old_request_log_sha256": hash_file(old_requests),
        "scope": "identical old requests; only preset digest rebound for the alternate revision",
    })
    shutil.copyfile(old_requests, output / old_requests.name)
    old["manifest"]["preset_sha256"] = hash_file(output / "preset.json")
    save(output / "old.json", old)
    save(output / "freeze.json", {
        "manifest": old["manifest"], "old_sha256": hash_file(output / "old.json"),
        "old_requests_sha256": hash_file(output / "old.requests.jsonl"), "run_new": ids,
        "ranking_sha256": hash_file(output / "ranking.json"),
    })
    os.environ["LLAMA_ARG_REASONING"] = preset["reasoning_mode"]
    sys.argv = [local.__file__, str(output), "new", str(weights), str(server), "--record-requests"]
    local.main()
    pair = verify_pair(output, guide, corpus_path)
    save(output / "verified-pair.json", pair)
    labels = [valid_labels(run["records"], ids) for run in (old, read(output / "new.json"))]
    expected = {i: corpus[int(i)]["toxic"] for i in ids}
    save(output / "published-impact-report.json", {
        "scope": "additional_revision_same_development_cohort", "reference": "published_labels",
        "model": preset["model"], "revision": revision["id"],
        "full_pool": curve(ids, expected, *labels, len(ids))[-1],
        "curves": {name: curve(order, expected, *labels, ranking["budget"])
                   for name, order in ranking["orders"].items()},
        "pair_sha256": hash_file(output / "verified-pair.json"),
        "ranking_sha256": hash_file(output / "ranking.json"),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "baseline", "revision", "output", "weights", "server"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(path.resolve() for path in vars(args).values()))
