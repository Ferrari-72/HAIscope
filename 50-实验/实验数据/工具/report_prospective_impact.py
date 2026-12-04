"""Audit and score a prospectively ordered shared pool using published labels."""

import argparse
from math import comb
from pathlib import Path

from local_trial_request_log import verify_pair
from prepare_impact_development import REVISION, TRAIN, hash_file
from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import curve, valid_labels
from run_prospective_impact import freeze_ranking
import rank_impact_by_scope


def evaluate(workspace, directory):
    files = {name: directory / f"{name}.json" for name in (
        "cohort", "preset", "ranking", "freeze", "old", "new", "verified-pair",
    )}
    cohort, preset, ranking, freeze, old, new, recorded_pair = (read(path) for path in files.values())
    corpus_path = workspace / TRAIN
    attribution = "scope_selector_sha256" in cohort
    revision_path = workspace / cohort.get("revision_path", REVISION)
    if attribution and (cohort["control_interval"] != 4 or
                        cohort["scope_selector_sha256"] != hash_file(Path(rank_impact_by_scope.__file__))):
        raise ValueError("Scope selector differs from the freeze")
    if (hash_file(corpus_path) != cohort["corpus_sha256"] or hash_file(revision_path) != cohort["revision_sha256"]
            or hash_file(files["cohort"]) != preset["cohort_sha256"]
            or hash_file(files["cohort"]) != ranking["cohort_sha256"]
            or hash_file(files["ranking"]) != freeze["ranking_sha256"]
            or hash_file(files["old"]) != ranking["old_sha256"]
            or files["ranking"].stat().st_mtime_ns >= (directory / "new.requests.jsonl").stat().st_mtime_ns):
        raise ValueError("The shared pool, revision or ordering differs from the freeze")
    revision, corpus = read(revision_path), read(corpus_path)
    guide = workspace / revision["guide"]
    pair = verify_pair(directory, guide, corpus_path)
    if pair != recorded_pair:
        raise ValueError("Exact request audit differs from the saved pair")
    ids = [row["id"] for row in cohort["cases"]]
    if ids != freeze["run_new"]:
        raise ValueError("Saved runs do not use the frozen cohort")
    pool = [{"id": i, "text": corpus[int(i)]["content"]} for i in ids]
    if any(digest(case["text"].encode()) != row["text_sha256"]
           for case, row in zip(pool, cohort["cases"], strict=True)):
        raise ValueError("Selected text differs from its frozen hash")
    reasons = {i: old["records"][i].get("reason") if old["records"][i]["status"] == "valid" else None for i in ids}
    reconstructed = freeze_ranking(pool, revision, reasons, cohort["seed"], ranking["budget"],
                                   attribution=attribution)
    if (any(ranking[key] != value for key, value in reconstructed.items())
            or digest(encode(reasons)) != ranking["selector_input_sha256"]):
        raise ValueError("Ranking cannot be reconstructed from the old reasons")

    expected = {i: corpus[int(i)]["toxic"] for i in ids}
    if any(type(value) is not int or value not in (0, 1) for value in expected.values()):
        raise ValueError("Published reference must be a binary label")
    before, after = (valid_labels(run["records"], ids) for run in (old, new))
    full = curve(ids, expected, before, after, len(ids))[-1]
    regressions = len(full["regressed"])
    budget = ranking["budget"]
    return {
        "scope": "prospective_development_shared_pool",
        "reference": "published_labels_without_independent_adjudication",
        "case_count": len(ids), "full_pool": full, "agent": old["manifest"]["model"],
        "rankings_frozen_before_revised_requests": True,
        "curves": {name: curve(order, expected, before, after, budget) for name, order in ranking["orders"].items()},
        "uniform_random_conditional_on_pool": [
            {"budget": k, "expected_regressions": k * regressions / len(ids),
             "probability_at_least_one": 1 - comb(len(ids) - regressions, k) / comb(len(ids), k)}
            for k in range(1, budget + 1)
        ],
        "input_sha256": {name: hash_file(path) for name, path in files.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "directory", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = encode(evaluate(args.workspace.resolve(), args.directory.resolve()))
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("Saved report differs from replay")
    else:
        with args.output.open("xb") as file:
            file.write(data)
    print(args.output)


if __name__ == "__main__":
    main()
