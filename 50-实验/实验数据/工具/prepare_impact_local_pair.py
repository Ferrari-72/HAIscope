"""Prepare, freeze, and export a local model pair for the frozen impact cohort."""

import argparse
from pathlib import Path

from local_trial_request_log import expected_requests, verify_pair, verify_stage
from prepare_impact_development import DATA, REVISION, TRAIN, TRIALS
from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import valid_labels
from score_impact_development import load_cohort


def file_sha(path):
    return digest(path.read_bytes())


def save(path, data):
    with path.open("xb") as handle:
        handle.write(encode(data))


def run_preset(workspace, trial, cases, hashes, revision):
    archived = read(workspace / DATA / TRIALS[0][0] / "preset.json")
    return {"status": "local_development_pair", "cohort_sha256": file_sha(trial / "preset.json"),
            "ranking_sha256": hashes["ranking"], "guide_sha256": hashes["guide"], "revision_sha256": hashes["revision"],
            **{key: archived[key] for key in ("model", "weights_sha256", "max_new_tokens")},
            "instruction": revision["comparison_input"], "patch": revision["patch"],
            "cases": [{"id": i} for i in sorted(case_id for case_id, _ in cases.values())]}


def prepare(workspace, trial, run_dir, step):
    _, cases, prompts, hashes = load_cohort(workspace, trial)
    revision = read(workspace / REVISION)
    preset = run_preset(workspace, trial, cases, hashes, revision)
    preset_path = run_dir / "preset.json"
    if step == "prepare":
        run_dir.mkdir(parents=True, exist_ok=False)
        save(preset_path, preset)
        return
    if read(preset_path) != preset:
        raise ValueError("Local execution preset differs from the frozen impact cohort and revision")

    guide, corpus = workspace / revision["guide"], workspace / TRAIN
    ids = [row["id"] for row in preset["cases"]]
    baseline_path = run_dir / "old.json"
    baseline = read(baseline_path)
    manifest = baseline["manifest"]
    expected_identity = {"preset_sha256": file_sha(preset_path), "guide_sha256": hashes["guide"],
                         "corpus_sha256": hashes["corpus"], "model": preset["model"],
                         "weights_sha256": preset["weights_sha256"], "max_new_tokens": preset["max_new_tokens"]}
    if baseline["stage"] != "old" or any(manifest[key] != value for key, value in expected_identity.items()):
        raise ValueError("Baseline runtime does not match the pinned model or frozen inputs")
    old = valid_labels(baseline["records"], ids)
    if step == "freeze":
        log = run_dir / "old.requests.jsonl"
        expected = expected_requests(preset, "old", guide.read_text(encoding="utf-8-sig"), read(corpus), ids)
        verify_stage(log, expected, baseline["records"])
        save(run_dir / "freeze.json", {"manifest": manifest, "old_sha256": file_sha(baseline_path),
                                       "old_requests_sha256": file_sha(log), "run_new": ids})
        return

    verified = verify_pair(run_dir, guide, corpus)
    revised = read(run_dir / "new.json")
    new = valid_labels(revised["records"], ids)
    settings = {key: value for key, value in manifest.items()
                if key not in {"guide_sha256", "preset_sha256", "corpus_sha256"}}
    settings["instruction_sha256"] = digest(preset["instruction"].encode("utf-8"))
    settings_sha = digest(encode(settings))
    exported = {"cohort_sha256": hashes["preset"], "audit": verified,
                "runs": [{"agent": manifest["model"], "slot": 1, "conditions": {
                    stage: {"prompt_sha256": prompts[stage], "settings_sha256": settings_sha, "labels": labels}
                    for stage, labels in (("old", old), ("new", new))}}]}
    save(run_dir / "paired-predictions.json", exported)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "freeze", "export"))
    for arg in ("workspace", "trial", "run_dir"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    try:
        prepare(args.workspace.resolve(), args.trial, args.run_dir, args.step)
    except (TypeError, ValueError, KeyError, IndexError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
