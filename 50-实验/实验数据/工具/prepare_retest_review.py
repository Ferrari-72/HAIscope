"""Bind a paired retest report to the guide versions presented for human review."""

import argparse
import json
from pathlib import Path

from assess_retest import assess_retest
from compile_guide_revision import workspace_path
from paired_retest import CRITERIA_FILE
from replay_diagnostic_selection import digest, encode
from score_paired_retest import evaluate


def receipt(workspace, path):
    return {"path": path.relative_to(workspace).as_posix(), "sha256": digest(path.read_bytes())}


def prepare_review(workspace, old_guide, new_guide, frozen, run, references, *, reason_review=None, criteria=None):
    """Return an evidence packet suitable for the evidence field of an acceptance record."""
    workspace = Path(workspace).resolve()
    old_guide, new_guide, frozen, run, references = (
        workspace_path(workspace, path) for path in (old_guide, new_guide, frozen, run, references)
    )
    inputs = {
        "frozen_manifest": workspace_path(workspace, frozen / "manifest.json"),
        "run_manifest": workspace_path(workspace, run / "manifest.json"),
        "pairs": workspace_path(workspace, run / "pairs.json"),
        "references": references,
    }
    if reason_review is not None:
        inputs["reason_review"] = workspace_path(workspace, reason_review)
    base, candidate = (receipt(workspace, path) for path in (old_guide, new_guide))
    frozen_raw = inputs["frozen_manifest"].read_bytes()
    guide_hashes = json.loads(frozen_raw)["input_sha256"]
    for name, key, guide in (("base", "old_guide", base), ("candidate", "new_guide", candidate)):
        if guide["sha256"] != guide_hashes[key]:
            raise ValueError(f"The {name} guide differs from the frozen retest guide")

    report = evaluate(frozen, run, references, reason_review=inputs.get("reason_review"))
    verified_hashes = report["input_sha256"]
    receipts = {name: receipt(workspace, path) for name, path in inputs.items()}
    if (verified_hashes["frozen_manifest"] != digest(frozen_raw)
            or any(entry["sha256"] != verified_hashes[name] for name, entry in receipts.items())
            or receipt(workspace, old_guide) != base or receipt(workspace, new_guide) != candidate):
        raise ValueError("Review inputs changed during preparation")
    result = {"status": "version_bound_retest_review", "base": base, "candidate": candidate,
              "receipts": receipts, "score_sha256": digest(encode(report)), "score": report}
    if "candidate_config" in guide_hashes:
        result["execution_config_sha256"] = {"base": guide_hashes["config"],
                                             "candidate": guide_hashes["candidate_config"]}
    frozen_criteria_hash = guide_hashes.get("criteria")
    if frozen_criteria_hash is not None or criteria is not None:
        path = workspace_path(workspace, frozen / CRITERIA_FILE if criteria is None else criteria)
        raw = path.read_bytes()
        criteria_hash = digest(raw)
        if frozen_criteria_hash is not None and criteria_hash != frozen_criteria_hash:
            raise ValueError("Supplied criteria file does not match the frozen adoption criteria")
        result["adoption_assessment"] = assess_retest(report, json.loads(raw))
        result["adoption_assessment"]["criteria_frozen"] = frozen_criteria_hash is not None
        receipts["criteria"] = {"path": path.relative_to(workspace).as_posix(), "sha256": criteria_hash}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "old_guide", "new_guide", "frozen", "run", "references", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--reason-review", type=Path)
    parser.add_argument("--criteria", type=Path)
    args = parser.parse_args()
    try:
        workspace = args.workspace.resolve()
        payload = encode(prepare_review(workspace, args.old_guide, args.new_guide, args.frozen, args.run,
                                        args.references, reason_review=args.reason_review, criteria=args.criteria))
        with workspace_path(workspace, args.output).open("xb") as stream:
            stream.write(payload)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")


if __name__ == "__main__":
    main()
