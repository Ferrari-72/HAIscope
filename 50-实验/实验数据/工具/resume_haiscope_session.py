"""Resume a saved local HAIscope session using completed review inputs."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
from compile_guide_revision import require_text, workspace_path
from haiscope_round import diagnosis_only, run_round
from replay_diagnostic_selection import digest, encode


START_INPUTS = {
    "guide": "frozen/guide.md",
    "cases": "frozen/cases.json",
    "annotations": "batch/annotations.json",
    "findings": "findings.json",
    "feedback": "feedback.json",
}
START_REQUIRED = {*START_INPUTS.values(), "triage.json", "delivery/guide.md"}
REVIEW_INPUTS = ("protocol", "reviews", "findings", "feedback", "baseline")
ROUND_OPTIONS = ("mode", "proposal", "impact", "evaluation", "acceptance", "decision")
DERIVED_BASELINE = "resume/baseline.json"
SAVED_SPEC = "resume/round-spec.json"
SAVED_REVIEW_SPEC = "resume/review-spec.json"


def verify_start(directory):
    manifest_path = workspace_path(directory, "manifest.json")
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or manifest.get("status") != "awaiting_review":
        raise ValueError("Start session is not ready for review")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or not START_REQUIRED <= artifacts.keys():
        raise ValueError("Start session manifest is missing required artifact receipts")
    for name, expected in artifacts.items():
        if Path(name).anchor:
            raise ValueError(f"Start session artifact must be relative: {name}")
        if digest(workspace_path(directory, name).read_bytes()) != expected:
            raise ValueError(f"Start session artifact {name} changed")
    if artifacts["frozen/guide.md"] != artifacts["delivery/guide.md"]:
        raise ValueError("Start session delivery guide differs from the frozen guide")
    return digest(raw)


def derive_baseline(start, agent):
    require_text(agent, "Baseline Agent")
    cases = json.loads((start / START_INPUTS["cases"]).read_bytes())
    annotations = json.loads((start / START_INPUTS["annotations"]).read_bytes())
    by_case = {}
    for row in annotations:
        if row["agent"] != agent:
            continue
        case_id, label, reason = row["case_id"], row["label"], row["reason"]
        if case_id in by_case:
            raise ValueError(f"{agent}: multiple annotations for case {case_id}")
        if type(label) is int:
            raise ValueError(f"{case_id}: numeric label requires an explicit baseline with string category names")
        if any(value is not None and not isinstance(value, str) for value in (label, reason)):
            raise ValueError(f"{case_id}: baseline label and reason must be text or null")
        by_case[case_id] = {"label": label, "reason": reason}
    if by_case.keys() != {row["id"] for row in cases}:
        raise ValueError(f"{agent}: saved annotations must cover every start-session case")
    return encode(by_case)


def resume_session(workspace, start_directory, review_spec, output):
    workspace, output = workspace.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    start = workspace_path(workspace, start_directory)
    start_sha256 = verify_start(start)
    review_raw = review_spec.read_bytes()
    review = json.loads(review_raw)
    if not isinstance(review, dict):
        raise ValueError("Review specification must be a JSON object")
    unknown = review.keys() - {*REVIEW_INPUTS, *ROUND_OPTIONS, "baseline_agent"}
    if unknown:
        raise ValueError(f"Unknown review inputs: {', '.join(sorted(unknown))}")
    if not diagnosis_only(review) and ("baseline" in review) == ("baseline_agent" in review):
        raise ValueError("Supply exactly one of baseline and baseline_agent")
    spec = {key: workspace_path(start, name).relative_to(workspace).as_posix()
            for key, name in START_INPUTS.items()}
    spec.update({key: review[key] for key in (*REVIEW_INPUTS, *ROUND_OPTIONS) if key in review})
    baseline = derive_baseline(start, review["baseline_agent"]) if "baseline_agent" in review else None

    with TemporaryDirectory(prefix="haiscope-resume-", dir=workspace) as temporary, TemporaryDirectory(
            prefix="haiscope-delivery-", dir=output.parent) as transaction:
        inputs, stage = Path(temporary), Path(transaction) / "result"
        executed = spec.copy()
        if baseline is not None:
            temp_baseline = inputs / "baseline.json"
            temp_baseline.write_bytes(baseline)
            executed["baseline"] = temp_baseline.relative_to(workspace).as_posix()
            spec["baseline"] = DERIVED_BASELINE
        executed_path = inputs / "round-spec.json"
        executed_path.write_bytes(encode(executed))
        manifest = run_round(workspace, executed_path, stage)

        if verify_start(start) != start_sha256 or review_spec.read_bytes() != review_raw:
            raise ValueError("Start session or review specification changed during resumption")
        (stage / "resume").mkdir()
        (stage / SAVED_REVIEW_SPEC).write_bytes(review_raw)
        spec_raw = encode(spec)
        (stage / SAVED_SPEC).write_bytes(spec_raw)
        manifest["spec_sha256"] = digest(spec_raw)
        manifest["resume"] = {
            "start_manifest": {"path": (start / "manifest.json").relative_to(workspace).as_posix(),
                               "sha256": start_sha256},
            "review_spec_sha256": digest(review_raw),
            "round_spec": {"path": SAVED_SPEC, "path_base": "output", "sha256": digest(spec_raw)},
        }
        if baseline is not None:
            (stage / DERIVED_BASELINE).write_bytes(baseline)
            manifest["inputs"]["baseline"] = {"path": DERIVED_BASELINE, "path_base": "output", "sha256": digest(baseline)}
            manifest["resume"]["baseline_agent"] = review["baseline_agent"]
            manifest["resume"]["round_spec"]["baseline_path_base"] = "output"
        (stage / "manifest.json").write_bytes(encode(manifest))
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        commit_artifact(stage, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "start_directory", "review_spec", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        resume_session(args.workspace, args.start_directory, args.review_spec, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")
    print(f"HAIscope resume: {args.output.resolve()}")


if __name__ == "__main__":
    main()
