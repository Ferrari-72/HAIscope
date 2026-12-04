"""Run one offline HAIscope round from a workspace-relative input specification."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
import select_impact_candidates as impact_selector
from compile_guide_edits import compile_candidate
from compile_guide_revision import require_text, workspace_path
from export_revision_review import export_accepted, export_review_decision
from prepare_diagnostic_observations import write_observations
from replay_diagnostic_selection import digest, encode
from score_feedback_comparison import CONDITIONS


REQUIRED_INPUTS = ("guide", "cases", "annotations", "findings")
POLICY_INPUTS = ("protocol", "reviews", "feedback", "baseline")
EVALUATION_INPUTS = ("compiled_directory", "cohort", "runs")


def resolve_input(workspace, spec, name):
    value = spec[name]
    require_text(value, f"Spec input {name}")
    if Path(value).anchor:
        raise ValueError(f"{name}: expected a workspace-relative path")
    return workspace_path(workspace, value)


def receipt(root, path):
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path.read_bytes())}


def write_report(directory, report):
    directory.mkdir()
    (directory / "report.json").write_bytes(encode(report))


def exclude_feedback_cases(pool, feedback_raw, source_cases=None):
    pool_texts = impact_selector.pool_texts(pool)
    entries = json.loads(feedback_raw)
    if not isinstance(entries, list):
        raise ValueError("Feedback for exclusion must be an array")
    ids, hashes = set(), set()
    for entry in entries:
        case_id = entry["case_id"]
        require_text(case_id, "Feedback case ID")
        ids.add(case_id)
        text_hash = entry.get("text_sha256") or entry.get("record", {}).get("text_sha256")
        if text_hash is not None:
            require_text(text_hash, "Feedback text hash")
            hashes.add(text_hash)
    if source_cases is not None:
        hashes.update(digest(row["text"].encode("utf-8")) for row in json.loads(source_cases.read_bytes())
                      if row["id"] in ids)
    excluded = sorted(case_id for case_id, body in pool_texts.items()
                      if case_id in ids or digest(body.encode("utf-8")) in hashes)
    blocked = set(excluded)
    return [row for row in pool if row["id"] not in blocked], excluded


def rank_retests(pool_path, revision_path, seed, budget, guide_path=None, *, feedback=None, source_cases=None):
    require_text(seed, "Impact selection seed")
    if type(budget) is not int:
        raise ValueError("Impact selection budget must be an integer")
    pool_raw, revision_raw = (path.read_bytes() for path in (pool_path, revision_path))
    pool, revision = json.loads(pool_raw), json.loads(revision_raw)
    if not isinstance(revision, dict):
        raise ValueError("Impact revision must be a JSON object")
    scope = impact_selector.project_revision(revision)
    if guide_path is not None:
        guide_raw = guide_path.read_bytes()
        guide = guide_raw.decode("utf-8-sig")
        if any(clause not in guide for clause in scope["clauses"]):
            raise ValueError("Impact clauses do not match the frozen guide")
        guide_sha256 = digest(guide_raw)
        if revision.get("guide_sha256", guide_sha256) != guide_sha256:
            raise ValueError("Impact revision refers to a different frozen guide")
    eligible = pool
    if feedback is not None:
        feedback_raw = feedback.read_bytes()
        eligible, excluded = exclude_feedback_cases(pool, feedback_raw, source_cases)
        if budget > len(eligible):
            raise ValueError("Retest budget exceeds the pool after excluding feedback cases")
    report = impact_selector.rank(eligible, revision, seed, budget)
    report["input_sha256"] = {"pool": digest(pool_raw), "revision_file": digest(revision_raw),
                              "scope": digest(encode(scope)),
                              "selector": digest(Path(impact_selector.__file__).read_bytes())}
    if feedback is not None:
        report.update(pool_size=len(pool), eligible_pool_size=len(eligible), excluded_feedback_case_ids=excluded)
        report["input_sha256"]["feedback"] = digest(feedback_raw)
    return report


def diagnosis_only(spec):
    mode = spec.get("mode", "policy")
    if mode not in ("policy", "diagnosis"):
        raise ValueError("Round mode must be policy or diagnosis")
    if mode == "diagnosis" and spec.keys() & {"protocol", "reviews", "baseline", "baseline_agent"}:
        raise ValueError("Diagnosis mode does not take protocol, reviews or a policy baseline")
    return mode == "diagnosis"


def process_stages(workspace, staged, inputs, evaluation, acceptance, inputs_before, *,
                   proposal=None, impact=None, decision=None):
    from haiscope import apply_policy, diagnose_observations, evaluate_runs, plan_feedback, write_qualified_protocol

    guide = inputs["guide"]
    write_observations(workspace, guide, inputs["cases"], inputs["annotations"], inputs["findings"], staged / "observe")
    write_report(staged / "diagnose", diagnose_observations(guide, staged / "observe/observations.json"))
    feedback = inputs.get("feedback")
    if "protocol" in inputs:
        qualified = staged / "qualify"
        write_qualified_protocol(inputs["protocol"], guide, inputs["cases"], inputs["reviews"], qualified)
        protocol = qualified / "protocol.json"
        write_report(staged / "plan", plan_feedback(workspace, protocol, feedback, guide))
        write_report(staged / "apply", apply_policy(workspace, protocol, feedback, guide, inputs["baseline"]))

    draft = None
    if proposal is not None:
        draft = compile_candidate(workspace, proposal, staged / "draft")
        if draft["guide_sha256"] != inputs_before["guide"]["sha256"]:
            raise ValueError("The proposal base differs from the round guide")
    if impact is not None:
        write_report(staged / "impact", rank_retests(impact["pool"], impact["revision"], impact["seed"],
                                                     impact["budget"], guide_path=guide,
                                                     feedback=feedback if impact["exclude_feedback_cases"] else None,
                                                     source_cases=inputs["cases"]))
    if evaluation is not None:
        report = evaluate_runs(*(evaluation[name] for name in EVALUATION_INPUTS))
        write_report(staged / "evaluate", report)
    disposition = None
    if decision is not None:
        disposition = export_review_decision(workspace, decision, staged / "decision", draft)
    if acceptance is not None:
        export_accepted(workspace, acceptance, staged / "publish")
        published = json.loads((staged / "publish/manifest.json").read_bytes())
        if published["previous_version"] != inputs_before["guide"]["sha256"]:
            raise ValueError("The acceptance base differs from the round guide")
        if draft is not None:
            if published["version"] != draft["candidate_guide_sha256"]:
                raise ValueError("The accepted guide differs from the round candidate")
            if published["revision_id"] != draft["revision_id"]:
                raise ValueError("The acceptance revision ID differs from the round proposal")
        guide = staged / "publish/guide.md"

    delivery = staged / "delivery"
    delivery.mkdir()
    (delivery / "guide.md").write_bytes(guide.read_bytes())

    pending = {"draft": "proposal_missing", "impact": "retest_inputs_missing",
               "evaluate": "evaluation_inputs_missing", "publish": "recorded_human_acceptance_missing"}
    stages = {}
    for name in ("observe", "diagnose", "qualify", "plan", "apply", "draft", "impact", "evaluate", "publish", "delivery"):
        directory = staged / name
        if directory.is_dir():
            stages[name] = {"status": "completed", "artifacts": [receipt(staged, path) for path in sorted(directory.iterdir())]}
        elif name in ("qualify", "plan", "apply"):
            stages[name] = {"status": "skipped", "reason": "diagnosis_mode"}
        else:
            stages[name] = {"status": "pending", "reason": pending[name]}
    if disposition is not None:
        stages["decision"] = {"status": "completed", "artifacts": [
            receipt(staged, path) for path in sorted((staged / "decision").iterdir())]}
        stages["publish"] = {"status": "not_published", "reason": disposition}
    return stages


def run_round(workspace, spec_path, output):
    workspace, output = workspace.resolve(), output.resolve()
    if not workspace.is_dir():
        raise ValueError(f"Workspace is not a directory: {workspace}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    spec_raw = spec_path.read_bytes()
    spec = json.loads(spec_raw)
    if not isinstance(spec, dict):
        raise ValueError("Round spec must be a JSON object")
    names = REQUIRED_INPUTS
    if not diagnosis_only(spec):
        names += POLICY_INPUTS
    elif "feedback" in spec:
        names += ("feedback",)
    inputs = {name: resolve_input(workspace, spec, name) for name in names}
    files = dict(inputs)
    evaluation = None
    if "evaluation" in spec:
        if not isinstance(spec["evaluation"], dict):
            raise ValueError("Evaluation spec must be a JSON object")
        evaluation = {name: resolve_input(workspace, spec["evaluation"], name) for name in EVALUATION_INPUTS}
        files.update({f"evaluation.{name}": evaluation[name] for name in ("cohort", "runs")})
        compiled = evaluation["compiled_directory"].relative_to(workspace)
        for name in ("report.json", *(f"{condition}.md" for condition in CONDITIONS)):
            files[f"evaluation.{name}"] = workspace_path(workspace, compiled / name)
    acceptance = None
    if "acceptance" in spec:
        acceptance = files["acceptance"] = resolve_input(workspace, spec, "acceptance")
    proposal = None
    if "proposal" in spec:
        proposal = files["proposal"] = resolve_input(workspace, spec, "proposal")
    decision = None
    if "decision" in spec:
        if proposal is None or acceptance is not None:
            raise ValueError("A reject or defer decision requires a proposal and cannot accompany acceptance")
        decision = files["decision"] = resolve_input(workspace, spec, "decision")
    impact = None
    if "impact" in spec:
        if not isinstance(spec["impact"], dict):
            raise ValueError("Impact spec must be a JSON object")
        impact_spec = spec["impact"]
        impact = {name: resolve_input(workspace, impact_spec, name) for name in ("pool", "revision")}
        files.update({f"impact.{name}": path for name, path in impact.items()})
        impact.update({name: impact_spec[name] for name in ("seed", "budget")})
        exclude = impact_spec.get("exclude_feedback_cases", False)
        if type(exclude) is not bool:
            raise ValueError("exclude_feedback_cases must be true or false")
        if exclude and "feedback" not in inputs:
            raise ValueError("exclude_feedback_cases requires feedback input")
        impact["exclude_feedback_cases"] = exclude

    inputs_before = {name: receipt(workspace, path) for name, path in files.items()}
    with TemporaryDirectory(prefix="haiscope-", dir=output.parent) as directory:
        staged = Path(directory) / "result"
        staged.mkdir()
        stages = process_stages(workspace, staged, inputs, evaluation, acceptance, inputs_before,
                                proposal=proposal, impact=impact, decision=decision)
        for name, path in files.items():
            if receipt(workspace, path) != inputs_before[name]:
                raise ValueError(f"Round input changed during processing: {name}")
        manifest = {"scope": "offline_guideline_round", "guide_state": "base_guide" if acceptance is None else "accepted_revision",
                    "spec_sha256": digest(spec_raw),
                    "inputs": inputs_before, "stages": stages}
        (staged / "manifest.json").write_bytes(encode(manifest))
        commit_artifact(staged, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "spec", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        run_round(args.workspace, args.spec, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")
    print(f"HAIscope round: {args.output.resolve()}")


if __name__ == "__main__":
    main()
