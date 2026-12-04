"""Package currently usable guides and reproducible pending revision decisions."""

import argparse
from difflib import unified_diff
import json
from pathlib import Path

from compile_guide_revision import require_text, workspace_path
from paired_retest import verify_execution_configs
from prepare_impact_development import REVISION
from replay_diagnostic_selection import digest, encode, read
from replay_impact_reviews import replay, review_prefix
from replay_revision_workflow import decide, policy_replay, regression_replay
from review_prospective_reasons import score as score_reasons
from reproduce_haiscope import DATA, SOCIAL_GUIDE, TOXIC_GUIDE


DEVELOPMENT_DECISIONS = {
    "policy_boundary_unresolved", "hold_for_regression_review",
    "verification_required", "reconsider_candidates",
}


def delivery_status(decisions):
    if not decisions or not set(decisions) <= DEVELOPMENT_DECISIONS:
        raise ValueError("Expected recorded development decisions")
    return "base_guide"


def attribution_decision(earlier, later):
    prior = {model: details["regressed_ids"] for model, details in earlier["models"].items()
             if details["regressed_ids"]}
    return {
        "revision_id": "toxcn-attribution-v1",
        "decision": decide(remaining=None, regressions=[i for ids in prior.values() for i in ids]
                           + later["regressions"]),
        "prior_reason_regressions": prior,
        "prospective_reason_regressions": later["regressions"],
        "prospective_reason_fixes": later["fixes"],
        "reference": "blind_agent_reviews",
    }


def cross_model_decision(comparison, domain):
    rows = comparison["rows"]
    if not rows:
        raise ValueError("Expected paired model results")
    models = ("qwen35", "qwen25")
    regressions = {model: [] for model in models}
    fixes = {model: [] for model in models}
    for case_id, pair in rows.items():
        reference = pair[models[0]]["reference"]
        for model in models:
            row = pair[model]
            trace = review_prefix([case_id], lambda _: reference,
                                  {case_id: row["old"]}, {case_id: row["new"]},
                                  domain=domain)["trace"][0]
            if row != trace:
                raise ValueError(f"{case_id}: paired outcomes or references differ")
            if trace["outcome"] == "regressed":
                regressions[model].append(case_id)
            elif trace["outcome"] == "fixed":
                fixes[model].append(case_id)
    return {
        "decision": decide(remaining=None, regressions=any(regressions.values())),
        "regressed_ids_by_model": regressions,
        "fixed_ids_by_model": fixes,
        "case_count": len(rows),
    }


def export(workspace, output, *, include_reason_review=False, include_cross_model_review=False):
    social = policy_replay(workspace)
    historical = regression_replay(workspace)
    trial = workspace / DATA / "ToxiCN-impact-prospective-shared-v1"
    queues = replay(workspace, trial)
    revision_spec = read(workspace / REVISION)
    guides = {
        "SocialTC": (SOCIAL_GUIDE, social["feedback"]["input_sha256"]["guide"], [
            {"decision": social["decision"], "remaining_candidates": social["feedback"]["remaining_candidates"],
             "feedback_count": social["feedback"]["applied_feedback_count"]},
        ]),
        "ToxiCN": (TOXIC_GUIDE, revision_spec["guide_sha256"], [
            {"decision": historical["decision"], "regressions": historical["regressions"]},
            *({"decision": row["decision"], "queue": method, "revealed_count": row["revealed_count"],
               "regression_ids": [event["id"] for event in row["trace"] if event["outcome"] == "regressed"]}
              for method, row in queues["queues"].items()),
        ]),
    }
    evidence_hashes = {"social_replay": digest(encode(social)),
                       "historical_replay": digest(encode(historical)),
                       "prospective_queues": digest(encode(queues))}
    if include_cross_model_review:
        social_trial = workspace / DATA / "SocialTC-strata-prospective-v1"
        cross_model = social_trial / "transfer-qwen25-v1/comparison.json"
        comparison = read(cross_model)
        frozen = read(social_trial / "freeze.json")
        if (frozen["base_guide_sha256"] != guides["SocialTC"][1]
                or digest((social_trial / "candidate-guide.md").read_bytes()) != frozen["candidate_sha256"]
                or set(comparison["rows"]) != set(frozen["case_ids"])):
            raise ValueError("SocialTC cross-model review differs from the frozen revision")
        for name, expected in comparison["input_sha256"].items():
            if digest(workspace_path(social_trial, name).read_bytes()) != expected:
                raise ValueError(f"SocialTC cross-model input differs: {name}")
        decision = cross_model_decision(comparison, frozen["label_domain"])
        decision.update(
            revision_id="socialtc-qa-boundary-v2",
            reference="published_majority_votes_development_cohort",
            candidate_sha256=frozen["candidate_sha256"],
            report_path=cross_model.relative_to(workspace).as_posix(),
        )
        guides["SocialTC"][2].append(decision)
        evidence_hashes["social_cross_model"] = digest(cross_model.read_bytes())
    if include_reason_review:
        prior = trial / "reason-impact-full-pool-v1.json"
        current_trial = workspace / DATA / "ToxiCN-attribution-prospective-scope-v1"
        current = current_trial / "reason-review-report.json"
        submitted = [current_trial / f"{name}-reason-ratings.json" for name in ("blind_a", "blind_b")]
        later = score_reasons(workspace, current_trial, submitted)
        if encode(later) != current.read_bytes():
            raise ValueError("Prospective reason review differs from replay")
        decision = attribution_decision(read(prior), later)
        decision["report_paths"] = [path.relative_to(workspace).as_posix() for path in (prior, current)]
        guides["ToxiCN"][2].append(decision)
        evidence_hashes.update(reason_full_pool=digest(prior.read_bytes()),
                               reason_prospective=digest(current.read_bytes()))
    artifacts, manifest = {}, {}
    for task, (path, expected_hash, decisions) in guides.items():
        raw = (workspace / path).read_bytes()
        if digest(raw) != expected_hash:
            raise ValueError(f"{task} guide differs from the evaluated revision inputs")
        name = task + ".md"
        artifacts[name] = raw
        manifest[task] = {
            "status": delivery_status([item["decision"] for item in decisions]),
            "filename": name, "guide_sha256": expected_hash,
            "version": "sha256:" + expected_hash, "source": path.as_posix(),
            "adopted_revisions": [], "pending_decisions": decisions,
        }
    output.mkdir()
    for name, raw in artifacts.items():
        with (output / name).open("xb") as file:
            file.write(raw)
    with (output / "manifest.json").open("xb") as file:
        file.write(encode({
            "scope": "development_review_delivery",
            "guides": manifest,
            "evidence_sha256": evidence_hashes,
        }))


def read_acceptance(workspace, acceptance_path, roles, *, allowed=("accept",)):
    acceptance_bytes = acceptance_path.read_bytes()
    acceptance = json.loads(acceptance_bytes)
    if acceptance["decision"] not in allowed or acceptance["reviewer_kind"] != "human":
        if allowed == ("accept",):
            raise ValueError("A recorded human acceptance is required")
        raise ValueError("A recorded human reject or defer decision is required")
    for field in ("revision_id", "reviewer_id", "reason"):
        require_text(acceptance[field], field)
    documents = {}
    for role in roles:
        reference = acceptance[role]
        raw = workspace_path(workspace, reference["path"]).read_bytes()
        if not raw or digest(raw) != reference["sha256"]:
            raise ValueError(f"{role} differs from the acceptance record")
        documents[role] = raw
    return acceptance_bytes, acceptance, documents


def verify_guide_review(record, documents):
    try:
        review = json.loads(documents["evidence"])
    except (ValueError, RecursionError):
        review = None
    if isinstance(review, dict) and review.get("status") == "version_bound_retest_review":
        for role in ("base", "candidate"):
            reviewed = review.get(role)
            if not isinstance(reviewed, dict) or reviewed.get("sha256") != record[role]["sha256"]:
                raise ValueError(f"Retest evidence does not match the accepted {role} guide")


def export_accepted(workspace, acceptance_path, output):
    """Package the exact document referenced by a recorded human decision."""
    acceptance_bytes, acceptance, documents = read_acceptance(
        workspace, acceptance_path, ("base", "candidate", "evidence"))
    verify_guide_review(acceptance, documents)
    base, candidate = (documents[role].decode("utf-8-sig") for role in ("base", "candidate"))
    if not base.strip() or not candidate.strip() or base == candidate:
        raise ValueError("An accepted revision must change a nonempty guide")
    diff = "\n".join(unified_diff(base.splitlines(), candidate.splitlines(),
                                  fromfile="previous-guide.md", tofile="guide.md", lineterm=""))
    manifest = {
        "scope": "recorded_human_acceptance",
        "revision_id": acceptance["revision_id"],
        "guide": "guide.md",
        "version": acceptance["candidate"]["sha256"],
        "previous_version": acceptance["base"]["sha256"],
        "acceptance_sha256": digest(acceptance_bytes),
        "evidence_sha256": acceptance["evidence"]["sha256"],
        "change_log": "changes.diff",
    }
    payloads = {
        "guide.md": documents["candidate"],
        "previous-guide.md": documents["base"],
        "changes.diff": (diff + "\n").encode("utf-8"),
        "acceptance.json": acceptance_bytes,
        "manifest.json": encode(manifest),
    }
    write_acceptance_package(output, payloads)


def export_review_decision(workspace, path, output, draft):
    raw, record, documents = read_acceptance(workspace, path, ("base", "candidate", "evidence"),
                                            allowed=("reject", "defer"))
    verify_guide_review(record, documents)
    if (record["base"]["sha256"] != draft["guide_sha256"]
            or record["candidate"]["sha256"] != draft["candidate_guide_sha256"]
            or record["revision_id"] != draft["revision_id"]):
        raise ValueError("The review decision does not match the round proposal")
    manifest = {"decision": record["decision"], "revision_id": record["revision_id"],
                "decision_sha256": digest(raw), "current_guide_sha256": record["base"]["sha256"],
                "candidate_guide_sha256": record["candidate"]["sha256"], "evidence_sha256": record["evidence"]["sha256"]}
    write_acceptance_package(output, {"decision.json": raw, "manifest.json": encode(manifest)})
    return record["decision"]


def export_accepted_execution(workspace, acceptance_path, output):
    """Package an accepted execution config and its unchanged guide."""
    acceptance_bytes, acceptance, documents = read_acceptance(
        workspace, acceptance_path, ("guide", "base", "candidate", "evidence"))
    review = json.loads(documents["evidence"])
    if not isinstance(review, dict) or review.get("status") != "version_bound_retest_review":
        raise ValueError("Execution acceptance requires a version-bound retest review")
    hashes = review.get("execution_config_sha256")
    if not isinstance(hashes, dict):
        raise ValueError("Execution acceptance requires a review of both execution configs")
    guide_hash = acceptance["guide"]["sha256"]
    for role in ("base", "candidate"):
        reviewed_guide = review.get(role)
        if not isinstance(reviewed_guide, dict) or reviewed_guide.get("sha256") != guide_hash:
            raise ValueError("Retest evidence does not match the unchanged guide")
        if hashes.get(role) != acceptance[role]["sha256"]:
            raise ValueError(f"Retest evidence does not match the accepted {role} config")
    verify_execution_configs(documents["base"], documents["candidate"])
    require_text(documents["guide"].decode("utf-8-sig"), "Guide")
    manifest = {"scope": "recorded_human_execution_acceptance", "revision_id": acceptance["revision_id"],
                "guide": "guide.md", "guide_sha256": guide_hash, "execution_config": "annotation-config.json",
                "execution_config_sha256": hashes["candidate"], "previous_execution_config_sha256": hashes["base"],
                "acceptance_sha256": digest(acceptance_bytes), "evidence_sha256": acceptance["evidence"]["sha256"]}
    write_acceptance_package(output, {"guide.md": documents["guide"], "annotation-config.json": documents["candidate"],
                                     "previous-annotation-config.json": documents["base"],
                                     "retest-review.json": documents["evidence"], "acceptance.json": acceptance_bytes,
                                     "manifest.json": encode(manifest)})


def write_acceptance_package(output, payloads):
    output.mkdir()
    for name, raw in payloads.items():
        with (output / name).open("xb") as file:
            file.write(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--acceptance", type=Path, help="record for the exact accepted candidate")
    parser.add_argument("--include-reason-review", action="store_true")
    parser.add_argument("--include-cross-model-review", action="store_true")
    args = parser.parse_args()
    if args.acceptance is None:
        export(args.workspace.resolve(), args.output.resolve(), include_reason_review=args.include_reason_review,
               include_cross_model_review=args.include_cross_model_review)
    else:
        if args.include_reason_review or args.include_cross_model_review:
            parser.error("Use review flags with the development delivery")
        export_accepted(args.workspace.resolve(), args.acceptance.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
