"""Run HAIscope's offline workflow from diagnosis through guide delivery."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
from annotate_local_batch import freeze as freeze_local_annotations, run_batch as run_local_annotations
from compile_guide_edits import compile_candidate
from compile_guide_revision import require_text
from export_revision_review import export, export_accepted, export_accepted_execution
from haiscope_round import rank_retests, run_round
from paired_retest import freeze_pair, prepare_references, run_pair
from plan_policy_questions import plan
from prepare_diagnostic_observations import write_observations
from replay_diagnostic_selection import digest, encode
from replay_haiscope_workflow import replay
from replay_policy_feedback import DEFER_RULE, replay as replay_policy, source_hashes
from revision_diagnosis import ROUTING_FIELDS, correction_route, diagnose
from scope_consensus import merge_reviews
from score_feedback_comparison import CONDITIONS, evaluate
from score_paired_retest import evaluate as evaluate_retest
from triage_annotation_evidence import build_triage


DIAGNOSTIC_SIGNALS = ("unsupported_claim", "competing_rules", "reference_conflict")


def validate_clauses(clauses, guide, subject):
    if (not isinstance(clauses, list) or not clauses
            or any(not isinstance(clause, str) or not clause.strip() or clause not in guide for clause in clauses)):
        raise ValueError(f"{subject}: the clauses do not match the frozen guide")


def diagnose_observations(guide_path, observations_path):
    guide_raw, observations_raw = guide_path.read_bytes(), observations_path.read_bytes()
    guide, observations = guide_raw.decode("utf-8-sig"), json.loads(observations_raw)
    if not isinstance(observations, list):
        raise ValueError("Observations must be a list of case records")
    cases, patterns, seen = [], {}, set()
    for row in observations:
        case_id = row["id"]
        require_text(case_id, "Observation ID")
        if case_id in seen:
            raise ValueError(f"{case_id}: duplicate observation ID")
        seen.add(case_id)
        for field in ("task", "reviewer", "evidence"):
            require_text(row[field], f"{case_id}: {field}")
        clauses = row["guide_clauses"]
        validate_clauses(clauses, guide, case_id)
        signals = {name: row[name] for name in DIAGNOSTIC_SIGNALS}
        routing = {name: row[name] for name in ROUTING_FIELDS if name in row}
        route = {}
        try:
            diagnoses = diagnose(**signals)
            if routing:
                route["correction_route"] = correction_route(**signals, **routing)
                diagnoses = diagnose(**{**signals,
                    "unsupported_claim": True if routing.get("execution_mismatch") is True else signals["unsupported_claim"],
                    "competing_rules": True if routing.get("guide_resolution") == "missing" else signals["competing_rules"],
                })
                signals.update(routing)
        except ValueError as exc:
            raise ValueError(f"{case_id}: {exc}") from exc
        task = row["task"]
        cases.append({
            "id": case_id, "task": task, "guide_clauses": clauses, "reviewer": row["reviewer"],
            "evidence": row["evidence"], "signals": signals, "diagnoses": diagnoses,
            "unresolved_signals": [name for name, value in signals.items() if value is None],
            **route,
        })
        key = (task, frozenset(clauses), tuple(diagnoses), route.get("correction_route"))
        pattern = patterns.setdefault(key, {
            "task": task, "guide_clauses": list(dict.fromkeys(clauses)), "diagnoses": diagnoses, "case_ids": [], **route,
        })
        pattern["case_ids"].append(case_id)
    return {
        "scope": "structured_case_observations", "observations": cases,
        "repeated_patterns": [{**pattern, "count": len(pattern["case_ids"])}
                              for pattern in patterns.values() if len(pattern["case_ids"]) > 1],
        "input_sha256": {"guide": digest(guide_raw), "observations": digest(observations_raw)},
    }


def load_policy_inputs(workspace, protocol_path, feedback_path, guide_path):
    protocol_raw, feedback_raw, guide_raw = (path.read_bytes() for path in (protocol_path, feedback_path, guide_path))
    protocol, feedback = json.loads(protocol_raw), json.loads(feedback_raw)
    guide = guide_raw.decode("utf-8-sig")
    validate_clauses(protocol["guide_clauses"], guide, "Policy protocol")
    sources = source_hashes(feedback, workspace)
    state = replay_policy(protocol, feedback)
    return state, {"protocol": digest(protocol_raw), "feedback": digest(feedback_raw),
                   "guide": digest(guide_raw), "human_sources": sources}


def plan_feedback(workspace, protocol_path, feedback_path, guide_path):
    state, input_hashes = load_policy_inputs(workspace, protocol_path, feedback_path, guide_path)
    return {
        **plan(state),
        "guide_state": state["guide_state"], "gate_by_case": state["gate_by_case"],
        "feedback_trace": state["feedback_trace"], "input_sha256": input_hashes,
    }


def application_decision(gate, decisions, label, feedback_kind, outcome):
    if label is None:
        return "missing_baseline_label", None
    if gate != "applicable":
        return gate, None
    if outcome == "reconsider_candidates":
        return outcome, None
    if feedback_kind == "unresolved":
        return "feedback_unresolved", None
    if feedback_kind == DEFER_RULE:
        return DEFER_RULE, None
    votes = set(decisions.values())
    if None in votes:
        return "policy_scope_unresolved", None
    if len(votes) != 1:
        return "policy_disagreement", None
    agreed = next(iter(votes))
    if agreed == DEFER_RULE:
        return DEFER_RULE, None
    if agreed == label:
        return "same_label", None
    return "unanimous_policy", agreed


def apply_policy(workspace, protocol_path, feedback_path, guide_path, baseline_path):
    state, input_hashes = load_policy_inputs(workspace, protocol_path, feedback_path, guide_path)
    baseline_raw = baseline_path.read_bytes()
    baseline = json.loads(baseline_raw)
    if not isinstance(baseline, dict):
        raise ValueError("Baseline must map case IDs to label and reason records")
    gates, predictions = state["gate_by_case"], state["prediction_table"]
    active = state["remaining_candidates"]
    feedback = {entry["case_id"]: entry["kind"] for entry in state["feedback_trace"]}
    cases = {}
    for case_id, row in baseline.items():
        if case_id not in gates:
            raise ValueError(f"{case_id}: baseline case is missing from the protocol")
        if (not isinstance(row, dict) or not {"label", "reason"} <= row.keys()
                or any(row[key] is not None and not isinstance(row[key], str) for key in ("label", "reason"))):
            raise ValueError(f"{case_id}: baseline label and reason must each be text or null")
        gate = gates[case_id]
        decisions = {policy: predictions[case_id][policy] for policy in active} if case_id in predictions else {}
        decision, proposed = application_decision(gate, decisions, row["label"], feedback.get(case_id), state["outcome"])
        baseline_pair = {"label": row["label"], "reason": row["reason"]}
        cases[case_id] = {
            "baseline": baseline_pair, "gate": gate, "policy_decisions": decisions, "decision": decision,
            **(baseline_pair if proposed is None else {"label": proposed, "reason": None}),
            "action": "keep_baseline" if proposed is None else "provisional_label",
            "needs_reason_verification": proposed is not None,
        }
    return {
        "scope": "provisional_policy_application", "guide_state": state["guide_state"],
        "feedback_outcome": state["outcome"], "remaining_candidates": active,
        "feedback_trace": state["feedback_trace"], "cases": cases,
        "input_sha256": {**input_hashes, "baseline": digest(baseline_raw)},
    }


def evaluate_runs(compiled_directory, cohort_path, runs_path):
    compiled_raw = (compiled_directory / "report.json").read_bytes()
    compiled = json.loads(compiled_raw)
    for condition in CONDITIONS:
        prompt = (compiled_directory / f"{condition}.md").read_bytes()
        if digest(prompt) != compiled["prompt_sha256"][condition]:
            raise ValueError(f"{condition}: prompt differs from the compilation report")
    cohort_raw, runs_raw = cohort_path.read_bytes(), runs_path.read_bytes()
    result = evaluate(compiled, json.loads(cohort_raw), json.loads(runs_raw), digest(cohort_raw))
    result["compiled_report_sha256"] = digest(compiled_raw)
    result["runs_sha256"] = digest(runs_raw)
    return result


def write_qualified_protocol(protocol_path, guide_path, cases_path, reviews_path, output):
    sources = {name: path.read_bytes() for name, path in (
        ("protocol", protocol_path), ("guide", guide_path), ("cases", cases_path), ("reviews", reviews_path),
    )}
    hashes = {name: digest(raw) for name, raw in sources.items()}
    protocol = json.loads(sources["protocol"])
    validate_clauses(protocol["guide_clauses"], sources["guide"].decode("utf-8-sig"), "Policy protocol")
    merged, cases = merge_reviews(protocol, json.loads(sources["cases"]), json.loads(sources["reviews"]), hashes)
    replay_policy(merged, [])
    protocol_bytes = encode(merged)
    audit = {"input_sha256": hashes, "protocol_sha256": digest(protocol_bytes), "cases": cases}
    output.mkdir()
    (output / "protocol.json").write_bytes(protocol_bytes)
    (output / "audit.json").write_bytes(encode(audit))


def deliver(args, output):
    with TemporaryDirectory(prefix="haiscope-", dir=output.parent) as directory:
        staged = Path(directory) / "result"
        if args.command == "qualify":
            write_qualified_protocol(args.protocol, args.guide, args.cases, args.reviews, staged)
        elif args.command == "replay":
            workspace = args.workspace.resolve()
            staged.mkdir()
            replay(workspace, staged / "archived-workflow")
            export(workspace, staged / "guide-delivery", include_reason_review=True,
                   include_cross_model_review=True)
        else:
            package = export_accepted_execution if args.execution else export_accepted
            package(args.workspace.resolve(), args.acceptance.resolve(), staged)
        commit_artifact(staged, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    replay_command = commands.add_parser("replay", help="Replay archived cases and export complete guides")
    publish_command = commands.add_parser("publish", help="Package a candidate with a recorded human acceptance")
    for command in (replay_command, publish_command):
        command.add_argument("workspace", type=Path, help="Workspace containing the evidence and guides")
        command.add_argument("output", type=Path, help="New local output directory")
    publish_command.add_argument("--acceptance", type=Path, required=True, help="Human acceptance JSON file")
    publish_command.add_argument("--execution", action="store_true", help="Package an execution config and unchanged guide")
    observe_command = commands.add_parser("observe", help="Prepare structured observations and audit saved annotations")
    for name in ("workspace", "guide", "cases", "annotations", "findings", "output"):
        observe_command.add_argument(name, type=Path)
    diagnose_command = commands.add_parser("diagnose", help="Route structured observations and group repeated patterns")
    for name in ("guide", "observations", "output"):
        diagnose_command.add_argument(name, type=Path)
    qualify_command = commands.add_parser("qualify", help="Merge scope reviews into a policy protocol")
    for name in ("protocol", "guide", "cases", "reviews", "output"):
        qualify_command.add_argument(name, type=Path)
    plan_command = commands.add_parser("plan", help="Plan policy questions from a structured protocol and feedback")
    apply_command = commands.add_parser("apply", help="Apply a shared policy provisionally to saved baseline pairs")
    for command in (plan_command, apply_command):
        for name in ("workspace", "protocol", "feedback", "guide"):
            command.add_argument(name, type=Path)
    apply_command.add_argument("baseline", type=Path)
    for command in (plan_command, apply_command):
        command.add_argument("output", type=Path)
    evaluate_command = commands.add_parser("evaluate", help="Score matched A/B/C model labels on a frozen cohort")
    for name in ("compiled_directory", "cohort", "runs", "output"):
        evaluate_command.add_argument(name, type=Path)
    round_command = commands.add_parser("round", help="Run one offline round and return a complete guide")
    for name in ("workspace", "spec", "output"):
        round_command.add_argument(name, type=Path)
    draft_command = commands.add_parser("draft", help="Compile literal edits into a complete candidate guide")
    for name in ("workspace", "proposal", "output"):
        draft_command.add_argument(name, type=Path)
    suggest_command = commands.add_parser("suggest", help="Draft a guide edit from agreed policy feedback")
    for name in ("workspace", "protocol", "feedback", "guide", "output"):
        suggest_command.add_argument(name, type=Path)
    suggest_command.add_argument("--revision-id", required=True)
    suggest_command.add_argument("--scope-audit", type=Path, help="Derive impact retrieval queries from qualification evidence")
    execution_command = commands.add_parser("suggest-execution", help="Draft an execution check for a reviewed case")
    for name in ("diagnosis", "guide", "config"):
        execution_command.add_argument(name, type=Path)
    execution_command.add_argument("case_id")
    execution_command.add_argument("output", type=Path)
    impact_command = commands.add_parser("impact", help="Freeze equal-budget retest queues")
    for name in ("pool", "revision", "output"):
        impact_command.add_argument(name, type=Path)
    impact_command.add_argument("--seed", required=True)
    impact_command.add_argument("--budget", type=int, required=True)
    impact_command.add_argument("--exclude-feedback", type=Path, help="Exclude previously answered cases from ranking")
    annotation_freeze = commands.add_parser("annotate-freeze", help="Freeze raw cases and local-agent requests")
    for name in ("guide", "cases", "config", "output"):
        annotation_freeze.add_argument(name, type=Path)
    annotation_run = commands.add_parser("annotate-run", help="Run the frozen batch on configured loopback models")
    for name in ("bundle", "endpoints", "output"):
        annotation_run.add_argument(name, type=Path)
    annotation_run.add_argument("--timeout", type=float, default=120)
    start_command = commands.add_parser("start", help="Start an auditable review session from raw cases")
    for name in ("guide", "cases", "config", "endpoints", "output"):
        start_command.add_argument(name, type=Path)
    start_command.add_argument("--timeout", type=float, default=120)
    resume_command = commands.add_parser("resume", help="Continue a completed start session with review material")
    for name in ("workspace", "start_directory", "review_spec", "output"):
        resume_command.add_argument(name, type=Path)
    triage_command = commands.add_parser("triage", help="Queue verifiable annotation signals for review")
    for name in ("guide", "cases", "bundle", "output"):
        triage_command.add_argument(name, type=Path)
    protocol_command = commands.add_parser("propose-protocol", help="Prepare review hypotheses for a category pair")
    for name in ("triage", "guide"):
        protocol_command.add_argument(name, type=Path)
    for name in ("task", "first_category", "second_category"):
        protocol_command.add_argument(name)
    protocol_command.add_argument("output", type=Path)
    protocol_command.add_argument("--conditions", type=Path, help="JSON map of task-specific conditions")
    worksheet = commands.add_parser("prepare-qualification", help="Prepare a blank qualification packet for a reviewer")
    for name in ("protocol", "guide", "cases"):
        worksheet.add_argument(name, type=Path)
    worksheet.add_argument("reviewer_id")
    worksheet.add_argument("output", type=Path)
    worksheet.add_argument("--case-id", action="append", default=[])
    retest_freeze = commands.add_parser("retest-freeze", help="Bind an impact queue to old and new guides")
    for name in ("old_guide", "new_guide", "cases", "config", "ranking", "output"):
        retest_freeze.add_argument(name, type=Path)
    retest_freeze.add_argument("--method", required=True)
    retest_freeze.add_argument("--pool", type=Path)
    retest_freeze.add_argument("--criteria", type=Path, help="Freeze adoption criteria before the retest")
    retest_freeze.add_argument("--candidate-config", type=Path,
                              help="With the same guide on both sides, vary only execution_instruction")
    retest_run = commands.add_parser("retest-run", help="Run frozen old/new requests on loopback models")
    for name in ("frozen", "endpoints", "output"):
        retest_run.add_argument(name, type=Path)
    retest_run.add_argument("--timeout", type=float, default=120)
    retest_run.add_argument("--references", type=Path, help="Bind completed references before sending model requests")
    retest_references = commands.add_parser("retest-references", help="Prepare a blank reference worksheet from a frozen retest")
    retest_references.add_argument("frozen", type=Path)
    retest_references.add_argument("source")
    retest_references.add_argument("output", type=Path)
    retest_score = commands.add_parser("retest-score", help="Score verified pairs from separately supplied references")
    for name in ("frozen", "run", "references", "output"):
        retest_score.add_argument(name, type=Path)
    question = commands.add_parser("question", help="Freeze the next boundary question and its offered choices")
    feedback = commands.add_parser("feedback", help="Append a sourced human answer to a frozen question")
    feedback_reference = commands.add_parser("feedback-reference", help="Read one frozen question's existing reference label")
    for command in (question, feedback, feedback_reference):
        for name in ("workspace", "protocol", "feedback", "guide", "cases"):
            command.add_argument(name, type=Path)
    for command in (feedback, feedback_reference):
        for name in ("packet", "answer"):
            command.add_argument(name, type=Path)
    for command in (question, feedback, feedback_reference):
        command.add_argument("output", type=Path)
    review_retest = commands.add_parser("review-retest", help="Bind retest evidence to the exact candidate guide")
    for name in ("workspace", "old_guide", "new_guide", "frozen", "run", "references", "output"):
        review_retest.add_argument(name, type=Path)
    review_retest.add_argument("--reason-review", type=Path, help="Sourced judgments for paired reasons")
    review_retest.add_argument("--criteria", type=Path, help="Evaluate operator-supplied adoption criteria")
    args = parser.parse_args()

    try:
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        if args.command == "diagnose":
            report = diagnose_observations(args.guide, args.observations)
        elif args.command == "plan":
            report = plan_feedback(args.workspace.resolve(), args.protocol, args.feedback, args.guide)
        elif args.command == "apply":
            report = apply_policy(args.workspace.resolve(), args.protocol, args.feedback, args.guide, args.baseline)
        elif args.command == "evaluate":
            report = evaluate_runs(args.compiled_directory, args.cohort, args.runs)
        elif args.command == "round":
            run_round(args.workspace, args.spec, output)
            report = None
        elif args.command == "draft":
            compile_candidate(args.workspace, args.proposal, output)
            report = None
        elif args.command == "suggest":
            from suggest_guide_edit import suggest

            report = suggest(args.workspace, args.protocol, args.feedback, args.guide, args.revision_id,
                             scope_audit=args.scope_audit)
        elif args.command == "suggest-execution":
            from suggest_execution import suggest_execution

            report = suggest_execution(args.diagnosis, args.guide, args.config, args.case_id)
        elif args.command == "impact":
            report = rank_retests(args.pool, args.revision, args.seed, args.budget, feedback=args.exclude_feedback)
        elif args.command == "annotate-freeze":
            freeze_local_annotations(args.guide, args.cases, args.config, output)
            report = None
        elif args.command == "annotate-run":
            run_local_annotations(args.bundle, args.endpoints, output, timeout=args.timeout)
            report = None
        elif args.command == "start":
            from start_haiscope_session import start_session

            start_session(args.guide, args.cases, args.config, args.endpoints, output, timeout=args.timeout)
            report = None
        elif args.command == "resume":
            from resume_haiscope_session import resume_session

            resume_session(args.workspace, args.start_directory, args.review_spec, output)
            report = None
        elif args.command == "triage":
            report = build_triage(args.guide, args.cases, args.bundle)
        elif args.command == "propose-protocol":
            from propose_policy_protocol import propose_protocol

            report = propose_protocol(args.triage, args.guide, args.task, args.first_category, args.second_category,
                                      conditions_path=args.conditions)
        elif args.command == "prepare-qualification":
            from prepare_qualification import prepare_qualification

            report = prepare_qualification(args.protocol, args.guide, args.cases, args.reviewer_id,
                                           args.case_id)
        elif args.command == "retest-freeze":
            freeze_pair(args.old_guide, args.new_guide, args.cases, args.config, args.ranking, args.method, output,
                        pool=args.pool, candidate_config=args.candidate_config, criteria=args.criteria)
            report = None
        elif args.command == "retest-run":
            run_pair(args.frozen, args.endpoints, output, timeout=args.timeout, references=args.references)
            report = None
        elif args.command == "retest-score":
            report = evaluate_retest(args.frozen, args.run, args.references)
        elif args.command == "retest-references":
            report = prepare_references(args.frozen, args.source)
        elif args.command == "question":
            from record_boundary_feedback import prepare_question

            prepare_question(args.workspace, args.protocol, args.feedback, args.guide, args.cases, output)
            report = None
        elif args.command in ("feedback", "feedback-reference"):
            from record_boundary_feedback import append_feedback

            append_feedback(args.workspace, args.protocol, args.feedback, args.guide, args.cases,
                            args.packet, args.answer, output, from_reference=args.command == "feedback-reference")
            report = None
        elif args.command == "review-retest":
            from prepare_retest_review import prepare_review

            report = prepare_review(args.workspace, args.old_guide, args.new_guide, args.frozen,
                                    args.run, args.references, reason_review=args.reason_review, criteria=args.criteria)
        elif args.command == "observe":
            write_observations(args.workspace.resolve(), args.guide, args.cases, args.annotations, args.findings, output)
            report = None
        else:
            deliver(args, output)
            report = None
        if report is not None:
            payload = encode(report)
            with output.open("xb") as file:
                file.write(payload)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")
    print(f"HAIscope {args.command}: {output}")


if __name__ == "__main__":
    main()
