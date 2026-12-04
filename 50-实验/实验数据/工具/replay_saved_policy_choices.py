"""Replay recorded human choices by revealing only the next selected answer."""

import argparse
from pathlib import Path

from plan_policy_questions import plan
from replay_diagnostic_selection import digest, encode, read
from replay_policy_feedback import DEFER_RULE, index, replay, source_hashes


def reveal_choices(protocol, lookup, *, max_questions, holdout_ids=()):
    if type(max_questions) is not int or max_questions < 0:
        raise ValueError("The question budget must be a nonnegative integer")
    holdout = set(holdout_ids)
    known = index(protocol["cases"], "cases")
    if not holdout <= known.keys():
        raise ValueError("Every held-out ID must occur in the protocol")
    selection_protocol = {**protocol, "cases": [case for case in protocol["cases"] if case["id"] not in holdout]}
    accepted, questions = [], []
    while True:
        state = replay(selection_protocol, accepted)
        next_plan = plan(state)
        case_id = next_plan["next_question"]
        if case_id is None:
            stop = next_plan["status"]
            break
        if len(questions) == max_questions:
            stop = "question_budget_exhausted"
            break

        question = {"case_id": case_id, "candidates_before": next_plan["remaining_candidates"],
                    "options": next_plan["next_question_options"]}
        questions.append(question)
        answer = lookup(case_id)
        question["revealed_answer"] = answer
        if answer is None:
            stop = "missing_saved_answer"
            break
        if answer["case_id"] != case_id:
            raise ValueError("The saved answer is for a different question")
        if answer["kind"] in ("choose", DEFER_RULE) and answer.get("accepted_both_categories") is not True:
            stop = "saved_answer_missing_policy_premise"
            break
        accepted.append(answer)

    by_case = {row["case_id"]: row for row in state["feedback_trace"]}
    for question in questions:
        event = by_case.get(question["case_id"])
        question["applied_as_feedback"] = event is not None
        if event is not None:
            question["eliminated"] = event["eliminated"]
            question["candidates_after"] = event["remaining"]

    return {"max_questions": max_questions, "held_out_case_ids": sorted(holdout),
            "revealed_count": sum(row["revealed_answer"] is not None for row in questions),
            "applied_feedback_count": len(accepted), "questions": questions, "stop_reason": stop,
            "remaining_candidates": next_plan["remaining_candidates"], "next_question": next_plan["next_question"],
            "unresolved_candidate_case_ids": next_plan["not_answerable_case_ids"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "answers", "guide", "workspace", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--max-questions", type=int, required=True)
    parser.add_argument("--holdout", nargs="*", default=[])
    args = parser.parse_args()
    try:
        protocol, answers = read(args.protocol), read(args.answers)
        guide = args.guide.read_text(encoding="utf-8-sig")
        if not protocol["guide_clauses"] or any(not clause.strip() or clause not in guide for clause in protocol["guide_clauses"]):
            raise ValueError("The protocol clauses do not match the supplied guide")
        bank = {answer["case_id"]: answer for answer in answers}
        if len(bank) != len(answers):
            raise ValueError("Duplicate IDs in the answer file")
        result = reveal_choices(protocol, bank.get, max_questions=args.max_questions, holdout_ids=args.holdout)
        revealed = [row["revealed_answer"] for row in result["questions"] if row["revealed_answer"] is not None]
        result["input_sha256"] = {name: digest(getattr(args, name).read_bytes()) for name in ("protocol", "answers", "guide")}
        result["input_sha256"]["revealed_sources"] = source_hashes(revealed, args.workspace.resolve())
        with args.output.open("xb") as handle:
            handle.write(encode(result))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
