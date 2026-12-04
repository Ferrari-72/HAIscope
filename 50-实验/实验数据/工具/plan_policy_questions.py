"""Plan the fewest worst-case questions on a replay's known decision table."""

import argparse
from collections import defaultdict
from functools import cache
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_policy_feedback import DEFER_RULE, replay, source_hashes


MAX_EXACT_BEHAVIORS = 12


def question_options(known, selected):
    row = next(row for row in known if row["id"] == selected)
    predictions = row["predictions"]
    decisions = dict.fromkeys(decision for decision in predictions.values() if decision is not None)
    options = []
    for decision in decisions:
        retains = [policy for policy, predicted in predictions.items() if predicted in (None, decision)]
        if decision == DEFER_RULE:
            options.append({"kind": DEFER_RULE, "retains": retains})
        else:
            options.append({"kind": "choose", "label": decision, "retains": retains})
    options.extend(({"kind": "unresolved"}, {"kind": "reject_options"}))
    return options


def plan(state):
    policies = state["remaining_candidates"]
    known = [row for row in state["unreviewed_pool"]
             if row["status"] in ("choice_candidate", "same_prediction")]
    unknown_states = {"qualification_or_competition_unresolved", "function_unresolved",
                      "scope_unresolved", "no_label_prediction"}
    unknown_ids = [row["id"] for row in state["unreviewed_pool"] if row["status"] in unknown_states]

    groups = defaultdict(list)
    for policy in policies:
        signature = tuple(row["predictions"][policy] for row in known)
        groups[signature].append(policy)
    summary = {"remaining_candidates": policies, "equivalent_on_answerable_cases": list(groups.values()),
               "not_answerable_case_ids": unknown_ids, "greedy_next_question": state["next_choice_id"]}
    if state["outcome"] == "reconsider_candidates":
        return {**summary, "status": "reconsider_candidates", "next_question": None, "worst_case_questions": None}
    if len(groups) < 2:
        return {**summary, "status": "no_distinction_on_answerable_cases", "next_question": None,
                "worst_case_questions": 0}
    if len(groups) > MAX_EXACT_BEHAVIORS:
        selected = state["next_choice_id"]
        return {**summary, "status": "greedy_fallback", "next_question": selected,
                "next_question_options": question_options(known, selected),
                "worst_case_questions": None}

    # Rules without a prediction survive all offered answers.
    partitions = []
    for column, row in enumerate(known):
        answers = defaultdict(int)
        for index, signature in enumerate(groups):
            answers[signature[column]] |= 1 << index
        undecided = answers.pop(None, 0)
        if len(answers) > 1:
            partitions.append((row["id"], tuple(answers.values()), undecided))

    @cache
    def solve(remaining):
        options = []
        for case_id, masks, undecided in partitions:
            branches = [(mask | undecided) & remaining for mask in masks if mask & remaining]
            if len(branches) < 2:
                continue
            solutions = [solve(branch) for branch in branches]
            survivors = max(outcome[0] for outcome in solutions)
            worst = 1 + max(outcome[1] for outcome in solutions)
            options.append((survivors, worst, max(branch.bit_count() for branch in branches), case_id))
        if not options:
            return remaining.bit_count(), 0, None
        survivors, worst, _, case_id = min(options)
        return survivors, worst, case_id

    full = (1 << len(groups)) - 1
    survivors, minimum, selected = solve(full)
    if survivors > 1:
        return {**summary, "status": "partial_scope_on_answerable_cases", "next_question": selected,
                "next_question_options": question_options(known, selected), "worst_case_questions": None}
    return {**summary, "status": "exact_on_answerable_cases", "next_question": selected,
            "next_question_options": question_options(known, selected),
            "worst_case_questions": minimum}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("protocol", "feedback", "guide", "workspace", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        protocol, feedback = read(args.protocol), read(args.feedback)
        guide = args.guide.read_text(encoding="utf-8-sig")
        if not protocol["guide_clauses"] or any(not span.strip() or span not in guide for span in protocol["guide_clauses"]):
            raise ValueError("The boundary clauses do not match the guide")
        sources = source_hashes(feedback, args.workspace.resolve())
        result = plan(replay(protocol, feedback))
        result["input_sha256"] = {name: digest(getattr(args, name).read_bytes())
                                  for name in ("protocol", "feedback", "guide")}
        result["input_sha256"]["human_sources"] = sources
        with args.output.open("xb") as output:
            output.write(encode(result))
    except (OSError, TypeError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
