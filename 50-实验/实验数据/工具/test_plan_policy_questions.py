from pathlib import Path
import unittest

from plan_policy_questions import plan
from replay_policy_feedback import DEFER_RULE, question, read, replay, source_hashes


def make_state(policies, rows):
    eligible = [row for row in rows if row["status"] == "choice_candidate"]
    greedy = min(eligible, key=lambda r: (-r["worst_case_eliminated"], r["id"]), default=None)
    return {"outcome": "eligible_choice_available" if greedy else "no_separating_choice_in_pool",
            "next_choice_id": greedy["id"] if greedy else None,
            "remaining_candidates": policies, "unreviewed_pool": rows}


class QuestionPlannerTests(unittest.TestCase):
    def test_global_plan_beats_one_step_greedy_for_a_complete_table(self):
        masks = (17, 59, 16, 30, 2, 20)
        policies = [str(i) for i in range(6)]
        matrix = {str(i): {p: int(bool(mask & (1 << int(p)))) for p in policies}
                  for i, mask in enumerate(masks)}

        def walk(truth, use_exact):
            left = policies[:]
            queries = 0
            while len(left) > 1:
                state = make_state(left, [question(i, {p: row[p] for p in left}, None)
                                          for i, row in matrix.items()])
                pick = (plan(state)["next_question"] if use_exact else state["next_choice_id"])
                self.assertIsNotNone(pick)
                left = [p for p in left if matrix[pick][p] == matrix[pick][truth]]
                queries += 1
            self.assertEqual(left, [truth])
            return queries

        self.assertEqual(max(walk(p, False) for p in policies), 4)
        self.assertEqual(max(walk(p, True) for p in policies), 3)

    def test_undecidable_boundary_is_not_merged_into_confirmed_scope(self):
        policies = ["defer", "choose"]
        confirmed = question("action", {p: "A" for p in policies}, None)
        unknown = question("tie", {}, "function_unresolved")
        result = plan(make_state(policies, [confirmed, unknown]))
        self.assertEqual(result["equivalent_on_answerable_cases"], [policies])
        self.assertEqual(result["not_answerable_case_ids"], ["tie"])
        self.assertIsNone(result["next_question"])
        self.assertEqual(result["worst_case_questions"], 0)
        resolved = question("tie", {"defer": "defer_rule", "choose": "B"}, None)
        result = plan(make_state(policies, [confirmed, resolved]))
        self.assertEqual(result["next_question"], "tie")
        self.assertEqual(result["worst_case_questions"], 1)
        self.assertEqual([option["kind"] for option in result["next_question_options"]],
                         [DEFER_RULE, "choose", "unresolved", "reject_options"])

    def test_conflict_does_not_offer_another_question(self):
        state = make_state(["a", "b"], [question("1", {"a": "A", "b": "B"}, None)])
        state["outcome"] = "reconsider_candidates"
        self.assertIsNone(plan(state)["next_question"])

    def test_partial_predictions_can_reduce_disagreement_without_eliminating_unknown(self):
        predictions = {"pick-a": "A", "unknown": None, "pick-b": "B"}
        row = question("boundary", predictions, None)
        self.assertEqual(row["status"], "choice_candidate")
        self.assertEqual(row["worst_case_eliminated"], 1)
        result = plan(make_state(list(predictions), [row]))
        self.assertEqual(result["next_question"], "boundary")
        self.assertEqual(result["status"], "partial_scope_on_answerable_cases")
        self.assertIsNone(result["worst_case_questions"])
        self.assertEqual(result["next_question_options"][:2], [
            {"kind": "choose", "label": "A", "retains": ["pick-a", "unknown"]},
            {"kind": "choose", "label": "B", "retains": ["unknown", "pick-b"]},
        ])
        protocol = {"categories": ["A", "B"],
                    "policies": [{"id": key, "decisions": {"action": decision, "explanation": None, "balanced": None}}
                                 for key, decision in predictions.items()],
                    "cases": [{"id": "boundary", "qualifications": {"A": "yes", "B": "yes"},
                               "third_competitor": "no", "function": "action"}]}
        feedback = [{"case_id": "boundary", "kind": "choose", "label": "B", "accepted_both_categories": True}]
        self.assertEqual(replay(protocol, feedback)["remaining_candidates"], ["unknown", "pick-b"])

    def test_partial_predictions_can_lead_to_exact_identification_with_other_cases(self):
        policies = ["p", "q", "r"]
        rows = [question("one", dict(zip(policies, ("A", "B", None))), None),
                question("two", dict(zip(policies, ("A", None, "B"))), None),
                question("three", dict(zip(policies, (None, "A", "B"))), None)]
        result = plan(make_state(policies, rows))
        self.assertEqual(result["status"], "exact_on_answerable_cases")
        self.assertEqual(result["worst_case_questions"], 2)

    def test_replay_real_feedback_without_manufacturing_a_tie_judgment(self):
        archive = Path(__file__).resolve().parents[1] / "SocialTC-边界反馈回放-v1"
        protocol = read(archive / "protocol.json")
        feedback = read(archive / "historical-feedback.json")
        self.assertEqual(len(source_hashes(feedback, archive.parents[2])), 2)
        for n, expected_id in enumerate(("1173", "FDA-food-storage", None)):
            cold_start = plan(replay(protocol, feedback[:n]))
            self.assertEqual(cold_start["next_question"], expected_id)
            self.assertEqual(cold_start["worst_case_questions"], 2 - n)

        primary = next(row for row in protocol["policies"] if row["id"] == "primary_function")
        primary["decisions"]["balanced"] = DEFER_RULE
        case = {"id": "CFS-190_02", "qualifications": dict.fromkeys(protocol["categories"], "yes"),
                "third_competitor": "no", "function": "unknown"}
        protocol["cases"].append(case)
        unknown = plan(replay(protocol, feedback))
        self.assertIn(case["id"], unknown["not_answerable_case_ids"])
        self.assertIsNone(unknown["next_question"])
        case["function"] = "balanced"  # Conditional check, separate from the archived human observations.
        balanced = plan(replay(protocol, feedback))
        self.assertEqual(balanced["next_question"], case["id"])
        self.assertEqual(balanced["worst_case_questions"], 1)
