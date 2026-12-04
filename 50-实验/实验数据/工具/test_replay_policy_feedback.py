import unittest

from replay_policy_feedback import DEFER_RULE, replay


def case(case_id, function, qualifications=None, competitor="no"):
    return {"id": case_id, "qualifications": qualifications or {"A": "yes", "B": "yes"},
            "third_competitor": competitor, "function": function}


def policy(policy_id, action, explanation, balanced):
    return {"id": policy_id, "decisions": {"action": action, "explanation": explanation, "balanced": balanced}}


def choice(case_id, label, accepted=True):
    return {"case_id": case_id, "kind": "choose", "label": label, "accepted_both_categories": accepted}


class FeedbackReplayTests(unittest.TestCase):
    def setUp(self):
        self.protocol = {"categories": ["A", "B"], "policies": [
            policy("only_a", "A", "A", "A"), policy("only_b", "B", "B", "B"),
            policy("by_function", "A", "B", None), policy("by_function_tie_b", "A", "B", "B"),
        ], "cases": [
            case("1", "explanation"), case("2", "action"),
            case("3", "action", {"A": "yes", "B": "unknown"}),
            case("4", "explanation", competitor="yes"), case("5", "balanced"),
        ]}

    def test_two_choices_reduce_the_set_without_resolving_the_tie(self):
        outcome = replay(self.protocol, [choice("1", "B"), choice("2", "A")])
        self.assertEqual(outcome["remaining_candidates"], ["by_function", "by_function_tie_b"])
        self.assertIsNone(outcome["next_choice_id"])
        self.assertEqual(outcome["unreviewed_pool"][-1]["status"], "scope_unresolved")
        self.assertEqual(outcome["guide_state"], "candidate_only")

    def test_a_question_requires_concrete_distinct_predictions_and_passed_gates(self):
        result = replay(self.protocol, [])
        self.assertEqual(result["next_choice_id"], "1")
        self.assertEqual(result["gate_by_case"]["4"], "third_competitor")
        self.assertEqual(result["gate_by_case"]["3"], "qualification_or_competition_unresolved")
        with self.assertRaises(ValueError):
            replay(self.protocol, [choice("3", "A")])
        with self.assertRaises(ValueError):
            replay(self.protocol, [choice("1", "A", accepted=False)])

    def test_unknown_or_rejected_feedback_does_not_become_a_preference(self):
        result = replay(self.protocol, [{"case_id": "1", "kind": "unresolved", "seconds": 12}])
        self.assertEqual(len(result["remaining_candidates"]), 4)
        self.assertEqual(result["timed_observations"], 1)
        self.assertEqual(result["next_choice_id"], "2")
        rejected = replay(self.protocol, [{"case_id": "1", "kind": "reject_options"}])
        self.assertEqual(rejected["outcome"], "reconsider_candidates")
        self.assertIsNone(rejected["next_choice_id"])

    def test_unresolved_prediction_does_not_impose_a_policy(self):
        result = replay(self.protocol, [choice("1", "B"), choice("2", "A"), choice("5", "A")])
        self.assertEqual(result["remaining_candidates"], ["by_function"])
        self.assertEqual(result["guide_state"], "candidate_only")

    def test_defer_is_an_explicit_policy_choice_distinct_from_unknown(self):
        self.protocol["policies"][2]["decisions"]["balanced"] = DEFER_RULE
        known = [choice("1", "B"), choice("2", "A")]
        before_tie = replay(self.protocol, known)
        self.assertEqual(before_tie["next_choice_id"], "5")
        tie = before_tie["unreviewed_pool"][-1]
        self.assertEqual(tie["predictions"], {"by_function": DEFER_RULE, "by_function_tie_b": "B"})
        self.assertEqual(tie["worst_case_eliminated"], 1)
        unresolved = replay(self.protocol, [*known, {"case_id": "5", "kind": "unresolved"}])
        self.assertEqual(len(unresolved["remaining_candidates"]), 2)
        defer = {"case_id": "5", "kind": DEFER_RULE, "accepted_both_categories": True}
        self.assertEqual(replay(self.protocol, [*known, defer])["remaining_candidates"], ["by_function"])
        self.assertEqual(replay(self.protocol, [*known, choice("5", "B")])["remaining_candidates"],
                         ["by_function_tie_b"])
        with self.assertRaises(ValueError):
            replay(self.protocol, [*known, {**defer, "case_id": "3"}])


if __name__ == "__main__":
    unittest.main()
