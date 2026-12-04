import unittest

from document_role_relation import infer


class RoleRelationTests(unittest.TestCase):
    def setUp(self):
        self.spans = ["mechanism one", "action one", "mechanism two", "action two"]
        self.answer = {"explanation": [1, 3], "action": [2, 4],
                       "explains_actions": True, "actions_apply_explanation": False}

    def test_one_supported_direction_derives_function(self):
        self.assertEqual(infer(self.answer, self.spans)["function"], "action")
        reversed_direction = {**self.answer, "explains_actions": False, "actions_apply_explanation": True}
        self.assertEqual(infer(reversed_direction, self.spans)["function"], "explanation")

    def test_conflict_missing_and_shared_evidence_abstain(self):
        variants = [
            {"actions_apply_explanation": True}, {"actions_apply_explanation": None},
            {"action": []}, {"action": [True]}, {"action": [1, 4]}, {"action": [9]},
        ]
        for change in variants:
            with self.subTest(change=change):
                self.assertEqual(infer({**self.answer, **change}, self.spans)["function"], "unknown")
