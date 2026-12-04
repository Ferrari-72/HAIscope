import unittest

from replay_premise_feedback import replay


class PremiseReplayTests(unittest.TestCase):
    def test_preverified_facts_gate_lookup_and_preserve_budget(self):
        cases = [{"id": i, "predictions": {"old": 0, "new": 1},
                  "required": {"eligible": True}} for i in ("a", "b", "c")]
        facts = {"a": {}, "b": {"eligible": 1}, "c": {"eligible": True}}
        calls = []

        def lookup(case_id):
            calls.append(case_id)
            return {"label": 1, "facts": {}}

        result = replay(["old", "new"], cases, lookup, budget=1, verified_facts=facts)
        self.assertEqual(calls, ["c"])
        self.assertEqual(result["remaining"], ["new"])

    def test_conflicting_saved_facts_do_not_override_verified_facts(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 1},
                  "required": {"eligible": True}}]
        result = replay(["old", "new"], cases, lambda _: {"label": 1, "facts": {"eligible": False}},
                        budget=1, verified_facts={"a": {"eligible": True}})
        self.assertEqual(result["remaining"], ["old", "new"])
        self.assertEqual(result["trace"][0]["unmet"], ["eligible"])

    def test_label_and_wrong_premise_do_not_eliminate_candidates(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 1},
                  "required": {"speaker": "other", "attack": "absent"}}]
        for facts in ({"speaker": "other"}, {"speaker": "other", "attack": "present"}):
            result = replay(["old", "new"], cases, lambda _: {"label": 1, "facts": facts}, budget=1)
            self.assertEqual(result["remaining"], ["old", "new"])
            self.assertEqual(result["applied"], 0)

    def test_complete_premises_allow_candidate_elimination(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 1}, "required": {"speaker": "other"}}]
        result = replay(["old", "new"], cases, lambda _: {"label": 0, "facts": {"speaker": "other"}}, budget=1)
        self.assertEqual(result["remaining"], ["old"])

    def test_matching_model_proposals_do_not_fill_missing_reviewed_facts(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 1},
                  "required": {"speaker": "other", "attack": False}}]
        answer = {"label": 1, "facts": {"speaker": "other"}, "proposals": {"attack": False}}
        result = replay(["old", "new"], cases, lambda _: answer, budget=1)
        self.assertEqual(result["remaining"], ["old", "new"])
        self.assertEqual(result["trace"][0]["unmet"], ["attack"])

    def test_boolean_premise_requires_a_boolean(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 1}, "required": {"attack": False}}]
        result = replay(["old", "new"], cases, lambda _: {"label": 1, "facts": {"attack": 0}}, budget=1)
        self.assertEqual(result["applied"], 0)

    def test_tie_skips_answer_lookup_and_budget_counts_unusable_answer(self):
        cases = [{"id": "a", "predictions": {"old": 0, "new": 0}, "required": {"speaker": "other"}},
                 {"id": "b", "predictions": {"old": 0, "new": 1}, "required": {"speaker": "other"}}]
        calls = []
        result = replay(["old", "new"], cases, lambda i: calls.append(i) or None, budget=1)
        self.assertEqual(calls, ["b"])
        self.assertEqual(result["asked"], 1)
