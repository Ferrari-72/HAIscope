from pathlib import Path
import unittest

from replay_diagnostic_selection import read
from replay_saved_policy_choices import reveal_choices


class SavedPolicyChoiceTests(unittest.TestCase):
    def setUp(self):
        source = Path(__file__).resolve().parents[1] / "SocialTC-边界反馈回放-v1"
        self.protocol = read(source / "protocol.json")
        self.answers = {row["case_id"]: row for row in read(source / "historical-feedback.json")}
        self.lookups = []

    def lookup(self, case_id):
        self.lookups.append(case_id)
        return self.answers.get(case_id)

    def test_archived_choices_get_revealed_one_by_one(self):
        result = reveal_choices(self.protocol, self.lookup, max_questions=3)
        self.assertEqual(self.lookups, ["1173", "FDA-food-storage"])
        self.assertEqual(result["revealed_count"], 2)
        self.assertEqual(result["applied_feedback_count"], 2)
        self.assertEqual(result["remaining_candidates"], ["primary_function", "primary_function_encyclopedia_tie"])
        self.assertEqual(result["stop_reason"], "no_distinction_on_answerable_cases")

    def test_holdout_answers_are_never_looked_up(self):
        case = next(row for row in self.protocol["cases"] if row["id"] == "1173")
        self.protocol["cases"].insert(0, {**case, "id": "0000"})
        self.answers["0000"] = {**self.answers["1173"], "case_id": "0000"}
        result = reveal_choices(self.protocol, self.lookup, holdout_ids=("0000",), max_questions=3)
        self.assertEqual(self.lookups, ["1173", "FDA-food-storage"])
        self.assertEqual(result["held_out_case_ids"], ["0000"])

    def test_missing_answer_stops_without_advancing(self):
        del self.answers["1173"]
        result = reveal_choices(self.protocol, self.lookup, max_questions=3)
        self.assertEqual(self.lookups, ["1173"])
        self.assertEqual(result["stop_reason"], "missing_saved_answer")
        self.assertEqual(result["revealed_count"], 0)
        self.assertEqual(len(result["remaining_candidates"]), 4)

    def test_label_without_confirmed_premises_cannot_eliminate_rules(self):
        self.answers["1173"]["accepted_both_categories"] = False
        result = reveal_choices(self.protocol, self.lookup, max_questions=3)
        self.assertEqual(result["stop_reason"], "saved_answer_missing_policy_premise")
        self.assertEqual(result["revealed_count"], 1)
        self.assertEqual(result["applied_feedback_count"], 0)
        self.assertEqual(len(result["remaining_candidates"]), 4)

    def test_reveal_limit_counts_answers_and_stops_before_next_lookup(self):
        result = reveal_choices(self.protocol, self.lookup, max_questions=1)
        self.assertEqual(self.lookups, ["1173"])
        self.assertEqual(result["stop_reason"], "question_budget_exhausted")
        self.assertEqual(result["next_question"], "FDA-food-storage")
