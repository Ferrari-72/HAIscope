import unittest

from score_impact_development import evaluate, validate_reviews


class ImpactTimeTests(unittest.TestCase):
    ranking = {"budget": 3, "orders": {"impact": ["a", "b", "c"], "random": ["c", "b", "a"]}}
    prompts = {"old": "frozen prompt", "new": "revised prompt"}

    def setup_predictions(self):
        outputs = {name: {"settings_sha256": "0" * 64, "prompt_sha256": self.prompts[name], "labels": labels}
                   for name, labels in (("old", {"a": 1, "b": 0, "c": 0}), ("new", {"a": 0, "b": 1}))}
        return {"cohort_sha256": "frozen", "runs": [{"agent": "QA", "slot": 1, "conditions": outputs}]}

    def score(self, reviews, predictions=None):
        return evaluate(self.ranking, reviews, predictions or self.setup_predictions(), "frozen",
                        self.prompts, [30], {"impact": 18, "random": None})

    def test_equal_time_does_not_skip_slow_or_missing_reviews_and_charges_preparation(self):
        records = {"a": {"seconds": 14, "label": 1}, "b": {"seconds": None, "label": 1},
                   "c": {"seconds": 20, "label": None}}
        report = self.score(records)
        points = report["runs"][0]["human_time"][0]
        impact = points["review_only"]["impact"]
        self.assertEqual(impact["status"], "blocked_by_missing_time")
        self.assertIsNone(impact["reviews_completed"])
        self.assertEqual(impact["observed_prefix"]["regressed"], ["a"])
        self.assertEqual(impact["next_case_id"], "b")
        random = points["review_only"]["random"]
        self.assertEqual(random["observed_prefix"]["unresolved_expectation"], ["c"])
        self.assertEqual(random["observed_prefix"]["missing_pair"], ["c"])
        self.assertEqual(points["including_preparation"]["impact"]["status"], "next_review_exceeds_budget")
        self.assertEqual(points["including_preparation"]["impact"]["reviews_completed"], 0)
        self.assertEqual(points["including_preparation"]["random"]["status"], "preparation_time_unknown")
        self.assertEqual(report["runs"][0]["retest_count_curves"]["impact"][2]["fixed"], ["b"])

    def test_rejects_a_pair_with_different_settings(self):
        predictions = self.setup_predictions()
        predictions["runs"][0]["conditions"]["new"]["settings_sha256"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "same runtime settings"):
            self.score({"a": {"seconds": 14, "label": 1}}, predictions)

    def test_blank_and_unresolved_rows_are_distinct_and_quotes_are_verbatim(self):
        blank = {"review_id": "R01", "label": None, "seconds": None, "quote": "", "basis": ""}
        unresolved = {**blank, "review_id": "R02", "seconds": 12, "basis": "scope is unresolved"}
        answer = {"reviewer_id": "QA", "packet_sha256": "packet", "reviews": [blank, unresolved]}
        case_map = {"R01": ("a", "text A"), "R02": ("b", "text B")}
        self.assertEqual(validate_reviews(answer, case_map, "packet"), {"b": unresolved})
        unresolved["quote"] = "text A"
        with self.assertRaisesRegex(ValueError, "verbatim"):
            validate_reviews(answer, case_map, "packet")
