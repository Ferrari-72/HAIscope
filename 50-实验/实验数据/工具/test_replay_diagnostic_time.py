import unittest

from replay_diagnostic_time import replay


class DiagnosticTimeTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {
            "status": "synthetic",
            "review_ids": {"a": "1", "b": "2", "c": "3"},
            "request_ids": {"a": ["model-a"]},
            "arm_order": {"baseline": ["b", "a"], "guided": ["a", "c"]},
        }
        self.rows = [
            {"review_id": "1", "state": "confirmed", "answer_number": 1, "source": "fixture",
             "finding": "example", "actionable": True, "seconds": 20, "prior_exposure": "unseen"},
            {"review_id": "2", "state": "cleared", "seconds": 15},
            {"review_id": "3", "state": "unresolved", "seconds": 30, "prior_exposure": "seen"},
        ]

    def test_shared_review_is_charged_in_each_arm_but_logged_once(self):
        result = replay(self.manifest, self.rows, [20, 35], {"baseline": 0, "guided": 10})
        self.assertEqual(result["known_unique_review_seconds"], 65)
        first, second = result["budget_results"]
        self.assertEqual(first["review_time_only"]["baseline"]["actionable"], 0)
        self.assertEqual(first["review_time_only"]["guided"]["actionable"], 1)
        self.assertEqual(first["including_preparation"]["guided"]["actionable"], 0)
        self.assertEqual(second["including_preparation"]["guided"]["completed_prefix_exposure"]["unseen"], 1)
        self.assertEqual(second["including_preparation"]["baseline"]["actionable"], 1)

    def test_unknown_time_stops_the_prefix_and_cannot_be_skipped(self):
        self.rows[1]["seconds"] = None
        results = replay(self.manifest, self.rows, [60], {"baseline": 0, "guided": None})["budget_results"][0]
        baseline = results["review_time_only"]["baseline"]
        self.assertEqual(baseline["status"], "blocked_by_missing_time")
        self.assertEqual(baseline["next_case"], "b")
        self.assertIsNone(baseline["actionable"])
        self.assertEqual(baseline["known_actionable_case_ids"], [])
        self.assertEqual(results["including_preparation"]["guided"]["status"], "preparation_time_unknown")

    def test_missing_review_and_unknown_actionability_remain_separate(self):
        self.rows[0]["actionable"] = None
        results = replay(self.manifest, self.rows[:2], [20, 21], {"baseline": 0, "guided": 0})["budget_results"]
        first = results[0]["review_time_only"]["guided"]
        second = results[1]["review_time_only"]["guided"]
        self.assertEqual(first["status"], "budget_exhausted")
        self.assertEqual(first["unknown_actionability_case_ids"], ["a"])
        self.assertEqual(second["status"], "blocked_by_missing_review")
        self.assertIsNone(second["actionable"])
        self.assertEqual(second["completed_prefix_case_ids"], ["a"])


if __name__ == "__main__":
    unittest.main()
