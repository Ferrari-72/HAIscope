import unittest

from compare_impact_agents import compare_labels


class CompareLabelsTests(unittest.TestCase):
    def test_baseline_opportunity_and_transition_disagreement(self):
        a = {"old": {"a": 1, "b": 0, "c": None}, "new": {"a": 0, "b": 1, "c": 0}}
        b = {"old": {"a": 1, "b": 1, "c": 1}, "new": {"a": 1, "b": 1, "c": 0}}
        report = compare_labels({"a": 1, "b": 1, "c": 1}, [a, b])
        self.assertEqual(report["own_old_correct_opportunities"], [1, 3])
        self.assertEqual(report["shared_old_correct_opportunity_ids"], ["a"])
        self.assertEqual(report["shared_paired_ids"], ["a", "b"])
        self.assertEqual(report["transition_disagreement_ids"], ["a", "b"])
        self.assertEqual(report["regressed_ids_by_agent"], [["a"], ["c"]])


if __name__ == "__main__":
    unittest.main()
