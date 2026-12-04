import unittest

from score_feedback_comparison import CONDITIONS, evaluate


class FeedbackComparisonTests(unittest.TestCase):
    def setUp(self):
        self.compiled = {
            "status": "development_fixed_order_exercise",
            "development_case_ids": ["authoring"],
            "prompt_sha256": {condition: condition for condition in CONDITIONS},
        }
        self.cohort = {"labels": ["sport", "outdoor", "other"], "cases": [
            {"id": "joint", "stratum": "target", "expected": "sport"},
            {"id": "boundary", "stratum": "neighbor", "expected": "outdoor"},
            {"id": "unchanged", "stratum": "preserve", "expected": "other"},
            {"id": "open", "stratum": "target", "expected": None},
        ]}

    def run_slot(self, slot, revised_label, boundary_label=None):
        return {"agent": "agent", "slot": slot, "cohort_sha256": "cohort", "conditions": {
            "A": {"prompt_sha256": "A", "labels": {"joint": "outdoor", "boundary": "outdoor", "unchanged": "other"}},
            "B": {"prompt_sha256": "B", "labels": {"joint": "other", "boundary": "outdoor", "unchanged": "other"}},
            "C": {"prompt_sha256": "C", "labels": {"joint": revised_label, "boundary": boundary_label,
                                                   "unchanged": "sport"}},
        }}

    def test_common_denominator_excludes_missing_and_unresolved(self):
        report = evaluate(self.compiled, self.cohort, [self.run_slot(1, "sport")], "cohort")
        self.assertEqual(report["unresolved_expectations_by_stratum"]["target"], 1)
        comparisons = report["agents"]["agent"]["slots"][0]["comparisons"]
        for comparison in comparisons.values():
            self.assertEqual(comparison["by_stratum"]["neighbor"]["missing"], 1)
            self.assertEqual(comparison["by_stratum"]["target"]["n"], 1)
        self.assertEqual(comparisons["C_vs_B"]["regressed_ids"], ["unchanged"])
        self.assertEqual(comparisons["C_vs_A"]["fixed_ids"], ["joint"])

    def test_stability_uses_the_same_slots_for_all_versions(self):
        runs = [self.run_slot(1, "sport"), self.run_slot(2, "other", "outdoor")]
        report = evaluate(self.compiled, self.cohort, runs, "cohort")
        stability = report["agents"]["agent"]["within_agent_label_stability"]
        self.assertEqual(stability["target"]["label_changed"], {"A": 0, "B": 0, "C": 1})
        self.assertEqual(stability["neighbor"]["cases_with_two_or_more_common_slots"], 0)

    def test_baseline_opportunities_keep_missing_and_invalid_outputs(self):
        self.cohort["cases"].extend([
            {"id": "unfixed", "stratum": "target", "expected": "sport"},
            {"id": "no-baseline", "stratum": "preserve", "expected": "other"},
        ])
        run = self.run_slot(1, "sport", "outdoor")
        run["conditions"]["A"]["labels"]["unfixed"] = "outdoor"
        del run["conditions"]["B"]["labels"]["joint"]
        run["conditions"]["C"]["labels"]["boundary"] = None
        run["conditions"]["C"]["labels"]["no-baseline"] = "other"
        report = evaluate(self.compiled, self.cohort, [run], "cohort")
        outcomes = report["agents"]["agent"]["slots"][0]["baseline_outcomes_by_stratum"]
        self.assertEqual(outcomes["target"]["repair_opportunity_ids"], ["joint", "unfixed"])
        self.assertEqual(outcomes["target"]["conditions"]["C"]["repaired_ids"], ["joint"])
        self.assertEqual(outcomes["target"]["conditions"]["C"]["repair_unavailable_ids"], ["unfixed"])
        self.assertEqual(outcomes["target"]["conditions"]["B"]["repair_unavailable_ids"], ["joint", "unfixed"])
        self.assertEqual(outcomes["neighbor"]["preserve_opportunity_ids"], ["boundary"])
        self.assertEqual(outcomes["neighbor"]["conditions"]["C"]["preserve_unavailable_ids"], ["boundary"])
        self.assertEqual(outcomes["preserve"]["conditions"]["C"]["regressed_ids"], ["unchanged"])
        self.assertEqual(outcomes["preserve"]["baseline_unavailable_ids"], ["no-baseline"])

    def test_rejects_prompt_mismatch_and_authoring_cases(self):
        run = self.run_slot(1, "sport")
        run["conditions"]["C"]["prompt_sha256"] = "B"
        with self.assertRaisesRegex(ValueError, "prompt differs"):
            evaluate(self.compiled, self.cohort, [run], "cohort")
        self.cohort["cases"][0]["id"] = "authoring"
        with self.assertRaisesRegex(ValueError, "exercise cases"):
            evaluate(self.compiled, self.cohort, [run], "cohort")
