from itertools import product
import unittest

from report_attribution_pairs import prediction, summarize


def valid(label):
    return {"status": "valid", "label": label}


class PairedReportTests(unittest.TestCase):
    def test_missing_outputs_bound_all_decidable_net_change(self):
        cases = [{"id": str(i), "stratum": "target", "expected": label}
                 for i, label in enumerate([1, 1, 0, 0, 1])]
        old = {"0": valid(1), "1": valid(0), "2": valid(0)}
        new = {"0": valid(0), "1": valid(1), "3": valid(1), "4": {"status": "invalid", "label": None}}
        report = summarize(cases, [], old, new)["strata"]["target"]
        self.assertEqual(report["fixed_ids"], ["1"])
        self.assertEqual(report["regressed_ids"], ["0"])
        self.assertEqual(report["complete_pair_coverage"]["value"], 0.4)
        self.assertEqual(report["regression_among_old_correct_comparable"]["value"], 1)
        self.assertEqual(report["status_counts"]["new"], {"valid": 3, "not_returned": 1, "invalid": 1})

        attainable = []
        for new2, old3, old4, new4 in product([0, 1], repeat=4):
            old_labels = [1, 0, 0, old3, old4]
            new_labels = [0, 1, new2, 1, new4]
            attainable.append(sum(int(b == row["expected"]) - int(a == row["expected"])
                                  for row, a, b in zip(cases, old_labels, new_labels)))
        bounds = report["all_decidable_net_change_bounds"]
        self.assertEqual(bounds["lower"]["numerator"], min(attainable))
        self.assertEqual(bounds["upper"]["numerator"], max(attainable))

    def test_no_opportunity_is_undefined_and_unresolved_is_separate(self):
        cases = [{"id": "a", "stratum": "preserve", "expected": 0}]
        report = summarize(cases, ["b"], {"a": valid(1), "b": valid(1)}, {"a": valid(1)})
        self.assertEqual(report["unresolved_status_counts"], {"old": {"valid": 1}, "new": {"not_returned": 1}})
        prior = report["strata"]["preserve"]["regression_among_old_correct_comparable"]
        self.assertEqual(prior, {"numerator": 0, "denominator": 0, "value": None})
        self.assertIsNone(report["strata"]["neighbor"]["complete_pair_net_change"]["value"])

    def test_illegal_state_or_repeated_case_is_rejected(self):
        with self.assertRaises(ValueError):
            prediction(valid(True))
        with self.assertRaises(ValueError):
            summarize([{"id": "a", "stratum": "target", "expected": 1}], ["a"], {}, {})


if __name__ == "__main__":
    unittest.main()
