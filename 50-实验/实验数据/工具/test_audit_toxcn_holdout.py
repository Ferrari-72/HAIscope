import unittest

from audit_toxcn_holdout import summarize_components


class HoldoutOverlapTests(unittest.TestCase):
    def test_transitive_bridge_is_detected_without_treating_it_as_direct(self):
        original = "".join(chr(0x4E00 + i) for i in range(100))
        near = original[:20] + "甲" + original[21:]
        bridge = near[:70] + "乙" + near[71:]
        result = summarize_components([original], [bridge, near, bridge + "！"])
        self.assertEqual(result["reserved_cross_overlap_exact_rows"], 0)
        self.assertEqual(result["reserved_cross_overlap_direct_rows"], 1)
        self.assertEqual(result["reserved_cross_overlap_transitive_rows"], 3)
        self.assertEqual(result["cross_overlap_components"], 1)

    def test_normalized_duplicates_and_unusable_rows_are_reported_separately(self):
        result = summarize_components(["ＡＢ C"], ["abc!", "其他题。", "其他题！", "。"])
        self.assertEqual(result["reserved_cross_overlap_exact_rows"], 1)
        self.assertEqual(result["reserved_cross_overlap_transitive_rows"], 1)
        self.assertEqual(result["reserved_without_detected_development_overlap_rows"], 2)
        self.assertEqual(result["reserved_without_detected_development_overlap_components"], 1)
        self.assertEqual(result["reserved_internal_multirow_components"], 1)
        self.assertEqual(result["empty_after_normalization"], {"development": 0, "reserved": 1})


if __name__ == "__main__":
    unittest.main()
