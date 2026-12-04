import unittest

from rank_impact_by_scope import attribution_signal, scope_order
from rank_impact_preservation import preservation_order


class ScopeRankingTests(unittest.TestCase):
    def test_reserves_third_slot_for_old_correct_case_without_using_new_answers(self):
        base = ["a", "b", "c", "d", "e"]
        old = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 0}
        known = {"a": 1, "c": None, "d": 1, "e": 0}
        self.assertEqual(preservation_order(base, old, known, 3), ["a", "b", "d"])
        self.assertEqual(preservation_order(base, old, known, 5), ["a", "b", "d", "c", "e"])

    def test_invalid_boolean_does_not_match_binary_label(self):
        with self.assertRaises(ValueError):
            preservation_order(["a"], {"a": 1}, {"a": True}, 1)

    def test_falls_back_when_no_verified_correct_cases_exist(self):
        self.assertEqual(preservation_order(["a", "b"], {"a": 1, "b": None}, {}, 2), ["a", "b"])

    def test_keeps_a_control_and_has_stable_prefix(self):
        order = ["a", "b", "c", "d", "e", "f"]
        active = {"b", "c", "d", "f"}
        self.assertEqual(scope_order(order, active, 4), ["b", "c", "d", "a"])
        self.assertEqual(scope_order(order, active, 6), ["b", "c", "d", "a", "f", "e"])

    def test_never_drops_cases_if_one_lane_runs_out(self):
        self.assertEqual(scope_order(["a", "b"], set(), 2), ["a", "b"])
        self.assertEqual(scope_order(["a", "b"], {"a", "b"}, 2), ["a", "b"])

    def test_common_attribution_signals_and_negative_control(self):
        self.assertTrue(attribution_signal("他在网上说了这个观点。"))
        self.assertTrue(attribution_signal("某应用专门核查用户提供的信息。"))
        self.assertFalse(attribution_signal("今天真开心。"))
