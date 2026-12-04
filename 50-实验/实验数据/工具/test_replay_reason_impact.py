import unittest

from replay_reason_impact import reason_outcome


class ReasonOutcomeTests(unittest.TestCase):
    def test_correct_to_omission_or_error_is_regression(self):
        self.assertEqual(reason_outcome(("C", "O")), "regressed")
        self.assertEqual(reason_outcome(("C", "W")), "regressed")

    def test_omission_is_not_a_fix_for_an_explicit_error(self):
        self.assertEqual(reason_outcome(("W", "O")), "still_incorrect")
        self.assertEqual(reason_outcome(("O", "C")), "fixed")

    def test_uncertain_and_unreviewed_are_distinct(self):
        self.assertEqual(reason_outcome(("C", "U")), "unresolved")
        self.assertEqual(reason_outcome(None), "unreviewed")
