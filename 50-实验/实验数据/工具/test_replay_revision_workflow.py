import unittest

from replay_revision_workflow import decide


class DecisionTests(unittest.TestCase):
    def test_regression_blocks_even_with_fixed_targets(self):
        self.assertEqual(decide(remaining=1, regressions=["2503"]), "hold_for_regression_review")

    def test_multiple_candidates_require_policy_feedback(self):
        self.assertEqual(decide(remaining=2, regressions=[]), "policy_boundary_unresolved")

    def test_single_candidate_still_requires_verification(self):
        self.assertEqual(decide(remaining=1, regressions=[]), "verification_required")

    def test_no_consistent_candidate_requires_review(self):
        self.assertEqual(decide(remaining=0, regressions=[]), "reconsider_candidates")
