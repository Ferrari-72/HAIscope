import unittest

from revision_diagnosis import correction_route, diagnose


class DiagnosisTests(unittest.TestCase):
    def test_execution_and_reference_conflict_can_coexist(self):
        self.assertEqual(diagnose(unsupported_claim=True, competing_rules=False,
                                  reference_conflict=True),
                         ["execution_error_candidate", "reference_needs_review"])

    def test_boundary_is_distinct_from_a_disputed_label(self):
        self.assertEqual(diagnose(unsupported_claim=False, competing_rules=True,
                                  reference_conflict=False), ["policy_boundary_candidate"])
        self.assertEqual(diagnose(unsupported_claim=False, competing_rules=False,
                                  reference_conflict=True), ["reference_needs_review"])

    def test_no_signal_remains_unresolved(self):
        self.assertEqual(diagnose(unsupported_claim=None, competing_rules=None,
                                  reference_conflict=None), ["insufficient_evidence"])

    def test_route_requires_evidence_about_what_the_guide_settles(self):
        signals = {"unsupported_claim": True, "competing_rules": False, "reference_conflict": False}
        self.assertEqual(correction_route(**signals, guide_resolution="unresolved"), "review_guide_resolution")
        self.assertEqual(correction_route(**signals, guide_resolution="explicit"), "propose_execution_revision")
        self.assertEqual(correction_route(**signals, guide_resolution="missing"), "seek_policy_decision")
        self.assertEqual(correction_route(**{**signals, "reference_conflict": True}, guide_resolution="explicit"),
                         "review_reference")
