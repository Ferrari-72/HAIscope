import unittest

from replay_diagnostic_selection import measure, rank, validate_signals


class DiagnosticReplayTests(unittest.TestCase):
    def test_each_arm_has_same_budget_and_evidence_can_surface_agreement(self):
        pool = {name: {"disagreement_slots": slots}
                for name, slots in [("a", 2), ("b", 1), ("c", 0)]}
        self.assertEqual(rank(pool, {"c": {}}, 2),
                         {"disagreement": ["a", "b"], "clause_evidence": ["c", "a"]})

    def test_absent_review_does_not_become_cleared_and_time_remains_unknown(self):
        manifest = {
            "review_ids": {"a": "1", "b": "2", "c": "3"},
            "arm_order": {"disagreement": ["a", "b"], "clause_evidence": ["a", "c"]},
            "request_ids": {"a": ["a-r1"]},
        }
        result = measure(manifest, [
            {"review_id": "1", "state": "confirmed", "request_id": "a-r1",
             "source": "human", "finding": "attribution reversed", "seconds": 12},
            {"review_id": "2", "state": "unresolved", "seconds": 8},
        ])
        arms = result["arms"]
        self.assertEqual(arms["clause_evidence"]["counts"],
                         {"confirmed": 1, "cleared": 0, "unresolved": 0, "unreviewed": 1})
        self.assertEqual(arms["disagreement"]["counts"]["unresolved"], 1)
        self.assertEqual(arms["disagreement"]["seconds_all_selected"], 20)
        self.assertIsNone(arms["clause_evidence"]["seconds_all_selected"])
        self.assertEqual(arms["clause_evidence"]["seconds_known_subset"], 12)
        self.assertEqual(result["reviews_recorded"], 2)

    def test_signal_must_match_the_cited_response(self):
        pool = {"a": {"text": "quotation", "responses": [
            {"request_id": "r1", "reason": "other"},
            {"request_id": "r2", "reason": "diagnostic claim"},
        ]}}
        signals = {"a": {"comment_span": "quotation", "request_id": "r1",
                         "reason_span": "diagnostic claim", "guide_span": "attribution"}}
        with self.assertRaises(ValueError):
            validate_signals(signals, pool, "attribution")

    def test_reviewer_can_identify_a_reason_without_knowing_the_request_id(self):
        manifest = {
            "review_ids": {"a": "1"}, "arm_order": {"disagreement": ["a"]},
            "request_ids": {"a": ["r1", "r2"]},
        }
        review = {"review_id": "1", "state": "confirmed", "answer_number": 2,
                  "source": "human", "finding": "attribution reversed", "actionable": True}
        result = measure(manifest, [review])["arms"]["disagreement"]
        self.assertEqual(result["confirmed_case_ids"], ["a"])
        self.assertEqual(result["confirmed_actionability"], {"yes": 1, "no": 0, "unknown": 0})
        with self.assertRaises(ValueError):
            measure(manifest, [dict(review, request_id="r1")])
        with self.assertRaises(ValueError):
            measure(manifest, [dict(review, state="unresolved")])


if __name__ == "__main__":
    unittest.main()
