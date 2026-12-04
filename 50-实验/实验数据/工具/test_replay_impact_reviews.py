import unittest

from replay_impact_reviews import review_prefix


class ReviewPrefixTests(unittest.TestCase):
    def test_multiclass_labels_use_declared_domain(self):
        result = review_prefix(["a", "b"], {"a": "方案", "b": "问答"}.get,
                               {"a": "教程", "b": "问答"}, {"a": "方案", "b": "教程"},
                               domain=("方案", "问答", "教程"))
        self.assertEqual([x["outcome"] for x in result["trace"]], ["fixed", "regressed"])

    def test_unknown_model_label_is_rejected_without_revealing_an_answer(self):
        with self.assertRaises(ValueError):
            review_prefix(["a"], lambda _: self.fail("unexpected reveal"),
                          {"a": True}, {"a": 1})

    def test_stops_at_regression_and_reveals_only_prefix(self):
        calls = []

        def lookup(case_id):
            calls.append(case_id)
            return {"a": None, "b": 1, "c": 0}[case_id]

        labels = {"a": 1, "b": 1, "c": 1}
        changed = {"a": 0, "b": 0, "c": 0}
        result = review_prefix(["a", "b", "c"], lookup, labels, changed)
        self.assertEqual(calls, ["a", "b"])
        self.assertEqual(result["decision"], "hold_for_regression_review")
        self.assertEqual([row["outcome"] for row in result["trace"]], ["unresolved", "regressed"])

    def test_missing_output_and_fix_do_not_clear_revision(self):
        result = review_prefix(["a", "b"], {"a": 0, "b": 0}.__getitem__,
                               {"a": 1, "b": 1}, {"a": None, "b": 0})
        self.assertEqual(result["decision"], "verification_required")
        self.assertEqual([row["outcome"] for row in result["trace"]], ["missing_pair", "fixed"])

    def test_invalid_queue_is_rejected_before_any_answer_lookup(self):
        with self.assertRaises(ValueError):
            review_prefix(["a", "a"], lambda _: self.fail("unexpected reveal"), {"a": 1}, {"a": 1})
