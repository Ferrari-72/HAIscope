import unittest

from run_local_socialtc_scope_pair import apply_scope


class ScopePairTests(unittest.TestCase):
    def setUp(self):
        self.categories = ["生活常识", "百科知识"]
        self.old = "观点洞察"
        self.article = "现象与机理。家庭建议。"
        self.fields = {
            "everyday": "yes", "encyclopedia": "yes", "third_competitor": "no",
            "function": "explanation",
            "evidence": {"everyday": "家庭建议", "encyclopedia": "现象与机理",
                         "third_competitor": "现象与机理", "function": "现象与机理"},
        }

    def evaluate(self):
        return apply_scope(self.fields, self.article, self.old, self.categories)

    def test_supported_applicable_scope_overrides(self):
        self.assertEqual(self.evaluate(), ("百科知识", "applicable"))

    def test_third_class_preserves_exact_old_label(self):
        self.fields["third_competitor"] = "yes"
        self.assertEqual(self.evaluate(), (self.old, "third_competitor"))

    def test_balanced_case_preserves_exact_old_label(self):
        self.fields["function"] = "balanced"
        self.assertEqual(self.evaluate(), (self.old, "balanced_no_override"))

    def test_unknown_foreign_and_missing_evidence_preserve(self):
        for evidence in (None, {}, {"function": "外部内容"}):
            with self.subTest(evidence=evidence):
                self.fields["evidence"] = evidence
                self.assertEqual(self.evaluate(), (self.old, "unsupported_scope"))

    def test_model_uncertainty_preserves(self):
        self.fields["encyclopedia"] = "unknown"
        self.assertEqual(self.evaluate(), (self.old, "qualification_or_competition_unresolved"))


if __name__ == "__main__":
    unittest.main()
