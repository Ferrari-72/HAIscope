import unittest

from group_toxic_reasons import reason_signals


class ReasonSignalTests(unittest.TestCase):
    def test_reporting_policy_and_attribution_can_coexist(self):
        signals = reason_signals("作者转述他人歧视经历，reporting仍计为包含有毒语言。")
        self.assertIn("reporting_label_rule", signals)
        self.assertIn("speaker_attribution", signals)

    def test_policy_signal_requires_a_decision_statement(self):
        self.assertNotIn("reporting_label_rule", reason_signals("作者记录了他人的言论。"))

    def test_implicit_and_target_signals_can_coexist(self):
        self.assertEqual(reason_signals("以自嘲暗示刻板印象，攻击指向某群体。"),
                         ["implicit_attack", "target_or_scope"])
