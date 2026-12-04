import unittest

from rank_impact_with_reasons import rank_impact


class ReasonRankingTests(unittest.TestCase):
    scope = {"behavior": "受理维修", "trigger": "故障记录", "exceptions": "人为损坏",
             "preserve": "运费规则", "patch": "确认故障记录后受理维修", "clauses": ["运费规则"]}
    pool = [{"id": "a", "text": "正文明确列出了故障记录"},
            {"id": "b", "text": "产品开机失败"},
            {"id": "c", "text": "订单查询"}]

    def test_reason_evidence_adds_coverage_and_preserves_controls(self):
        result = rank_impact(self.pool, self.scope, {"b": "已有故障记录，可以受理维修"}, "seed", 2)
        self.assertEqual(result["orders"]["impact_with_reasons"], ["b", "a"])
        self.assertEqual(result["orders"]["automatic_impact"][0], "a")

    def test_no_reasons_keeps_text_order(self):
        result = rank_impact(self.pool, self.scope, {"b": None}, "seed", 2)
        self.assertEqual(result["orders"]["impact_with_reasons"], result["orders"]["automatic_impact"])

    def test_reject_evaluation_fields(self):
        for bad in ({"b": {"reason": "故障记录", "expected": 1}}, {"outside": "已修复"}):
            with self.assertRaises(ValueError):
                rank_impact(self.pool, self.scope, bad, "seed", 2)
