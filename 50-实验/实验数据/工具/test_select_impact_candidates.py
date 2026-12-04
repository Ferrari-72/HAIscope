import unittest

from select_impact_candidates import rank


class ImpactCandidateTests(unittest.TestCase):
    def setUp(self):
        self.scope = {
            "behavior": "明确保修判定",
            "trigger": "维修记录",
            "exceptions": "翻新商品",
            "preserve": "邮费照旧",
            "patch": "维修记录与翻新商品按新保修流程处理",
            "clauses": ["邮费照旧"],
        }
        self.cases = [
            {"id": "trigger", "text": "订单包含维修记录"},
            {"id": "boundary", "text": "翻新商品按新保修流程处理"},
            {"id": "preserve", "text": "邮费照旧"},
            {"id": "fallback", "text": "自助结账"},
        ]

    def test_scope_queues_are_auditable_and_seeded_orders_have_stable_prefixes(self):
        full = rank(self.cases, self.scope, "same", 4)
        small = rank(list(reversed(self.cases)), self.scope, "same", 2)
        self.assertEqual(full["orders"]["automatic_impact"], ["trigger", "boundary", "preserve", "fallback"])
        self.assertEqual([row["retrieval_lane"] for row in full["impact_trace"]],
                         ["trigger", "boundary", "preserve", "fallback"])
        self.assertIn("翻新", full["impact_trace"][1]["matching_terms"]["exceptions"])
        for method, order in full["orders"].items():
            self.assertEqual(small["orders"][method], order[:2])

    def test_only_the_rule_scope_and_unlabelled_text_reach_ranking(self):
        with_extra_fields = {**self.scope, "evidence": {"case_known_after_retest": "fallback"}}
        self.assertEqual(rank(self.cases, self.scope, "x", 2), rank(self.cases, with_extra_fields, "x", 2))
        self.cases[0]["expected"] = 1
        with self.assertRaisesRegex(ValueError, "only IDs and raw text"):
            rank(self.cases, self.scope, "x", 2)

    def test_reject_duplicate_ids_and_excess_budget(self):
        with self.assertRaisesRegex(ValueError, "Budget"):
            rank(self.cases, self.scope, "x", 5)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            rank([*self.cases, self.cases[0]], self.scope, "x", 4)
