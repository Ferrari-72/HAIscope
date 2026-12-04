import unittest

from probe_toxic_premises import parse_premises


class PremiseParsingTests(unittest.TestCase):
    def test_check_each_claim_and_recover_exact_quote_by_span_id(self):
        result = parse_premises(
            '{"role":{"value":"other","span":1},"reproduced":{"value":"yes","span":2},"independent":{"value":"no","span":0}}',
            ["他们说", "原话内容"],
        )
        self.assertEqual(result["role"], {"value": "other", "quote": "他们说"})
        self.assertEqual(result["reproduced"], {"value": "yes", "quote": "原话内容"})
        self.assertEqual(result["independent"]["value"], "unknown")

    def test_unbound_and_invalid_fields_do_not_become_facts(self):
        for raw in ('bad JSON', '{"role":{"value":"other","span":true}}',
                    '{"role":{"value":"guess","span":1}}'):
            result = parse_premises(raw, ["一句"])
            self.assertTrue(all(row["value"] == "unknown" for row in result.values()))
