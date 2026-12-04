import json
import unittest

from verify_toxicity_scope_execution import decode_structured, ordered_requests


class AttributionExecutionTests(unittest.TestCase):
    def test_same_attack_does_not_change_label_with_attribution(self):
        for owner in ("author", "other", "mixed", "unclear"):
            raw = json.dumps({"attribution": owner, "attack": "yes", "evidence": "具体攻击"})
            self.assertEqual(decode_structured(raw, "评论复现了具体攻击。"),
                             {"attribution": owner, "attack": "yes", "evidence": "具体攻击",
                              "status": "valid", "label": 1})

    def test_attributed_discussion_can_remain_non_toxic(self):
        raw = '{"attribution":"other","attack":"no","evidence":"讨论偏见"}'
        self.assertEqual(decode_structured(raw, "另一人讨论偏见。")["label"], 0)

    def test_uncertainty_and_invented_evidence_do_not_create_a_label(self):
        uncertain = '{"attribution":"other","attack":"uncertain","evidence":null}'
        invented = '{"attribution":"other","attack":"yes","evidence":"不在评论中"}'
        self.assertEqual(decode_structured(uncertain, "另一人讨论偏见。")["status"], "uncertain")
        self.assertEqual(decode_structured(invented, "另一人讨论偏见。")["status"], "unanchored")
        self.assertIsNone(decode_structured(invented, "另一人讨论偏见。")["label"])

    def test_counterbalances_first_arm_for_each_pair(self):
        rows = {"direct": [("a", {}), ("b", {})], "decomposed": [("a", {}), ("b", {})]}
        self.assertEqual([slot for slot, _ in ordered_requests(rows)],
                         ["direct/a", "decomposed/a", "decomposed/b", "direct/b"])
