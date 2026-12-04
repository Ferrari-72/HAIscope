import json
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import run_candidates
from hai.candidates import _check_rules


class CandidateRuleCopyTests(unittest.TestCase):
    def test_frozen_rule_copy_changes_only_approved_exclusions(self):
        pilot = run_candidates.PILOT
        deletions = json.loads((pilot / "guides/deletions.json").read_bytes())
        expected = {
            "W1": {
                "guide-9": ("民间经验（归入情景性经验知识-攻略教程）", "民间经验（划为情景性经验类的攻略教程）"),
                "guide-14": ("政策解读（归入情景性经验知识-观点洞察）", "政策解读（划为情景性经验类的观点洞察）"),
            },
            "W3": {"guide-11": ("无实质内容的客套话", "没有实际交流内容的寒暄")},
        }
        for deletion in deletions:
            world = deletion["world"]
            path = pilot / "guides" / world / "rules.json"
            original = path.read_bytes()
            source = original.decode("utf-8")
            with self.subTest(world=world):
                prepared, edits = run_candidates._generation_rules(world, source)
                rows = json.loads(source)
                for row in rows:
                    if row["rule_id"] in expected.get(world, {}):
                        before, after = expected[world][row["rule_id"]]
                        row["exclusions"][row["exclusions"].index(before)] = after
                self.assertEqual(json.loads(prepared), rows)
                self.assertEqual(len(edits), len(expected.get(world, {})))
                self.assertEqual(path.read_bytes(), original)
                _check_rules(prepared, deletion["leakage_text"], deletion["exact_text"])
                if world == "W2":
                    self.assertEqual(prepared, source)


if __name__ == "__main__":
    unittest.main()
