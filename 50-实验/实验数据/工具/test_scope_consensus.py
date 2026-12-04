from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode, read


CLI = Path(__file__).resolve().with_name("haiscope.py")


class QualifyCommandTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.guide = self.root / "guide.md"
        self.guide.write_text("Check A. Check B.", encoding="utf-8")
        self.protocol = {
            "categories": ["A", "B"], "guide_clauses": ["Check A.", "Check B."], "status": "candidate",
            "policies": [{"id": name, "decisions": dict.fromkeys(("action", "explanation", "balanced"), name)}
                         for name in ("A", "B")],
            "cases": [{"id": "previous", "qualifications": {"A": "yes", "B": "yes"},
                       "third_competitor": "no", "function": "action", "basis": "Past evidence."}],
        }
        self.cases = [{"id": name, "text": "Do A and read B."}
                      for name in ("agree", "conflict", "missing-quote", "missing-row", "missing-field", "third", "balanced")]
        self.case_raw = encode(self.cases)
        self.reviews = [{"reviewer_id": reviewer, "cases_sha256": digest(self.case_raw),
                         "guide_sha256": digest(self.guide.read_bytes()),
                         "reviews": [self.case_review(case["id"]) for case in self.cases]}
                        for reviewer in ("first", "second")]
        self.output = self.root / "qualified"

    @staticmethod
    def case_review(case_id):
        return {"id": case_id, "qualifications": {"A": "yes", "B": "yes"}, "third_competitor": "no",
                "function": "action", "evidence": {"qualifications": {"A": ["Do A"], "B": ["read B"]},
                                                      "function": ["Do A"]}}

    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(CLI), *map(str, args)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def qualify(self):
        paths = [self.root / f"{name}.json" for name in ("protocol", "cases", "reviewers")]
        for path, raw in zip(paths, (encode(self.protocol), self.case_raw, encode(self.reviews))):
            path.write_bytes(raw)
        return self.run_cli("qualify", paths[0], self.guide, *paths[1:], self.output)

    def test_only_evidence_backed_unanimous_cases_are_eligible_for_choice(self):
        first, second = (packet["reviews"] for packet in self.reviews)
        first[1]["third_competitor"] = "yes"
        first[1]["evidence"]["third_competitor"] = ["read B"]
        second[1]["function"] = "explanation"
        second[2]["evidence"]["qualifications"]["B"] = []
        del second[4]["function"]
        for row in (first[5], second[5]):
            row["third_competitor"] = "yes"
            row["evidence"]["third_competitor"] = ["read B"]
        second.pop(3)
        for row in (first[-1], second[-1]):
            row["function"] = "balanced"
            row["evidence"]["function"] = ["Do A", "read B"]

        result = self.qualify()
        self.assertEqual(result.returncode, 0, result.stderr)
        prepared = self.output / "protocol.json"
        result = read(prepared)
        self.assertEqual(result["cases"][0], self.protocol["cases"][0])
        cases = {row["id"]: row for row in result["cases"]}
        self.assertEqual(cases["agree"]["function"], "action")
        self.assertEqual(cases["conflict"]["third_competitor"], "unknown")
        self.assertEqual(cases["conflict"]["function"], "unknown")
        self.assertEqual(cases["missing-quote"]["qualifications"]["B"], "unknown")
        self.assertEqual(cases["missing-row"]["qualifications"], {"A": "unknown", "B": "unknown"})
        self.assertEqual(cases["missing-field"]["function"], "unknown")
        self.assertEqual(cases["third"]["third_competitor"], "yes")
        self.assertEqual(cases["balanced"]["function"], "balanced")
        audit = read(self.output / "audit.json")
        audited = {row["id"]: row for row in audit["cases"]}
        self.assertEqual(audited["missing-row"]["missing_reviewers"], ["second"])
        self.assertEqual(audited["missing-field"]["reviewers"]["second"]["function"]["status"], "missing_field")
        self.assertEqual(audited["missing-quote"]["reviewers"]["second"]["qualifications"]["B"]["status"],
                         "missing_evidence")
        self.assertEqual(audited["balanced"]["consensus"]["function"], "balanced")
        self.assertEqual(audit["protocol_sha256"], digest(prepared.read_bytes()))

        feedback = self.root / "feedback.json"
        feedback.write_bytes(encode([]))
        plan = self.root / "plan.json"
        result = self.run_cli("plan", self.root, prepared, feedback, self.guide, plan)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(read(plan)["next_question"], "agree")
        self.assertEqual(read(plan)["gate_by_case"]["conflict"], "qualification_or_competition_unresolved")
        self.assertEqual(read(plan)["gate_by_case"]["third"], "third_competitor")

    def test_rejects_duplicate_reviewer_ids_hash_mismatches_and_unlocatable_quotes(self):
        original = deepcopy(self.reviews)
        for key, change, message in (
            ("reviewer_id", "FIRST", "duplicate reviewer"),
            ("guide_sha256", "0" * 64, "frozen guide"),
            ("cases_sha256", "0" * 64, "frozen cases"),
            ("protocol_sha256", "0" * 64, "frozen protocol"),
        ):
            with self.subTest(field=key):
                self.reviews = deepcopy(original)
                self.reviews[1][key] = change
                result = self.qualify()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())

        self.reviews = original
        self.reviews[1]["reviews"][0]["evidence"]["function"] = ["Foreign quote."]
        result = self.qualify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not in the case text", result.stderr)
        self.assertFalse(self.output.exists())

    def test_rejects_new_case_id_already_used_in_protocol(self):
        self.protocol["cases"][0]["id"] = "agree"
        result = self.qualify()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("already in the protocol", result.stderr)
        self.assertFalse(self.output.exists())
