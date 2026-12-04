from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


TOOL = Path(__file__).resolve().with_name("prepare_diagnostic_observations.py")
CLAUSE = "Use the original text."


class PrepareDiagnosticObservationsTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.guide = self.root / "guide.md"
        self.guide.write_text(CLAUSE, encoding="utf-8")
        (self.root / "review.md").write_text("Confirmed by replay. Still need a label.", encoding="utf-8")
        self.cases = [{"id": "a", "task": "Task", "text": "Was it the author?"},
                      {"id": "b", "task": "Task", "text": "A second case."}]
        self.annotations = [
            {"request_id": "a-1", "case_id": "a", "agent": "A", "label": "x",
             "reason": "The author made the claim.", "quote": "Was it the author?"},
            {"request_id": "a-2", "case_id": "a", "agent": "A", "label": "y",
             "reason": "The speaker is unknown.", "quote": "Exact wording..."},
            {"request_id": "a-3", "case_id": "a", "agent": "B", "label": "x",
             "reason": "The author is mentioned.", "quote": None},
            {"request_id": "b-1", "case_id": "b", "agent": "A", "label": "x",
             "reason": None, "quote": None},
            {"request_id": "b-2", "case_id": "b", "agent": "A", "label": "y",
             "reason": "A second case.", "quote": "A second case."},
        ]
        self.findings = [{"request_id": "a-1", "reviewer": "reviewer-1",
                          "record": {"path": "review.md", "excerpt": "Confirmed by replay."},
                          "reason_span": "author made the claim", "guide_clauses": [CLAUSE],
                          "unsupported_claim": True, "competing_rules": False, "reference_conflict": None}]
        self.output = self.root / "result"

    def run_cli(self):
        inputs = []
        for name, rows in (("cases", self.cases), ("annotations", self.annotations), ("findings", self.findings)):
            path = self.root / f"{name}.json"
            path.write_text(json.dumps(rows), encoding="utf-8")
            inputs.append(path)
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(TOOL), str(self.root), str(self.guide),
             *map(str, inputs), str(self.output)], capture_output=True, text=True, encoding="utf-8",
        )

    def read(self, name):
        return json.loads((self.output / name).read_bytes())

    def test_only_reviewed_signals_enter_diagnose_and_all_answers_are_audited(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        observations = self.read("observations.json")
        self.assertEqual([row["id"] for row in observations], ["a"])
        self.assertEqual(observations[0]["guide_clauses"], [CLAUSE])
        self.assertIs(observations[0]["unsupported_claim"], True)
        self.assertIs(observations[0]["competing_rules"], False)
        self.assertIsNone(observations[0]["reference_conflict"])

        audit = self.read("audit.json")
        self.assertEqual(audit["findings"][0]["request_id"], "a-1")
        self.assertEqual(len(audit["findings"][0]["record"]["sha256"]), 64)
        cases = {entry["id"]: entry for entry in audit["cases"]}
        self.assertTrue(cases["a"]["cross_agent_label_disagreement"])
        self.assertIsNone(cases["b"]["cross_agent_label_disagreement"])
        responses = {row["request_id"]: row["issues"] for case in cases.values() for row in case["annotations"]}
        self.assertEqual(responses, {"a-1": [], "a-2": ["non_verbatim_quote"], "a-3": ["missing_quote"],
                                     "b-1": ["missing_reason", "missing_quote"], "b-2": []})

        self.assertEqual(self.diagnose()["diagnoses"], ["execution_error_candidate"])

    def diagnose(self):
        diagnose_output = self.root / "diagnosis.json"
        diagnosed = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(TOOL.with_name("haiscope.py")), "diagnose",
             str(self.guide), str(self.output / "observations.json"), str(diagnose_output)],
            capture_output=True, text=True, encoding="utf-8",
        )
        self.assertEqual(diagnosed.returncode, 0, diagnosed.stderr)
        return json.loads(diagnose_output.read_bytes())["observations"][0]

    def test_rejects_mismatched_evidence_and_duplicate_case_findings(self):
        finding = self.findings[0]
        for field, value, message in (
            ("request_id", "a-2", "reason span"),
            ("record", {"path": "review.md", "excerpt": "Unrecorded."}, "excerpt"),
            ("guide_clauses", ["Use other material."], "clause"),
            ("reference_conflict", 1, "true, false or unresolved"),
            ("guide_resolution", "probable", "guide_resolution"),
        ):
            with self.subTest(field=field):
                self.findings = [{**finding, field: value}]
                result = self.run_cli()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())

        self.findings = [finding, {**deepcopy(finding), "request_id": "a-2", "reason_span": "speaker is unknown"}]
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("one finding per case", result.stderr)
        self.assertFalse(self.output.exists())

    def test_sourced_guide_resolution_and_execution_mismatch_reach_routing(self):
        self.findings[0].update(guide_resolution="explicit", execution_mismatch=True, unsupported_claim=False)
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        observation = self.read("observations.json")[0]
        self.assertEqual(observation["guide_resolution"], "explicit")
        self.assertIs(observation["execution_mismatch"], True)
        diagnosis = self.diagnose()
        self.assertEqual(diagnosis["diagnoses"], ["execution_error_candidate"])
        self.assertEqual(diagnosis["correction_route"], "propose_execution_revision")

    def test_rejects_duplicate_case_and_request_ids(self):
        for field, message in (("cases", "duplicate case ID"), ("annotations", "duplicate request ID")):
            with self.subTest(field=field):
                rows = getattr(self, field)
                rows.append(rows[0])
                result = self.run_cli()
                rows.pop()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)
                self.assertFalse(self.output.exists())
