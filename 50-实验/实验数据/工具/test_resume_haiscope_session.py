"""Exercise start-session receipts through the existing offline round."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode, read
from resume_haiscope_session import resume_session


class ResumeSessionTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name).resolve()
        self.start = self.workspace / "start"
        self.output = self.workspace / "result"
        self.spec = self.workspace / "review.json"
        clause = "Use the main function."
        text = "A and B both apply."
        guide = clause.encode("utf-8")
        cases = encode([{"id": "one", "task": "topic", "text": text}])
        self.annotations = [{"request_id": "one-a", "agent": "a", "case_id": "one", "label": "A",
                             "reason": "Old reason.", "quote": "A"}]
        self.files = {"frozen/guide.md": guide, "frozen/cases.json": cases,
                      "batch/annotations.json": encode(self.annotations), "triage.json": b"{}\n",
                      "delivery/guide.md": guide, "findings.json": b"[]\n", "feedback.json": b"[]\n"}
        self.write_session()
        self.workspace.joinpath("protocol.json").write_bytes(encode({
            "categories": ["A", "B"], "guide_clauses": [clause], "cases": [],
            "policies": [
                {"id": "advise_b", "decisions": {"action": "B", "balanced": "defer_rule", "explanation": "A"}},
                {"id": "another", "decisions": {"action": "B", "balanced": "A", "explanation": "B"}},
            ],
        }))
        self.workspace.joinpath("reviews.json").write_bytes(encode([
            {"reviewer_id": reviewer, "cases_sha256": digest(cases), "guide_sha256": digest(guide),
             "reviews": [{"id": "one", "qualifications": {"A": "yes", "B": "yes"},
                          "third_competitor": "no", "function": "action",
                          "evidence": {"qualifications": {"A": ["A"], "B": ["B"]}, "function": [text]}}]}
            for reviewer in ("one", "two")
        ]))
        self.review = {"protocol": "protocol.json", "reviews": "reviews.json", "baseline_agent": "a"}
        self.spec.write_bytes(encode(self.review))

    def write_session(self):
        for name, data in self.files.items():
            path = self.start / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        self.start.joinpath("manifest.json").write_bytes(encode({
            "status": "awaiting_review", "artifacts": {name: digest(data) for name, data in self.files.items()},
        }))

    def run_resume(self, output=None):
        return resume_session(self.workspace, self.start, self.spec, output or self.output)

    def test_resume_binds_and_preserves_the_generated_baseline(self):
        self.run_resume()
        manifest = read(self.output / "manifest.json")
        self.assertEqual((self.output / "delivery/guide.md").read_bytes(), self.files["frozen/guide.md"])
        baseline = self.output / "resume/baseline.json"
        self.assertEqual(read(baseline), {"one": {"label": "A", "reason": "Old reason."}})
        self.assertEqual(manifest["inputs"]["baseline"], {
            "path": "resume/baseline.json", "path_base": "output", "sha256": digest(baseline.read_bytes()),
        })
        self.assertEqual(manifest["spec_sha256"], digest((self.output / "resume/round-spec.json").read_bytes()))
        applied = read(self.output / "apply/report.json")["cases"]["one"]
        self.assertEqual(applied["action"], "provisional_label")
        self.assertEqual(applied["label"], "B")
        self.assertIsNone(applied["reason"])
        second = self.workspace / "result-b"
        self.run_resume(second)
        for left in sorted(self.output.rglob("*")):
            if left.is_file():
                self.assertEqual(left.read_bytes(), (second / left.relative_to(self.output)).read_bytes())

    def test_rejects_changed_session_artifacts_before_delivery(self):
        self.start.joinpath("triage.json").write_bytes(b"{\"changed\":true}\n")
        with self.assertRaisesRegex(ValueError, "triage.json.*changed"):
            self.run_resume()
        self.assertFalse(self.output.exists())

    def test_diagnosis_mode_needs_no_policy_inputs_or_numeric_label_mapping(self):
        self.annotations[0]["label"] = 1
        self.files["batch/annotations.json"] = encode(self.annotations)
        self.write_session()
        note = "The guide has a clear rule and the old reason misses it."
        (self.workspace / "note.md").write_text(note, encoding="utf-8")
        (self.workspace / "findings.json").write_bytes(encode([{
            "request_id": "one-a", "reviewer": "fixture", "reason_span": "Old reason",
            "record": {"path": "note.md", "excerpt": note}, "guide_clauses": ["Use the main function."],
            "guide_resolution": "explicit", "execution_mismatch": True,
            "unsupported_claim": False, "competing_rules": False, "reference_conflict": False,
        }]))
        self.spec.write_bytes(encode({"mode": "diagnosis", "findings": "findings.json"}))
        manifest = self.run_resume()
        self.assertEqual(read(self.output / "diagnose/report.json")["observations"][0]["correction_route"],
                         "propose_execution_revision")
        for name in ("qualify", "plan", "apply"):
            self.assertEqual(manifest["stages"][name]["status"], "skipped")
            self.assertFalse((self.output / name).exists())
        self.assertEqual((self.output / "delivery/guide.md").read_bytes(), self.files["frozen/guide.md"])
        config = self.workspace / "config.json"
        config.write_bytes(encode({"agents": ["a", "b"], "allowed_labels": [0, 1]}))
        candidate = self.workspace / "candidate-config.json"
        cli = Path(__file__).resolve().with_name("haiscope.py")
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli), "suggest-execution",
                                 str(self.output / "diagnose/report.json"), str(self.start / "frozen/guide.md"),
                                 str(config), "one", str(candidate)], capture_output=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        revised = read(candidate)
        instruction = revised.pop("execution_instruction")
        self.assertEqual(revised, read(config))
        self.assertIn("Use the main function.", instruction)
        self.assertNotIn(note, instruction)
        diagnosis_path = self.output / "diagnose/report.json"
        diagnosis = read(diagnosis_path)
        diagnosis["observations"][0]["correction_route"] = "review_reference"
        diagnosis_path.write_bytes(encode(diagnosis))
        rejected = self.workspace / "rejected-config.json"
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(cli), "suggest-execution",
                                 str(diagnosis_path), str(self.start / "frozen/guide.md"), str(config),
                                 "one", str(rejected)], capture_output=True, encoding="utf-8")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("confirmed execution correction route", result.stderr)
        self.assertFalse(rejected.exists())

    def test_saved_review_spec_can_repeat_resume_without_the_original(self):
        review_bytes = b"\n" + self.spec.read_bytes()
        self.spec.write_bytes(review_bytes)
        self.run_resume()
        self.spec.unlink()

        saved_review = self.output / "resume/review-spec.json"
        self.assertEqual(saved_review.read_bytes(), review_bytes)
        second = self.workspace / "result-b"
        resume_session(self.workspace, self.start, saved_review, second)
        first_files = {p.relative_to(self.output): p.read_bytes() for p in self.output.rglob("*") if p.is_file()}
        second_files = {p.relative_to(second): p.read_bytes() for p in second.rglob("*") if p.is_file()}
        self.assertEqual(first_files, second_files)

    def test_explicit_baseline_is_required_for_numeric_model_labels(self):
        self.annotations[0]["label"] = 1
        self.files["batch/annotations.json"] = encode(self.annotations)
        self.write_session()
        with self.assertRaisesRegex(ValueError, "numeric label.*explicit baseline"):
            self.run_resume()
        self.assertFalse(self.output.exists())
        self.workspace.joinpath("baseline.json").write_bytes(encode({"one": {"label": "A", "reason": "Old reason."}}))
        self.review.pop("baseline_agent")
        self.review["baseline"] = "baseline.json"
        self.spec.write_bytes(encode(self.review))
        self.run_resume()
        manifest = read(self.output / "manifest.json")
        self.assertEqual(manifest["inputs"]["baseline"]["path"], "baseline.json")
        self.assertFalse((self.output / "resume/baseline.json").exists())
