from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode, read


CLI = Path(__file__).resolve().with_name("haiscope_round.py")


class RoundCommandTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        self.spec_path = self.workspace / "spec.json"
        self.output = self.workspace / "result"
        self.guide = self.workspace / "guide.md"
        clause = "Choose the primary category."
        self.guide.write_text(clause, encoding="utf-8")
        self.spec = {"guide": self.guide.name}
        texts = {"change": "Do A, then read B.", "defer": "Why A and B?", "open": "Mentions A and B."}
        cases_hash = self.file("cases", [{"id": i, "task": "example", "text": text} for i, text in texts.items()])
        self.file("annotations", [{"request_id": "change-r1", "agent": "agent", "case_id": "change", "label": "A",
                                   "reason": "The text is mainly explanatory.", "quote": "Do A"}])
        record = self.workspace / "review.md"
        evidence = "The two categories both apply, but choose B."
        finding = "The stated reason overlooks the opening directive."
        record.write_text(evidence + "\n" + finding, encoding="utf-8")
        self.file("findings", [{"request_id": "change-r1", "reviewer": "reviewer-a", "reason_span": "mainly explanatory",
                                "record": {"path": record.name, "excerpt": finding}, "guide_clauses": [clause],
                                "unsupported_claim": True, "competing_rules": None, "reference_conflict": None}])
        self.file("protocol", {
            "categories": ["A", "B"], "guide_clauses": [clause],
            "policies": [
                {"id": "pick-a", "decisions": {"action": "A", "explanation": "A", "balanced": "A"}},
                {"id": "pick-b", "decisions": {"action": "B", "explanation": "defer_rule", "balanced": None}},
            ],
            "cases": [{"id": "past", "qualifications": {"A": "yes", "B": "yes"},
                       "third_competitor": "no", "function": "action"}],
        })
        self.file("reviews", [
            {"reviewer_id": reviewer, "cases_sha256": cases_hash, "guide_sha256": digest(self.guide.read_bytes()),
             "reviews": [{"id": i, "qualifications": {"A": "yes", "B": "yes"}, "third_competitor": "no",
                          "function": function, "evidence": {"qualifications": {"A": ["A"], "B": ["B"]},
                                                             "function": [texts[i]]}}
                         for i, function in (("change", "action"), ("defer", "explanation"))]}
            for reviewer in ("first", "second")
        ])
        self.file("feedback", [{"case_id": "past", "kind": "choose", "label": "B", "accepted_both_categories": True,
                                "record": {"path": record.name, "excerpt": evidence}}])
        self.file("baseline", {case_id: {"label": "A", "reason": "Old reason."} for case_id in texts})

    def file(self, name, data):
        path = self.workspace / f"{name}.json"
        raw = encode(data)
        path.write_bytes(raw)
        self.spec[name] = path.name
        return digest(raw)

    def run_round(self):
        self.spec_path.write_bytes(encode(self.spec))
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(CLI), str(self.workspace), str(self.spec_path), str(self.output)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def test_offline_round_records_provisional_change_defer_and_unresolved(self):
        result = self.run_round()
        self.assertEqual(result.returncode, 0, result.stderr)
        diagnosis = read(self.output / "diagnose/report.json")
        self.assertEqual(diagnosis["observations"][0]["diagnoses"], ["execution_error_candidate"])
        plan = read(self.output / "plan/report.json")
        self.assertIn("open", plan["not_answerable_case_ids"])
        self.assertIsNone(plan["next_question"])
        applied = read(self.output / "apply/report.json")
        self.assertEqual(applied["guide_state"], "candidate_only")
        answers = applied["cases"]
        self.assertEqual((answers["change"]["label"], answers["change"]["reason"]), ("B", None))
        self.assertEqual(answers["change"]["action"], "provisional_label")
        self.assertEqual(answers["defer"]["decision"], "defer_rule")
        self.assertEqual(answers["defer"]["reason"], "Old reason.")
        self.assertEqual(answers["open"]["decision"], "qualification_or_competition_unresolved")
        self.assertEqual(answers["open"]["label"], "A")

        manifest = read(self.output / "manifest.json")
        self.assertEqual(manifest["inputs"]["guide"]["sha256"], digest(self.guide.read_bytes()))
        self.assertEqual(manifest["stages"]["evaluate"]["status"], "pending")
        self.assertEqual(manifest["stages"]["publish"]["status"], "pending")
        self.assertEqual(manifest["guide_state"], "base_guide")
        self.assertEqual((self.output / "delivery/guide.md").read_bytes(), self.guide.read_bytes())
        self.assertFalse((self.output / "publish").exists())
        for stage in ("observe", "diagnose", "qualify", "plan", "apply", "delivery"):
            receipt = manifest["stages"][stage]
            self.assertEqual(receipt["status"], "completed")
            self.assertTrue(receipt["artifacts"])
            for artifact in receipt["artifacts"]:
                self.assertEqual(artifact["sha256"], digest((self.output / artifact["path"]).read_bytes()))

    def test_invalid_round_keeps_output_absent(self):
        guide = self.spec["guide"]
        self.spec["guide"] = "../guide.md"
        rejected = self.run_round()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("outside the workspace", rejected.stderr)
        self.assertFalse(self.output.exists())
        self.spec["guide"] = guide

        self.file("baseline", {"nonexistent": {"label": "A", "reason": "Old reason."}})
        rejected = self.run_round()
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("nonexistent", rejected.stderr)
        self.assertFalse(self.output.exists())

    def test_optional_evaluation_is_saved_without_publishing(self):
        compiled = self.workspace / "compiled"
        compiled.mkdir()
        prompts = {}
        for condition in ("A", "B", "C"):
            raw = condition.encode("utf-8")
            (compiled / f"{condition}.md").write_bytes(raw)
            prompts[condition] = digest(raw)
        (compiled / "report.json").write_bytes(encode({"prompt_sha256": prompts, "development_case_ids": ["past"],
                                                       "status": "fixture"}))
        cohort_hash = self.file("cohort", {"labels": ["A", "B"], "cases": [
            {"id": "held-out", "stratum": "target", "expected": "B"},
        ]})
        self.file("runs", [{"agent": "agent", "slot": 1, "cohort_sha256": cohort_hash, "conditions": {
            c: {"labels": {"held-out": "A" if c == "A" else "B"}, "prompt_sha256": prompts[c]} for c in prompts
        }}])
        self.spec["evaluation"] = {"compiled_directory": compiled.name, "cohort": self.spec.pop("cohort"),
                                   "runs": self.spec.pop("runs")}
        result = self.run_round()
        self.assertEqual(result.returncode, 0, result.stderr)
        manifest = read(self.output / "manifest.json")
        self.assertEqual(manifest["stages"]["evaluate"]["status"], "completed")
        self.assertEqual(manifest["stages"]["publish"]["status"], "pending")
        report = read(self.output / "evaluate/report.json")["agents"]["agent"]["slots"][0]
        self.assertEqual(report["baseline_outcomes_by_stratum"]["target"]["conditions"]["B"]["repaired_ids"],
                         ["held-out"])

    def test_round_builds_candidate_and_selects_retests_without_adoption(self):
        original = self.guide.read_bytes()
        record = self.workspace / "review.md"
        self.file("proposal", {"revision_id": "scope-1", "guide": self.guide.name,
                               "guide_sha256": digest(original),
                               "edits": [{"anchor": original.decode(), "replacement": "Choose B for actions."}],
                               "evidence": [{"path": record.name, "sha256": digest(record.read_bytes())}]})
        self.file("impact_pool", [{"id": "held-out-action", "text": "Choose B for actions."},
                                  {"id": "held-out-other", "text": "Choose the primary category."}])
        self.file("impact_revision", {"behavior": "choose by function", "trigger": "actions", "exceptions": "other",
                                       "preserve": "primary category", "patch": "Choose B for actions.",
                                       "clauses": [original.decode()]})
        self.spec["impact"] = {"pool": self.spec.pop("impact_pool"), "revision": self.spec.pop("impact_revision"),
                               "seed": "review-1", "budget": 1}
        self.spec_path.write_bytes(encode(self.spec))
        result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(CLI.with_name("haiscope.py")),
                                 "round", str(self.workspace), str(self.spec_path), str(self.output)],
                                capture_output=True, text=True, encoding="utf-8")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.output / "draft/candidate-guide.md").read_text(encoding="utf-8"),
                         "Choose B for actions.")
        ranked = read(self.output / "impact/report.json")
        self.assertEqual(ranked["budget"], 1)
        self.assertTrue(all(len(order) == 1 for order in ranked["orders"].values()))
        self.assertEqual((self.output / "delivery/guide.md").read_bytes(), original)
        manifest = read(self.output / "manifest.json")
        self.assertEqual(manifest["stages"]["draft"]["status"], "completed")
        self.assertEqual(manifest["stages"]["impact"]["status"], "completed")
        self.assertEqual(manifest["guide_state"], "base_guide")

    def test_automated_acceptance_cannot_publish(self):
        self.file("acceptance", {"decision": "accept", "reviewer_kind": "agent",
                                 "base": {"path": self.guide.name, "sha256": digest(self.guide.read_bytes())}})
        result = self.run_round()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("recorded human acceptance", result.stderr)
        self.assertFalse(self.output.exists())

    def test_round_rejects_acceptance_for_another_revision_with_the_same_guide(self):
        record = self.workspace / "review.md"
        candidate = self.workspace / "candidate.md"
        candidate.write_bytes(b"Choose B for actions.")
        refs = {role: {"path": path.name, "sha256": digest(path.read_bytes())}
                for role, path in (("base", self.guide), ("candidate", candidate), ("evidence", record))}
        self.file("proposal", {"revision_id": "scope-2", "guide": self.guide.name,
                               "guide_sha256": refs["base"]["sha256"], "evidence": [refs["evidence"]],
                               "edits": [{"anchor": self.guide.read_text(encoding="utf-8"),
                                          "replacement": candidate.read_text(encoding="utf-8")}]})
        acceptance = {"decision": "accept", "reviewer_kind": "human", "reviewer_id": "owner",
                      "revision_id": "scope-1", "reason": "Fixture decision", **refs}
        self.file("acceptance", acceptance)
        result = self.run_round()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("acceptance revision ID differs", result.stderr)
        self.assertFalse(self.output.exists())

        self.file("acceptance", {**acceptance, "revision_id": "scope-2"})
        result = self.run_round()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((self.output / "delivery/guide.md").read_bytes(), candidate.read_bytes())
