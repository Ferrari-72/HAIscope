from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode, read


CLI = Path(__file__).resolve().with_name("haiscope.py")
WORKSPACE = CLI.parents[3]


class CommandTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(CLI), *map(str, args)],
            capture_output=True, text=True, encoding="utf-8",
        )

    def test_replay_delivers_verified_workflow_and_latest_complete_guides(self):
        data = WORKSPACE / "50-实验/实验数据"
        with TemporaryDirectory() as directory:
            output = Path(directory) / "result"
            result = self.run_cli("replay", WORKSPACE, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            archived = "archived-workflow/workflow-manifest.json"
            self.assertEqual((output / archived).read_bytes(),
                             (data / "haiscope-workflow-replay-v1/workflow-manifest.json").read_bytes())
            delivery = output / "guide-delivery"
            for filename in ("SocialTC.md", "ToxiCN.md", "manifest.json"):
                self.assertEqual((delivery / filename).read_bytes(),
                                 (data / "guide-review-delivery-v3" / filename).read_bytes())
            guides = read(delivery / "manifest.json")["guides"]
            for guide in guides.values():
                self.assertEqual(guide["status"], "base_guide")
                self.assertEqual(guide["adopted_revisions"], [])
                self.assertTrue(guide["pending_decisions"])

    def test_observe_outputs_feed_diagnose_with_the_same_frozen_guide(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            guide, review = root / "guide.md", root / "review.md"
            clause = "Read the primary purpose."
            excerpt = "The reason assigns a purpose that the description does not state."
            guide.write_text(clause, encoding="utf-8")
            review.write_text(excerpt, encoding="utf-8")
            fixtures = {
                "cases": [{"id": "box-1", "task": "catalog", "text": "Packed in a wooden box."}],
                "annotations": [{"request_id": "run-1", "case_id": "box-1", "agent": "a", "label": "display",
                                 "reason": "The box is intended for display.", "quote": "Packed in a wooden box."}],
                "findings": [{"request_id": "run-1", "reviewer": "reviewer-a",
                              "record": {"path": review.name, "excerpt": excerpt},
                              "reason_span": "intended for display", "guide_clauses": [clause],
                              "unsupported_claim": True, "competing_rules": False, "reference_conflict": None}],
            }
            paths = []
            for name, rows in fixtures.items():
                path = root / f"{name}.json"
                path.write_bytes(encode(rows))
                paths.append(path)
            output = root / "observed"
            result = self.run_cli("observe", root, guide, *paths, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual({path.name for path in output.iterdir()}, {"audit.json", "observations.json"})

            diagnosis = root / "diagnosis.json"
            result = self.run_cli("diagnose", guide, output / "observations.json", diagnosis)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = read(diagnosis)
            self.assertEqual(report["observations"][0]["diagnoses"], ["execution_error_candidate"])
            self.assertEqual(report["observations"][0]["unresolved_signals"], ["reference_conflict"])
            audit = read(output / "audit.json")
            self.assertEqual(audit["input_sha256"]["guide"], report["input_sha256"]["guide"])
            self.assertEqual(audit["observations_sha256"], report["input_sha256"]["observations"])

    def test_diagnose_groups_shared_clause_patterns_and_preserves_unresolved_cases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            guide, observations, output = (root / name for name in ("guide.md", "observations.json", "diagnosis.json"))
            clauses = ["Check the main purpose.", "Check optional accessories."]
            guide.write_text("\n".join(clauses), encoding="utf-8")
            common = {"task": "catalog", "guide_clauses": clauses, "reviewer": "reviewer-a",
                      "evidence": "The description mentions both the item and a carrying case.",
                      "unsupported_claim": False, "competing_rules": True, "reference_conflict": None}
            rows = [dict(common, id="box-1"), dict(common, id="box-2", guide_clauses=list(reversed(clauses))),
                    dict(common, id="box-3", task="inventory"),
                    dict(common, id="box-4", competing_rules=None),
                    dict(common, id="box-5", guide_clauses=clauses[:1])]
            observations.write_bytes(encode(rows))
            result = self.run_cli("diagnose", guide, observations, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = read(output)
            self.assertEqual(report["input_sha256"], {"guide": digest(guide.read_bytes()),
                                                     "observations": digest(observations.read_bytes())})
            self.assertEqual(report["repeated_patterns"], [{
                "task": "catalog", "guide_clauses": clauses, "diagnoses": ["policy_boundary_candidate"],
                "case_ids": ["box-1", "box-2"], "count": 2,
            }])
            unresolved = report["observations"][3]
            self.assertEqual(unresolved["diagnoses"], ["insufficient_evidence"])
            self.assertEqual(unresolved["unresolved_signals"], ["competing_rules", "reference_conflict"])
            self.assertEqual(unresolved["reviewer"], "reviewer-a")
            self.assertEqual(unresolved["evidence"], common["evidence"])

    def test_diagnose_rejects_a_clause_missing_from_the_supplied_guide(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            guide, observations, output = (root / name for name in ("guide.md", "observations.json", "diagnosis.json"))
            guide.write_text("Use the category list.", encoding="utf-8")
            observations.write_bytes(encode([{
                "id": "absent-clause", "task": "catalog", "guide_clauses": ["Ignore the manufacturer."],
                "reviewer": "reviewer-a", "evidence": "The description cites the manufacturer.",
                "unsupported_claim": True, "competing_rules": False, "reference_conflict": False,
            }]))
            result = self.run_cli("diagnose", guide, observations, output)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("absent-clause", result.stderr)
            self.assertIn("clauses", result.stderr)
            self.assertFalse(output.exists())

    def test_plan_binds_feedback_and_keeps_unknown_case_unresolved(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, feedback, guide, record, output = (
                root / name for name in ("policy.json", "feedback.json", "guide.md", "record.md", "plan.json")
            )
            clause = "Choose the primary category."
            guide.write_text(clause, encoding="utf-8")
            record.write_text("Both categories apply. Choose B.", encoding="utf-8")
            protocol.write_bytes(encode({
                "guide_clauses": [clause], "categories": ["A", "B"],
                "policies": [
                    {"id": "p1", "decisions": {"action": "A", "explanation": "B", "balanced": "A"}},
                    {"id": "p2", "decisions": {"action": "B", "explanation": "B", "balanced": "B"}},
                ],
                "cases": [{"id": name, "qualifications": {"A": "yes", "B": "yes"},
                           "third_competitor": "no", "function": function}
                          for name, function in (("considered", "explanation"), ("next", "action"),
                                                 ("open", "unknown"))],
            }))
            feedback.write_bytes(encode([{
                "case_id": "considered", "kind": "choose", "label": "B", "accepted_both_categories": True,
                "record": {"path": "record.md", "excerpt": "Choose B."},
            }]))
            result = self.run_cli("plan", root, protocol, feedback, guide, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = read(output)
            self.assertEqual(report["next_question"], "next")
            self.assertEqual(report["not_answerable_case_ids"], ["open"])
            self.assertEqual(report["input_sha256"], {
                "protocol": digest(protocol.read_bytes()), "feedback": digest(feedback.read_bytes()),
                "guide": digest(guide.read_bytes()), "human_sources": {"record.md": digest(record.read_bytes())},
            })
            guide.write_text("Different guide.", encoding="utf-8")
            rejected = self.run_cli("plan", root, protocol, feedback, guide, root / "rejected.json")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("clauses", rejected.stderr)
            self.assertFalse((root / "rejected.json").exists())

    def test_apply_preserves_fallback_pairs_and_clears_the_reason_on_provisional_changes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            protocol, feedback, guide, baseline, output = (root / name for name in (
                "policy.json", "feedback.json", "guide.md", "baseline.json", "application.json",
            ))
            clause = "Choose the primary category."
            guide.write_text(clause, encoding="utf-8")
            (root / "record.md").write_text("Both categories apply; choose B.\nFeedback remains open.", encoding="utf-8")

            def case(name, function="action", third="no", qualification="yes"):
                return {"id": name, "qualifications": {"A": qualification, "B": "yes"},
                        "third_competitor": third, "function": function}

            protocol.write_bytes(encode({
                "guide_clauses": [clause], "categories": ["A", "B"],
                "policies": [
                    {"id": "p1", "decisions": {"action": "A", "explanation": "B", "balanced": "A"}},
                    {"id": "p2", "decisions": {"action": "B", "explanation": "A", "balanced": "defer_rule"}},
                    {"id": "p3", "decisions": {"action": "B", "explanation": "B", "balanced": "defer_rule"}},
                ],
                "cases": [case("feedback"), case("feedback-open"), case("target"), case("third", third="yes"),
                          case("ineligible", qualification="no"), case("unknown", function="unknown"),
                          case("disagreement", function="explanation"), case("defer", function="balanced"),
                          case("unchanged"), case("missing")],
            }))
            feedback.write_bytes(encode([
                {"case_id": "feedback", "kind": "choose", "label": "B", "accepted_both_categories": True,
                 "record": {"path": "record.md", "excerpt": "choose B."}},
                {"case_id": "feedback-open", "kind": "unresolved",
                 "record": {"path": "record.md", "excerpt": "Feedback remains open."}},
            ]))
            old = {case_id: {"label": label, "reason": f"Original reason for {case_id}."}
                   for case_id, label in (("feedback", "C"), ("feedback-open", "A"), ("target", "A"),
                                          ("third", "C"), ("ineligible", "A"), ("unknown", "A"),
                                          ("disagreement", "A"), ("defer", "A"), ("unchanged", "B"), ("missing", None))}
            baseline.write_bytes(encode(old))
            result = self.run_cli("apply", root, protocol, feedback, guide, baseline, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = read(output)
            self.assertEqual(report["guide_state"], "candidate_only")
            self.assertEqual(report["remaining_candidates"], ["p2", "p3"])
            self.assertEqual(report["input_sha256"]["baseline"], digest(baseline.read_bytes()))
            rows = report["cases"]
            for case_id in ("feedback", "target"):
                row = rows[case_id]
                self.assertEqual(row["baseline"], old[case_id])
                self.assertEqual(row["label"], "B")
                self.assertIsNone(row["reason"])
                self.assertEqual(row["action"], "provisional_label")
                self.assertTrue(row["needs_reason_verification"])
            for case_id, decision in {
                "third": "third_competitor", "ineligible": "one_or_more_ineligible", "unknown": "function_unresolved",
                "disagreement": "policy_disagreement", "defer": "defer_rule", "unchanged": "same_label",
                "missing": "missing_baseline_label", "feedback-open": "feedback_unresolved",
            }.items():
                row = rows[case_id]
                self.assertEqual({key: row[key] for key in ("label", "reason")}, old[case_id])
                self.assertEqual(row["action"], "keep_baseline")
                self.assertEqual(row["decision"], decision)
                self.assertFalse(row["needs_reason_verification"])

            baseline.write_bytes(encode({"absent": {"label": "A", "reason": "Unmatched record."}}))
            rejected = self.run_cli("apply", root, protocol, feedback, guide, baseline, root / "rejected.json")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("absent", rejected.stderr)
            self.assertFalse((root / "rejected.json").exists())

    def test_evaluate_counts_repair_missing_and_unresolved_on_new_cases(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = {}
            for condition in ("A", "B", "C"):
                raw = f"Fixture prompt {condition}\n".encode()
                (root / f"{condition}.md").write_bytes(raw)
                prompts[condition] = digest(raw)
            (root / "report.json").write_bytes(encode({
                "status": "fixture", "development_case_ids": ["used-for-development"], "prompt_sha256": prompts,
            }))
            cohort, runs, output = (root / name for name in ("cohort.json", "runs.json", "evaluation.json"))
            cohort.write_bytes(encode({"labels": [0, 1], "cases": [
                {"id": "repair", "stratum": "target", "expected": 1},
                {"id": "open", "stratum": "target", "expected": None},
                {"id": "keep", "stratum": "preserve", "expected": 1},
            ]}))
            runs.write_bytes(encode([{"agent": "fixture", "slot": 1, "cohort_sha256": digest(cohort.read_bytes()),
                                     "conditions": {
                                         "A": {"prompt_sha256": prompts["A"], "labels": {"repair": 0, "keep": 1}},
                                         "B": {"prompt_sha256": prompts["B"], "labels": {"repair": 1, "keep": 1}},
                                         "C": {"prompt_sha256": prompts["C"], "labels": {"repair": 1}},
                                     }}]))
            result = self.run_cli("evaluate", root, cohort, runs, output)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = read(output)
            slot = report["agents"]["fixture"]["slots"][0]
            self.assertEqual(slot["baseline_outcomes_by_stratum"]["target"]["conditions"]["C"]["repaired_ids"],
                             ["repair"])
            self.assertEqual(slot["missing_ids_by_condition"]["C"], ["keep", "open"])
            self.assertEqual(report["unresolved_expectations_by_stratum"]["target"], 1)
            self.assertEqual(report["runs_sha256"], digest(runs.read_bytes()))
            (root / "C.md").write_bytes(b"changed")
            rejected = self.run_cli("evaluate", root, cohort, runs, root / "changed.json")
            self.assertNotEqual(rejected.returncode, 0)
            self.assertIn("prompt differs", rejected.stderr)
            self.assertFalse((root / "changed.json").exists())

    def test_publish_packages_exact_candidate_from_acceptance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            acceptance = root / "acceptance.json"
            references = {}
            for role, raw in (("base", b"base\n"), ("candidate", b"candidate\n"), ("evidence", b"{}\n")):
                name = f"{role}.txt"
                (root / name).write_bytes(raw)
                references[role] = {"path": name, "sha256": digest(raw)}
            acceptance.write_bytes(encode({
                "decision": "accept", "reviewer_kind": "human", "reviewer_id": "synthetic-reviewer",
                "revision_id": "test", "reason": "Test-only acceptance", **references,
            }))
            output = root / "output"
            result = self.run_cli("publish", root, output, "--acceptance", acceptance)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((output / "guide.md").read_bytes(), b"candidate\n")
            self.assertEqual((output / "previous-guide.md").read_bytes(), b"base\n")
            self.assertEqual(read(output / "manifest.json")["version"], references["candidate"]["sha256"])

    def test_publish_execution_packages_unchanged_guide_and_exact_reviewed_config(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def save(name, raw):
                (root / name).write_bytes(raw)
                return {"path": name, "sha256": digest(raw)}

            guide_raw = b"Keep the original guide.\r\n"
            guide = save("guide.md", guide_raw)
            config = {"agents": ["one", "two"], "allowed_labels": ["A", "B"]}
            base = save("base.json", encode(config))
            candidate_raw = encode({**config, "execution_instruction": "Verify the cited clause."})
            candidate = save("candidate.json", candidate_raw)
            wrong = save("wrong.json", encode({**config, "execution_instruction": "Use a different check."}))
            evidence = save("review.json", encode({"status": "version_bound_retest_review", "base": guide,
                "candidate": guide, "execution_config_sha256": {"base": base["sha256"],
                                                                  "candidate": candidate["sha256"]}}))
            acceptance = root / "acceptance.json"
            record = {"decision": "accept", "reviewer_kind": "human", "reviewer_id": "fixture-reviewer",
                      "revision_id": "execution-1", "reason": "Fixture decision", "guide": guide,
                      "base": base, "candidate": wrong, "evidence": evidence}
            output = root / "output"
            acceptance.write_bytes(encode(record))
            result = self.run_cli("publish", root, output, "--execution", "--acceptance", acceptance)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not match the accepted candidate config", result.stderr)
            self.assertFalse(output.exists())

            acceptance.write_bytes(encode({**record, "candidate": candidate}))
            result = self.run_cli("publish", root, output, "--execution", "--acceptance", acceptance)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((output / "guide.md").read_bytes(), guide_raw)
            self.assertEqual((output / "annotation-config.json").read_bytes(), candidate_raw)
            self.assertEqual(read(output / "manifest.json")["execution_config_sha256"], candidate["sha256"])
            save("cases.json", encode([{"id": "next", "task": "fixture", "text": "An example."}]))
            next_batch = root / "next-batch"
            result = self.run_cli("annotate-freeze", output / "guide.md", root / "cases.json",
                                  output / "annotation-config.json", next_batch)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((next_batch / "config.json").read_bytes(), candidate_raw)

    def test_publish_rejects_a_different_guide_from_a_version_bound_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            acceptance = root / "acceptance.json"
            references = {}
            for role, contents in (("base", b"base\n"), ("candidate", b"a changed candidate\n")):
                path = root / f"{role}.txt"
                path.write_bytes(contents)
                references[role] = {"path": path.name, "sha256": digest(contents)}
            reviewed = b"the previously reviewed candidate\n"
            evidence = root / "review.json"
            evidence.write_bytes(encode({"status": "version_bound_retest_review", "base": references["base"],
                "candidate": {"path": "reviewed.md", "sha256": digest(reviewed)}}))
            references["evidence"] = {"path": evidence.name, "sha256": digest(evidence.read_bytes())}
            record = {"decision": "accept", "reviewer_kind": "human", "reviewer_id": "fixture-reviewer",
                      "revision_id": "test", "reason": "Fixture acceptance", **references}
            acceptance.write_bytes(encode(record))
            output = root / "output"
            result = self.run_cli("publish", root, output, "--acceptance", acceptance)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("does not match the accepted candidate guide", result.stderr)
            self.assertFalse(output.exists())
            (root / "candidate.txt").write_bytes(reviewed)
            record["candidate"]["sha256"] = digest(reviewed)
            acceptance.write_bytes(encode(record))
            result = self.run_cli("publish", root, output, "--acceptance", acceptance)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((output / "guide.md").read_bytes(), reviewed)
