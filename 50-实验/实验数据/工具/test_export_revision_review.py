import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from export_revision_review import export_accepted, delivery_status, attribution_decision, cross_model_decision
from replay_diagnostic_selection import digest, encode, read


class DeliveryTests(unittest.TestCase):
    def test_regression_in_one_model_holds_shared_candidate(self):
        stable = {"id": "x", "reference": 1, "old": 1, "new": 1, "outcome": "stayed_correct"}
        regressed = {**stable, "new": 0, "outcome": "regressed"}
        result = cross_model_decision({"rows": {"x": {"qwen35": stable, "qwen25": regressed}}}, (0, 1))
        self.assertEqual(result["decision"], "hold_for_regression_review")
        self.assertEqual(result["regressed_ids_by_model"], {"qwen35": [], "qwen25": ["x"]})

    def test_cross_model_summary_rejects_incorrect_outcome(self):
        stable = {"id": "x", "reference": 1, "old": 1, "new": 1, "outcome": "stayed_correct"}
        with self.assertRaisesRegex(ValueError, "paired"):
            cross_model_decision({"rows": {"x": {"qwen35": stable, "qwen25": {**stable, "new": 0}}}}, (0, 1))

    def test_new_zero_event_pool_does_not_clear_prior_reason_regression(self):
        earlier = {"models": {"model": {"regressed_ids": ["x"], "fixed_ids": []}}}
        later = {"regressions": [], "fixes": []}
        decision = attribution_decision(earlier, later)
        self.assertEqual(decision["decision"], "hold_for_regression_review")
        self.assertEqual(decision["prior_reason_regressions"], {"model": ["x"]})
        self.assertEqual(decision["prospective_reason_regressions"], [])

    def test_zero_event_pools_still_require_verification(self):
        earlier = {"models": {"model": {"regressed_ids": [], "fixed_ids": []}}}
        self.assertEqual(attribution_decision(earlier, {"regressions": [], "fixes": []})["decision"],
                         "verification_required")
    def test_development_decisions_keep_the_base_guide(self):
        for decision in ("policy_boundary_unresolved", "hold_for_regression_review", "verification_required"):
            self.assertEqual(delivery_status([decision]), "base_guide")

    def test_multiple_queues_cannot_hide_a_hold(self):
        self.assertEqual(delivery_status(["verification_required", "hold_for_regression_review"]), "base_guide")

    def test_unknown_or_empty_decisions_are_rejected(self):
        for inputs in ([], ["approved"]):
            with self.assertRaises(ValueError):
                delivery_status(inputs)

    def test_exports_exact_candidate_and_preserves_base(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            acceptance = self.acceptance(root)
            output = root / "output"
            export_accepted(root, acceptance, output)
            self.assertEqual((output / "guide.md").read_bytes(), (root / "candidate.md").read_bytes())
            self.assertEqual((root / "base.md").read_bytes(), b"base\n")
            self.assertEqual(read(output / "manifest.json")["previous_version"], digest(b"base\n"))

    def test_rejects_changed_candidate_and_nonhuman_review(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            acceptance = self.acceptance(root)
            (root / "candidate.md").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                export_accepted(root, acceptance, root / "changed")
            (root / "candidate.md").write_bytes(b"candidate\n")
            record = read(acceptance)
            record["reviewer_kind"] = "agent"
            acceptance.write_bytes(encode(record))
            with self.assertRaises(ValueError):
                export_accepted(root, acceptance, root / "agent")
            self.assertFalse((root / "changed").exists())
            self.assertFalse((root / "agent").exists())

    def acceptance(self, root):
        for name, content in (("base.md", b"base\n"), ("candidate.md", b"candidate\n"),
                              ("evidence.json", b"{}\n")):
            (root / name).write_bytes(content)
        acceptance = root / "acceptance.json"
        acceptance.write_bytes(encode({
            "decision": "accept", "reviewer_kind": "human", "reviewer_id": "test-reviewer",
            "reason": "Test-only approval", "revision_id": "test-revision",
            **{role: {"path": name, "sha256": digest((root / name).read_bytes())}
               for role, name in (("base", "base.md"), ("candidate", "candidate.md"),
                                  ("evidence", "evidence.json"))},
        }))
        return acceptance
