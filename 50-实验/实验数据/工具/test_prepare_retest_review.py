"""Check that a retest review binds evidence to the exact guide versions."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from prepare_retest_review import prepare_review
from replay_diagnostic_selection import digest, encode


class PrepareRetestReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        for folder in ("frozen", "run"):
            (self.workspace / folder).mkdir()
        self.base = self.write("base.md", b"Original guide\r\n")
        self.candidate = self.write("candidate.md", b"Candidate guide\r\n")
        cases = [
            {"id": "repair", "stratum": "target", "expected": 1},
            {"id": "regression", "stratum": "neighbor", "expected": 1},
            {"id": "unavailable", "stratum": "preserve", "expected": 1},
            {"id": "reason-only", "stratum": "preserve", "expected": 1},
        ]
        frozen = {"case_ids": [row["id"] for row in cases], "agents": ["agent-a"], "method": "scope",
                  "input_sha256": {"old_guide": digest(self.base.read_bytes()),
                                   "new_guide": digest(self.candidate.read_bytes())}}
        frozen_raw = encode(frozen)
        self.write("frozen/manifest.json", frozen_raw)
        pairs = []
        for case, (before, after) in zip(cases, ((0, 1), (1, 0), (1, None), (1, 1)), strict=True):
            pairs.append({"id": case["id"], "agent": "agent-a",
                          "old": {"label": before, "status": "ok", "reason": "Old reason"},
                          "new": {"label": after, "status": "missing" if after is None else "ok",
                                  "reason": None if after is None else "New reason"}})
        pair_raw = encode(pairs)
        self.write("run/pairs.json", pair_raw)
        self.write("run/manifest.json", encode({**frozen, "frozen_manifest_sha256": digest(frozen_raw),
                                                "pairs_sha256": digest(pair_raw)}))
        self.write("references.json", encode({"frozen_manifest_sha256": digest(frozen_raw),
                   "reference_source": "test fixture", "labels": [0, 1], "cases": cases}))

    def write(self, name, raw):
        path = self.workspace / name
        path.write_bytes(raw)
        return path

    def prepare(self):
        return prepare_review(self.workspace, self.base, self.candidate, Path("frozen"), Path("run"),
                              Path("references.json"))

    def test_preserves_repair_regression_and_missing_correct_replacement(self):
        result = self.prepare()
        self.assertEqual(result["base"], {"path": "base.md", "sha256": digest(self.base.read_bytes())})
        self.assertEqual(result["candidate"]["path"], "candidate.md")
        self.assertEqual(result["receipts"]["pairs"]["path"], "run/pairs.json")
        self.assertEqual(result["score_sha256"], digest(encode(result["score"])))
        groups = result["score"]["agents"]["agent-a"]["by_stratum"]
        self.assertEqual(groups["target"]["repaired_ids"], ["repair"])
        self.assertEqual(groups["neighbor"]["regressed_ids"], ["regression"])
        self.assertEqual(groups["preserve"]["preserve_unavailable_ids"], ["unavailable"])
        self.assertEqual(groups["preserve"]["regressed_ids"], [])
        self.assertTrue(result["score"]["requires_independent_reason_review"])
        self.assertNotIn("decision", result)

    def test_rejects_candidate_with_different_bytes(self):
        self.candidate.write_bytes(b"Candidate guide\n")
        with self.assertRaisesRegex(ValueError, "candidate.*frozen"):
            self.prepare()

    def test_reason_review_keeps_same_label_regression_separate(self):
        pair_hash = digest((self.workspace / "run/pairs.json").read_bytes())
        raw = encode({"pairs_sha256": pair_hash, "reviewer_id": "reviewer-a", "source": "Source audit",
                      "judgments": [
            {"id": "repair", "agent": "agent-a", "old": "unsupported", "new": "supported"},
            {"id": "reason-only", "agent": "agent-a", "old": "supported", "new": "unsupported"},
            {"id": "unavailable", "agent": "agent-a", "old": "supported", "new": None},
        ]})
        reason_path = self.write("reasons.json", raw)
        report = prepare_review(self.workspace, self.base, self.candidate, Path("frozen"), Path("run"),
                                Path("references.json"), reason_review=reason_path)
        self.assertEqual(report["receipts"]["reason_review"]["sha256"], digest(raw))
        self.assertEqual(report["score"]["agents"]["agent-a"]["by_stratum"]["preserve"]["regressed_ids"], [])
        groups = report["score"]["reason_review"]["agents"]["agent-a"]
        self.assertEqual(groups["target"]["repaired_ids"], ["repair"])
        self.assertEqual(groups["preserve"]["same_label_regressed_ids"], ["reason-only"])
        self.assertEqual(groups["preserve"]["unavailable_ids"], ["unavailable"])
        self.assertEqual(groups["neighbor"]["unreviewed_ids"], ["regression"])

        reason_path.write_bytes(raw.replace(pair_hash.encode(), b"0" * 64))
        with self.assertRaisesRegex(ValueError, "paired outputs"):
            prepare_review(self.workspace, self.base, self.candidate, Path("frozen"), Path("run"),
                           Path("references.json"), reason_review=reason_path)

    def test_criteria_distinguish_observed_regression_from_insufficient_coverage(self):
        policy = {"target_metric": "label", "min_target_repairs_per_agent": 1,
                  "min_protection_pairs_per_stratum_per_agent": 1,
                  "max_label_regressions_per_agent": 0, "max_reason_regressions_per_agent": None}
        raw = encode(policy)
        criteria = self.write("criteria.json", raw)

        def review():
            return prepare_review(self.workspace, self.base, self.candidate, Path("frozen"), Path("run"),
                                  Path("references.json"), criteria=criteria)

        result = review()
        self.assertEqual(result["receipts"]["criteria"]["sha256"], digest(raw))
        assessment = result["adoption_assessment"]
        self.assertEqual(assessment["status"], "reconsider_revision")
        self.assertEqual(assessment["agents"]["agent-a"]["label_regressions"], 1)

        criteria.write_bytes(encode({**policy, "max_label_regressions_per_agent": 1,
                                     "max_reason_regressions_per_agent": 0}))
        self.assertEqual(review()["adoption_assessment"]["status"], "needs_more_evidence")

        criteria.write_bytes(encode({**policy, "max_label_regressions_per_agent": 1}))
        self.assertEqual(review()["adoption_assessment"]["status"], "ready_for_human_decision")

    def test_rejects_exact_candidate_outside_workspace(self):
        with TemporaryDirectory() as directory:
            outside = Path(directory) / "candidate.md"
            outside.write_bytes(self.candidate.read_bytes())
            with self.assertRaisesRegex(ValueError, "outside the workspace"):
                prepare_review(self.workspace, self.base, outside, Path("frozen"), Path("run"),
                               Path("references.json"))
