import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from compile_guide_edits import compile_candidate


class GuideEditsTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.guide = self.root / "guide.md"
        self.original = "\ufeff# 指南\r\n\r\n规则一\r\n保留旧例 \n规则二\n末尾".encode("utf-8")
        self.guide.write_bytes(self.original)
        self.evidence = self.root / "feedback.md"
        self.evidence.write_bytes(b"reviewed observation\n")
        self.proposal = self.root / "proposal.json"
        self.output = self.root / "output" / "revision"
        self.spec = {
            "revision_id": "r2",
            "guide": "guide.md",
            "guide_sha256": hashlib.sha256(self.original).hexdigest(),
            "edits": [
                {"anchor": "规则二", "replacement": "规则二修订"},
                {"anchor": "规则一\r\n", "replacement": "规则一修订\r\n规则二\r\n"},
            ],
            "evidence": [
                {"path": "feedback.md", "sha256": hashlib.sha256(self.evidence.read_bytes()).hexdigest()},
            ],
        }

    def compile(self):
        self.proposal.write_text(json.dumps(self.spec, ensure_ascii=False), encoding="utf-8")
        return compile_candidate(self.root, self.proposal, self.output)

    def test_edits_original_spans_and_preserves_surrounding_bytes(self):
        manifest = self.compile()

        expected = "\ufeff# 指南\r\n\r\n规则一修订\r\n规则二\r\n保留旧例 \n规则二修订\n末尾"
        self.assertEqual((self.output / "candidate-guide.md").read_bytes(), expected.encode("utf-8"))
        self.assertEqual(self.guide.read_bytes(), self.original)
        diff = (self.output / "guide.diff").read_bytes().decode("utf-8")
        self.assertTrue(diff.startswith("--- a/guide.md\n+++ b/guide.md\n"))
        self.assertIn("-规则一\r\n+规则一修订\r\n+规则二\r\n", diff)
        self.assertIn("-规则二\n+规则二修订\n", diff)
        self.assertIn(" 末尾\n\\ No newline at end of file\n", diff)
        self.assertEqual(
            {file.name for file in self.output.iterdir()},
            {"candidate-guide.md", "guide.diff", "manifest.json"},
        )
        self.assertEqual(manifest, json.loads((self.output / "manifest.json").read_bytes()))
        self.assertEqual(manifest["revision_id"], "r2")
        self.assertEqual(manifest["status"], "candidate_only")
        self.assertEqual(manifest["guide_sha256"], self.spec["guide_sha256"])
        self.assertEqual(manifest["proposal_sha256"], hashlib.sha256(self.proposal.read_bytes()).hexdigest())
        self.assertEqual(manifest["candidate_guide_sha256"], hashlib.sha256(expected.encode("utf-8")).hexdigest())
        self.assertEqual(manifest["evidence"], self.spec["evidence"])

    def test_refuses_ambiguous_missing_overlapping_or_unchanged_edits(self):
        for anchors, reason in [
            (["规则"], "ambiguous"),
            (["missing"], "missing"),
            (["规则一", "规则一\r\n"], "overlap"),
            (["规则一"], "unchanged"),
        ]:
            with self.subTest(reason=reason):
                self.spec["edits"] = [
                    {"anchor": anchor, "replacement": anchor if reason == "unchanged" else "edited"}
                    for anchor in anchors
                ]
                with self.assertRaisesRegex(ValueError, reason):
                    self.compile()
                self.assertFalse(self.output.exists())

    def test_refuses_changed_evidence_or_guide(self):
        self.evidence.write_bytes(b"changed observation\n")
        with self.assertRaisesRegex(ValueError, "Evidence digest"):
            self.compile()
        self.assertFalse(self.output.exists())

        self.guide.write_bytes(self.original + b"\n")
        with self.assertRaisesRegex(ValueError, "Guide digest"):
            self.compile()
        self.assertFalse(self.output.exists())

    def test_refuses_absolute_source_paths(self):
        self.spec["evidence"][0]["path"] = str(self.evidence)
        with self.assertRaisesRegex(ValueError, "workspace-relative"):
            self.compile()
        self.assertFalse(self.output.exists())

    def test_refuses_existing_destination(self):
        self.output.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.compile()
        self.assertEqual(list(self.output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
