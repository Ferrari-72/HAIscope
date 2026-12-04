from pathlib import Path
import tempfile
import unittest

from compile_guide_revision import compile_revision
from replay_diagnostic_selection import digest, encode


class GuideRevisionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.guide = self.root / "guide.md"
        self.guide.write_bytes(b"first\r\nclause")
        (self.root / "feedback.md").write_text("case excerpt", encoding="utf-8")
        self.proposal = self.root / "proposal.json"
        self.spec = {
            "id": "test", "guide": "guide.md", "guide_sha256": digest(self.guide.read_bytes()),
            "clauses": ["clause"], "patch": "Add one rule.", "behavior": "behavior",
            "trigger": "trigger", "exceptions": "exception", "preserve": "preserve", "status": "candidate",
            "evidence": [{"path": "feedback.md", "excerpt": "case excerpt"}],
        }

    def compile(self):
        self.proposal.write_bytes(encode(self.spec))
        return compile_revision(self.root, self.proposal)

    def test_compilation_matches_normalized_prompt_and_preserves_frozen_bytes(self):
        original = self.guide.read_bytes()
        candidate, diff, manifest = self.compile()
        self.assertEqual(candidate, "first\nclause\nAdd one rule.")
        self.assertEqual(self.guide.read_bytes(), original)
        self.assertIn("-clause\n\\ No newline at end of file", diff)
        self.assertIn("+Add one rule.\n\\ No newline at end of file", diff)
        self.assertEqual(manifest["system_prompt_sha256"]["candidate"], digest(candidate.encode("utf-8")))
        self.assertEqual(manifest["local_pair_audits"], [])

    def test_rejects_a_changed_guide_and_invented_excerpts(self):
        self.spec["evidence"][0]["excerpt"] = "missing"
        with self.assertRaisesRegex(ValueError, "excerpt differs"):
            self.compile()
        self.guide.write_bytes(b"clause changed")
        with self.assertRaisesRegex(ValueError, "digest"):
            self.compile()

    def test_rejects_multiple_added_lines(self):
        self.spec["patch"] = "first addition\nsecond addition"
        with self.assertRaisesRegex(ValueError, "one nonempty line"):
            self.compile()


if __name__ == "__main__":
    unittest.main()
