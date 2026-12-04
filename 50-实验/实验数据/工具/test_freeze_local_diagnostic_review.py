import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from freeze_local_diagnostic_review import VARIANTS, freeze


def draft(path, contents):
    path.write_text(json.dumps(contents), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


class LocalDiagnosticFreezeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.args = SimpleNamespace(trial=root, corpus=root / "corpus.json", guide=root / "guide.md",
                                    signals=root / "signals.json", output=root / "frozen")
        self.args.guide.write_text("clause", encoding="utf-8")
        guide_hash = hashlib.sha256(self.args.guide.read_bytes()).hexdigest()
        corpus_hash = draft(self.args.corpus, [{"content": s} for s in ("wording", "another", "missing")])
        draft(self.args.signals, {"0": {"request_id": "0--zero_first", "comment_span": "word",
                                       "reason_span": "reason", "guide_span": "clause"}})
        cases = [{"id": i} for i in ("0", "1", "2")]
        draft(root / "prespec.json", {
            "status": "development", "budget_per_arm": 1, "seed": "test", "cases": cases,
            "instruction_by_variant": dict(zip(VARIANTS, ("0 or 1", "1 or 0"))),
            "input_sha256": {"guide": guide_hash, "corpus": corpus_hash},
        })
        for variant, order, labels in zip(VARIANTS, ("0 or 1", "1 or 0"), (["0", "0", None], ["0", "1", "1"])):
            folder = root / variant
            folder.mkdir()
            preset = draft(folder / "preset.json", {"instruction": order, "cases": cases, "patch": ""})
            draft(folder / "old.json", {
                "stage": "old",
                "manifest": {"guide_sha256": guide_hash, "corpus_sha256": corpus_hash, "preset_sha256": preset},
                "records": {str(i): {"status": "valid" if label is not None else "missing",
                                     "label": int(label) if label is not None else None,
                                     "reason": "reason"} for i, label in enumerate(labels)},
            })

    def test_pair_disagreement_and_evidence_are_scored_on_the_same_usable_pool(self):
        freeze(self.args)
        manifest = json.loads((self.args.output / "manifest.json").read_bytes())
        packet = json.loads((self.args.output / "review-packet.json").read_bytes())
        self.assertEqual(manifest["arm_order"], {"disagreement": ["1"], "clause_evidence": ["0"]})
        self.assertEqual(manifest["excluded_invalid_pair"], {"2": ["missing", "valid"]})
        self.assertEqual(manifest["baseline_disagreement_count"], 1)
        self.assertEqual(set(packet["items"][0]), {"review_id", "text", "responses"})
        self.assertEqual(set(packet["items"][0]["responses"][0]), {"label", "reason", "evidence"})

    def test_changed_runtime_cannot_be_compared(self):
        path = self.args.trial / "one_first/old.json"
        result = json.loads(path.read_bytes())
        result["manifest"]["unknown_setting"] = True
        draft(path, result)
        with self.assertRaisesRegex(ValueError, "runtime or model"):
            freeze(self.args)
        self.assertFalse(self.args.output.exists())


if __name__ == "__main__":
    unittest.main()
