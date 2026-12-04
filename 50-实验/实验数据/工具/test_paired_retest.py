from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import URLError

from annotate_local_batch import digest, encode
from paired_retest import freeze_pair, run_pair
from prepare_retest_review import prepare_review


class FakeOpener:
    def __init__(self, labels):
        self.labels = iter(labels)
        self.sent = []

    def open(self, request, timeout):
        self.sent.append(json.loads(request.data))
        label = next(self.labels)
        if label is None:
            raise URLError("no response")
        payload = label if isinstance(label, dict) else {"label": label, "reason": "Test reason", "quote": None}
        content = json.dumps(payload)
        body = BytesIO(encode({"choices": [{"message": {"content": content}}]}))
        body.status = 200
        return body


class PairedRetestTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.old = self.write("old.md", b"Original rules")
        self.new = self.write("new.md", b"Candidate rules")
        self.records = [{"id": i, "task": "social", "text": f"Text {i}"} for i in "abc"]
        self.cases = self.write("cases.json", encode(self.records))
        self.config = self.write("config.json", encode({"agents": ["one", "two"], "allowed_labels": [0, 1]}))
        self.endpoints = self.write("endpoints.json", encode({
            name: {"url": f"http://127.0.0.1:{8000 + i}/v1/chat/completions", "model": name}
            for i, name in enumerate(("one", "two"))
        }))
        self.pool = [{key: row[key] for key in ("id", "text")} for row in self.records]
        self.ranking = {"orders": {"automatic_impact": ["c", "a"]}, "budget": 2,
                        "input_sha256": {"pool": digest(encode(self.pool))}}
        self.rank_path = self.write("rank.json", encode(self.ranking))
        self.frozen = self.root / "frozen"
        self.output = self.root / "output"

    def write(self, filename, contents):
        path = self.root / filename
        path.write_bytes(contents)
        return path

    def freeze(self, **extra):
        return freeze_pair(self.old, self.new, self.cases, self.config, self.rank_path,
                           "automatic_impact", self.frozen, **extra)

    def test_frozen_order_and_full_pairs_include_missing_outputs(self):
        self.freeze()
        opener = FakeOpener([0, 0, 1, 0, 1, None, 1, 0])
        run_pair(self.frozen, self.endpoints, self.output, opener=opener)
        pairs = json.loads((self.output / "pairs.json").read_bytes())
        self.assertEqual([(r["id"], r["agent"]) for r in pairs], [("c", "one"), ("c", "two"), ("a", "one"), ("a", "two")])
        self.assertEqual([(r["old"]["label"], r["new"]["label"], r["new"]["status"]) for r in pairs],
                         [(0, 1, "ok"), (0, None, "missing"), (1, 1, "ok"), (0, 0, "ok")])
        self.assertEqual(len(opener.sent), 8)
        self.assertEqual([r["messages"][1]["content"] for r in opener.sent[:4]],
                         [r["messages"][1]["content"] for r in opener.sent[4:]])
        self.assertEqual([r["model"] for r in opener.sent[:4]], [r["model"] for r in opener.sent[4:]])
        self.assertEqual(opener.sent[0]["messages"][0]["content"], "Original rules")
        self.assertEqual(opener.sent[4]["messages"][0]["content"], "Candidate rules")
        manifest = json.loads((self.output / "manifest.json").read_bytes())
        self.assertEqual(manifest["pairs_sha256"], digest((self.output / "pairs.json").read_bytes()))
        for name, artifact_hash in manifest["artifacts"].items():
            self.assertEqual(digest((self.output / name).read_bytes()), artifact_hash)
        self.assertEqual(manifest["frozen_manifest_sha256"], digest((self.frozen / "manifest.json").read_bytes()))

    def test_candidate_tamper_is_rejected_before_any_requests(self):
        self.freeze()
        request = next((self.frozen / "new" / "requests").glob("*.json"))
        request.write_bytes(request.read_bytes() + b" ")
        opener = FakeOpener([])
        with self.assertRaisesRegex(ValueError, "artifact"):
            run_pair(self.frozen, self.endpoints, self.output, opener=opener)
        self.assertEqual(opener.sent, [])
        self.assertFalse(self.output.exists())

    def test_review_exposes_response_and_guide_evidence_issues_without_losing_valid_label(self):
        self.config.write_bytes(encode({"agents": ["one", "two"], "allowed_labels": [0, 1],
                                        "ask_guide_clauses": True}))
        self.freeze()
        malformed_reason = {"label": 1, "reason": None, "quote": "Invented quote",
                            "guide_clauses": ["Invented clause", "Another invented clause"]}
        run_pair(self.frozen, self.endpoints, self.output, opener=FakeOpener([0] * 4 + [malformed_reason, 0, 0, 0]))
        pairs = json.loads((self.output / "pairs.json").read_bytes())
        self.assertEqual(pairs[0]["new"]["issues"], ["missing_reason", "non_verbatim_quote"])
        self.assertEqual(pairs[0]["new"]["guide_evidence_issues"], ["non_verbatim_guide_clause"] * 2)
        refs = self.write("refs.json", encode({"frozen_manifest_sha256": digest((self.frozen / "manifest.json").read_bytes()),
            "reference_source": "Fixture", "labels": [0, 1], "cases": [
                {"id": "c", "stratum": "target", "expected": 1}, {"id": "a", "stratum": "preserve", "expected": 0}
            ]}))
        report = prepare_review(self.root, self.old, self.new, self.frozen, self.output, refs)
        case = report["score"]["agents"]["one"]["cases"]["c"]
        self.assertEqual(case["transition"], "fixed")
        self.assertEqual(case["new_issues"], ["missing_reason", "non_verbatim_quote"])
        self.assertEqual(case["new_guide_evidence_issues"], ["non_verbatim_guide_clause"] * 2)

    def test_execution_only_retest_keeps_guide_and_changes_candidate_instruction(self):
        self.new.write_bytes(self.old.read_bytes())
        instruction = "Check whether the source actually supports the rationale."
        config = json.loads(self.config.read_bytes())
        candidate_config = self.write("candidate-config.json", encode({**config, "execution_instruction": instruction}))
        manifest = self.freeze(candidate_config=candidate_config)
        self.assertEqual(manifest["input_sha256"]["old_guide"], manifest["input_sha256"]["new_guide"])
        self.assertEqual(manifest["input_sha256"]["candidate_config"], digest(candidate_config.read_bytes()))
        opener = FakeOpener([0] * 8)
        run_pair(self.frozen, self.endpoints, self.output, opener=opener)
        for old, new in zip(opener.sent[:4], opener.sent[4:], strict=True):
            self.assertEqual(old["messages"][0], new["messages"][0])
            before, after = [json.loads(body["messages"][1]["content"]) for body in (old, new)]
            self.assertEqual(after.pop("instruction"), before.pop("instruction") + "\n" + instruction)
            self.assertEqual(after, before)
        references = self.write("references.json", encode({
            "frozen_manifest_sha256": digest((self.frozen / "manifest.json").read_bytes()),
            "reference_source": "Fixture expectations", "labels": [0, 1], "cases": [
                {"id": "c", "stratum": "target", "expected": 0},
                {"id": "a", "stratum": "preserve", "expected": 0},
            ],
        }))
        review = prepare_review(self.root, self.old, self.new, self.frozen, self.output, references)
        self.assertEqual(review["execution_config_sha256"], {
            "base": digest(self.config.read_bytes()), "candidate": digest(candidate_config.read_bytes()),
        })

    def test_execution_only_retest_rejects_other_changed_inputs(self):
        config = json.loads(self.config.read_bytes())
        candidate_config = self.write("candidate-config.json", encode({**config, "execution_instruction": "Check source."}))
        with self.assertRaisesRegex(ValueError, "same guide"):
            self.freeze(candidate_config=candidate_config)
        self.new.write_bytes(self.old.read_bytes())
        candidate_config.write_bytes(encode({**config, "allowed_labels": [0, 2],
                                             "execution_instruction": "Check source."}))
        with self.assertRaisesRegex(ValueError, "only change execution_instruction"):
            self.freeze(candidate_config=candidate_config)
        self.assertFalse(self.frozen.exists())

    def test_original_pool_bytes_verify_with_explicit_pool_file(self):
        pool = self.write("raw-pool.json", json.dumps(self.pool, separators=(",", ":")).encode())
        self.ranking["input_sha256"]["pool"] = digest(pool.read_bytes())
        self.rank_path.write_bytes(encode(self.ranking))
        with self.assertRaisesRegex(ValueError, "pool"):
            self.freeze()
        self.assertFalse(self.frozen.exists())
        self.freeze(pool=pool)
        self.assertEqual((self.frozen / "pool.json").read_bytes(), pool.read_bytes())

    def test_explicit_hashed_pool_can_be_a_subset_of_source_cases(self):
        pool = self.write("raw-pool.json", encode([self.pool[2], self.pool[0]]))
        self.ranking["input_sha256"]["pool"] = digest(pool.read_bytes())
        self.rank_path.write_bytes(encode(self.ranking))
        self.freeze(pool=pool)
        selected = json.loads((self.frozen / "old/cases.json").read_bytes())
        self.assertEqual([row["id"] for row in selected], ["c", "a"])

    def test_rejects_queue_with_duplicate_or_unknown_ids(self):
        for order in (["c", "c"], ["c", "missing"]):
            self.ranking["orders"]["automatic_impact"] = order
            self.rank_path.write_bytes(encode(self.ranking))
            with self.assertRaisesRegex(ValueError, "queue"):
                self.freeze()
            self.assertFalse(self.frozen.exists())
