import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from urllib.error import URLError

from start_haiscope_session import start_session
from test_annotate_local_batch import FakeOpener, response


class StartSessionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.guide = root / "guide.md"
        self.clause = "标注指南的一条规则。"
        self.guide.write_bytes(("\ufeff# 指南 v1\r\n" + self.clause + "\r\n# 其他条文\r\n").encode("utf-8"))
        self.cases = root / "cases.json"
        self.cases.write_text(json.dumps([{"id": "c1", "task": "t", "text": "原始文本"}],
                                         ensure_ascii=False), encoding="utf-8")
        self.config = root / "config.json"
        self.config.write_text(json.dumps({"agents": ["a", "b"], "allowed_labels": [0, 1],
                                           "ask_guide_clauses": True}), encoding="utf-8")
        self.endpoints = root / "endpoints.json"
        self.endpoints.write_text(json.dumps({
            agent: {"url": "http://localhost:8080/v1/chat/completions", "model": agent}
            for agent in ("a", "b")
        }), encoding="utf-8")
        self.output = root / "session"

    def outcome(self, label):
        return response(json.dumps({"label": label, "reason": "检查了条文", "quote": "原始",
                                    "guide_clauses": [self.clause]}))

    def start(self, opener, **kwargs):
        return start_session(self.guide, self.cases, self.config, self.endpoints, self.output,
                             opener=opener, **kwargs)

    def read(self, relative_path):
        return json.loads((self.output / relative_path).read_bytes())

    def test_starts_review_from_raw_cases_with_two_agents_and_copies_the_full_guide(self):
        opener = FakeOpener([self.outcome(0), self.outcome(1)])
        manifest = self.start(opener)

        self.assertEqual(manifest, self.read("manifest.json"))
        self.assertEqual(manifest["status"], "awaiting_review")
        expected_files = {"frozen/guide.md", "frozen/cases.json", "batch/annotations.json",
                          "triage.json", "delivery/guide.md", "findings.json", "feedback.json"}
        self.assertTrue(expected_files <= manifest["artifacts"].keys())
        for name, sha256 in manifest["artifacts"].items():
            path = self.output / name
            self.assertTrue(path.resolve().is_relative_to(self.output.resolve()))
            self.assertNotIn("\\", name)
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), sha256)
        for path in ("frozen/guide.md", "delivery/guide.md"):
            self.assertEqual((self.output / path).read_bytes(), self.guide.read_bytes())
        self.assertEqual((self.output / "frozen/cases.json").read_bytes(), self.cases.read_bytes())
        for path in ("findings.json", "feedback.json"):
            self.assertEqual(self.read(path), [])

        self.assertEqual(len(opener.requests), 2)
        self.assertEqual([json.loads(body)["model"] for _, _, body in opener.requests], ["a", "b"])
        self.assertEqual([row["label"] for row in self.read("batch/annotations.json")], [0, 1])
        triage = self.read("triage.json")
        self.assertEqual([row["id"] for row in triage["review_queue"]], ["c1"])
        self.assertEqual(triage["patterns"][0]["guide_clause"], self.clause)

    def test_validates_all_inputs_and_endpoints_before_creating_any_output(self):
        for path, data in ((self.cases, b"[]"), (self.config, b"{}"), (self.guide, b" "),
                           (self.endpoints, b'{"a":{"url":"http://outside.invalid/chat/completions",'
                                            b'"model":"a"},"b":{"url":"http://localhost/chat/completions",'
                                            b'"model":"b"}}')):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(data)
                opener = FakeOpener([])
                try:
                    with self.assertRaises(ValueError):
                        self.start(opener)
                finally:
                    path.write_bytes(original)
                self.assertEqual(opener.requests, [])
                self.assertFalse(self.output.exists())
        with self.assertRaises(ValueError):
            self.start(FakeOpener([]), timeout=0)
        self.assertFalse(self.output.exists())

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        marker = self.output / "keep.txt"
        marker.write_text("original", encoding="utf-8")
        opener = FakeOpener([])
        with self.assertRaises(FileExistsError):
            self.start(opener)
        self.assertEqual(list(self.output.iterdir()), [marker])
        self.assertEqual(marker.read_text(encoding="utf-8"), "original")
        self.assertEqual(opener.requests, [])

    def test_interruption_keeps_attempts_without_publishing_a_session(self):
        class InterruptedOpener(FakeOpener):
            def open(self, request, timeout):
                if self.requests:
                    raise KeyboardInterrupt
                return super().open(request, timeout)

        opener = InterruptedOpener([self.outcome(0)])
        with self.assertRaises(KeyboardInterrupt):
            self.start(opener)
        events = [json.loads(line) for line in
                  (self.output / "batch/request_events.jsonl").read_bytes().splitlines()]
        self.assertEqual([(row["event"], row["agent"]) for row in events],
                         [("attempt", "a"), ("result", "a"), ("attempt", "b")])
        self.assertTrue((self.output / "batch" / events[1]["response_path"]).is_file())
        self.assertFalse((self.output / "manifest.json").exists())

    def test_missing_response_is_reported_without_retry(self):
        opener = FakeOpener([URLError("offline"), self.outcome(1)])
        manifest = self.start(opener)

        self.assertEqual(len(opener.requests), 2)
        self.assertEqual(manifest["status"], "awaiting_review")
        self.assertEqual(self.read("triage.json")["requests_by_status"], {"missing": 1, "ok": 1})


if __name__ == "__main__":
    unittest.main()
