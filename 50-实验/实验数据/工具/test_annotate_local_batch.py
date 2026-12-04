from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError, URLError

import annotate_local_batch as tool
from prepare_diagnostic_observations import prepare


def response(content):
    return json.dumps({"choices": [{"message": {"content": content}}]}).encode("utf-8")


class FakeOpener:
    def __init__(self, outcomes):
        self.outcomes = iter(outcomes)
        self.requests = []

    def open(self, request, timeout):
        self.requests.append((request.full_url, request.get_method(), request.data))
        outcome = next(self.outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        body = BytesIO(outcome)
        body.status = 200
        return body


class LocalBatchTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.guide = self.root / "guide.md"
        self.clause = "Use literal words.\r\n保留原文。"
        self.guide.write_bytes(b"\xef\xbb\xbf" + self.clause.encode("utf-8"))
        self.cases = self.write_json("cases.json", [
            {"id": "case-1", "task": "task-A", "text": "甲\r\n乙"},
            {"id": "case-2", "task": "task-B", "text": "丙"},
        ])
        self.config = self.write_json("config.json", {
            "agents": ["a", "b"], "allowed_labels": ["positive", 1], "ask_guide_clauses": True,
        })
        self.endpoint_data = {
            "a": {"url": "http://localhost:8000/v1/chat/completions", "model": "local-a"},
            "b": {"url": "http://127.0.0.1:9000/v1/chat/completions", "model": "local-b"},
        }
        self.endpoints = self.write_json("endpoints.json", self.endpoint_data)
        self.bundle = self.root / "frozen"
        self.output = self.root / "result"

    def write_json(self, filename, value):
        location = self.root / filename
        location.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        return location

    def read_json(self, root, filename):
        return json.loads((root / filename).read_bytes())

    def freeze(self):
        tool.freeze(self.guide, self.cases, self.config, self.bundle)

    def test_parses_a_single_fenced_model_object_and_rejects_extra_prose(self):
        body = '{"label": 0, "reason": "Plain text", "quote": null}'
        obj, status, issue = tool.model_body(200, response(f"```json\n{body}\n```"), None)
        self.assertEqual((obj, status, issue), (json.loads(body), "ok", None))
        self.assertEqual(tool.model_body(200, response(f"Here it is.\n```json\n{body}\n```"), None),
                         (None, "invalid", "invalid_response"))

    def test_records_truncated_or_refused_completion_without_using_its_label(self):
        content = '{"label": 0, "reason": "Plain text", "quote": null}'
        for reason, message, issue in (
                ("length", {"content": content}, "truncated_completion"),
                ("stop", {"content": content, "refusal": "Unavailable"}, "refused_completion")):
            raw = json.dumps({"choices": [{"message": message, "finish_reason": reason}]}).encode()
            self.assertEqual(tool.model_body(200, raw, None), (None, "invalid", issue))

    def test_freezes_and_submits_exact_bodies_and_keeps_every_expected_row(self):
        self.freeze()
        manifest = self.read_json(self.bundle, "manifest.json")
        self.assertEqual((self.bundle / "guide.md").read_bytes(), self.guide.read_bytes())
        valid = response(json.dumps({"label": 1, "reason": "A reason", "quote": "甲\r\n乙",
                                     "guide_clauses": [self.clause]}))
        invalid_field = response(json.dumps({"label": True, "reason": "Partial reason", "quote": "丙",
                                             "guide_clauses": ["Use literal words.\n保留原文。"]}))
        malformed = response("{'label': 1}")
        opener = FakeOpener([valid, URLError("connection failed"), malformed, invalid_field])
        tool.run_batch(self.bundle, self.endpoints, self.output, opener=opener)
        rows = self.read_json(self.output, "annotations.json")
        statuses = self.read_json(self.output, "requests.json")
        evidence = self.read_json(self.output, "evidence_audit.json")
        self.assertEqual([(r["case_id"], r["agent"], r["label"]) for r in rows],
                         [("case-1", "a", 1), ("case-1", "b", None), ("case-2", "a", None), ("case-2", "b", None)])
        self.assertEqual([r["status"] for r in statuses], ["ok", "missing", "invalid", "invalid"])
        self.assertEqual(rows[0]["quote"], "甲\r\n乙")
        self.assertEqual(rows[3]["reason"], "Partial reason")
        self.assertEqual(evidence[0]["verified_clauses"], [self.clause])
        self.assertEqual(evidence[3]["verified_clauses"], [])
        self.assertEqual(evidence[3]["issues"], ["non_verbatim_guide_clause"])
        self.assertEqual(len(opener.requests), 4)
        for index, ((url, method, request), expected, status) in enumerate(
            zip(opener.requests, manifest["requests"], statuses)
        ):
            saved = (self.output / status["request_path"]).read_bytes()
            self.assertEqual(request, saved)
            self.assertEqual(method, "POST")
            self.assertEqual(url, self.endpoint_data[expected["agent"]]["url"].replace("localhost", "127.0.0.1"))
            body = json.loads(request)
            self.assertEqual(body.pop("model"), self.endpoint_data[expected["agent"]]["model"])
            self.assertEqual(body, self.read_json(self.bundle, expected["request_path"]))
            self.assertEqual(body["messages"][0]["content"], self.clause)
            input_row = json.loads(body["messages"][-1]["content"])
            self.assertIn("guide_clauses", input_row.pop("instruction"))
            self.assertEqual(input_row, {"task": f"task-{'AB'[index // 2]}",
                                         "text": ("甲\r\n乙", "丙")[index // 2]})
        self.assertEqual((self.output / statuses[2]["response_path"]).read_bytes(), malformed)
        self.assertIsNone(statuses[1]["response_path"])

        findings = self.write_json("findings.json", [])
        observations, audit = prepare(self.root, self.guide, self.cases, self.output / "annotations.json", findings)
        self.assertEqual(json.loads(observations), [])
        self.assertEqual([len(case["annotations"]) for case in audit["cases"]], [2, 2])
        self.assertIsNone(audit["cases"][0]["cross_agent_label_disagreement"])

    def test_rejects_remote_and_ambiguous_destinations_before_transport(self):
        self.freeze()
        for url in ("https://example.org/v1/chat/completions", "http://localhost@outside.invalid/v1/chat/completions",
                    "http://localhost./v1/chat/completions", "http://localhost/v1/chat/completions?forward=remote",
                    "http://[::1]outside.invalid/v1/chat/completions"):
            with self.subTest(url=url):
                self.endpoint_data["b"]["url"] = url
                self.write_json("endpoints.json", self.endpoint_data)
                opener = FakeOpener([])
                with self.assertRaisesRegex(ValueError, "loopback"):
                    tool.run_batch(self.bundle, self.endpoints, self.output, opener=opener)
                self.assertEqual(opener.requests, [])
                self.assertFalse(self.output.exists())

    def test_rejects_altered_frozen_bytes_before_transport(self):
        self.freeze()
        manifest = self.read_json(self.bundle, "manifest.json")
        request_path = self.bundle / manifest["requests"][0]["request_path"]
        request_path.write_bytes(request_path.read_bytes() + b" ")
        opener = FakeOpener([])
        with self.assertRaisesRegex(ValueError, "frozen request"):
            tool.run_batch(self.bundle, self.endpoints, self.output, opener=opener)
        self.assertEqual(opener.requests, [])

    def test_saves_http_error_body_once_and_does_not_treat_it_as_annotation(self):
        self.freeze()
        payload = response('{"label": 1, "reason": "Not an answer", "quote": "甲"}')
        opener = FakeOpener([
            HTTPError(self.endpoint_data["a"]["url"], 302, "Found", {}, BytesIO(payload)),
            b"", b"", b"",
        ])
        tool.run_batch(self.bundle, self.endpoints, self.output, opener=opener)
        status = self.read_json(self.output, "requests.json")[0]
        self.assertEqual(status["status"], "missing")
        self.assertEqual(status["http_status"], 302)
        self.assertEqual((self.output / status["response_path"]).read_bytes(), payload)
        self.assertIsNone(self.read_json(self.output, "annotations.json")[0]["label"])
        self.assertEqual(len(opener.requests), 4)

    def test_default_transport_never_follows_redirect(self):
        self.freeze()
        paths = []

        class Stub(BaseHTTPRequestHandler):
            def do_POST(self):
                paths.append(self.path)
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(302)
                self.send_header("Location", "/unexpected")
                self.end_headers()

            def do_GET(self):
                paths.append(self.path)
                self.send_response(200)
                self.end_headers()

            def log_message(self, _format, *_args):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Stub) as server:
            thread = Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                for entry in self.endpoint_data.values():
                    entry["url"] = f"http://localhost:{server.server_port}/v1/chat/completions"
                self.write_json("endpoints.json", self.endpoint_data)
                tool.run_batch(self.bundle, self.endpoints, self.output, timeout=2)
            finally:
                server.shutdown()
                thread.join()

        self.assertEqual(paths, ["/v1/chat/completions"] * 4)
        records = self.read_json(self.output, "requests.json")
        self.assertEqual([(row["status"], row["http_status"]) for row in records], [("missing", 302)] * 4)

    def test_rejects_hidden_case_data_and_duplicate_agents(self):
        self.write_json("cases.json", [{"id": "c", "task": "t", "text": "x", "human_label": 1}])
        with self.assertRaisesRegex(ValueError, "case"):
            self.freeze()
        self.write_json("cases.json", [{"id": "c", "task": "t", "text": "x"}])
        self.write_json("config.json", {"agents": ["a", "a"], "allowed_labels": [1]})
        with self.assertRaisesRegex(ValueError, "agents"):
            self.freeze()


if __name__ == "__main__":
    unittest.main()
