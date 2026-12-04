from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from urllib.request import Request

from local_trial_request_log import LocalRequestRecorder, TARGET, digest, send_body, verify_stage


class FakeOpener:
    def __init__(self, error=None):
        self.requests = []
        self.error = error

    def open(self, request, **_):
        self.requests.append(request)
        if self.error:
            raise self.error
        return SimpleNamespace(status=200)


class RequestLogTests(unittest.TestCase):
    def setUp(self):
        self.expected = send_body("guide", "原文", {"instruction": "judge", "max_new_tokens": 16})
        self.raw = json.dumps(self.expected, ensure_ascii=False, indent=2).encode("utf-8")
        self.rows = [("0001", self.expected)]
        self.log = StringIO()

    def test_preserves_exact_bytes_and_rejects_edited_logs(self):
        opener = FakeOpener()
        recorder = LocalRequestRecorder(opener, self.rows, self.log)
        recorder.open(Request(TARGET, self.raw))
        recorder.verify_finished()
        first = json.loads(self.log.getvalue().splitlines()[0])
        self.assertEqual(first["body"].encode(), self.raw)
        self.assertEqual(first["body_sha256"], digest(self.raw))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requests.jsonl"
            path.write_text(self.log.getvalue(), encoding="utf-8")
            outputs = {"0001": {"status": "valid"}}
            self.assertEqual(verify_stage(path, self.rows, outputs)[0]["case_id"], "0001")
            path.write_text(self.log.getvalue().replace("guide", "changed"), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "request body differs"):
                verify_stage(path, self.rows, outputs)

    def test_rejects_wrong_destination_and_changed_prompt_before_transport(self):
        opener = FakeOpener()
        recorder = LocalRequestRecorder(opener, self.rows, self.log)
        with self.assertRaisesRegex(ValueError, "destination"):
            recorder.open(Request("http://127.0.0.1:9000/changed", self.raw))
        with self.assertRaisesRegex(ValueError, "differs"):
            recorder.open(Request(TARGET, b"{}"))
        self.assertEqual(opener.requests, [])
        self.assertEqual(self.log.getvalue(), "")

    def test_transport_error_is_recorded_without_retry(self):
        opener = FakeOpener(TimeoutError("transport deadline"))
        recorder = LocalRequestRecorder(opener, self.rows, self.log)
        with self.assertRaises(TimeoutError):
            recorder.open(Request(TARGET, self.raw))
        events = [json.loads(line)["event"] for line in self.log.getvalue().splitlines()]
        self.assertEqual(events, ["attempt", "transport_error"])
        self.assertEqual(len(opener.requests), 1)


if __name__ == "__main__":
    unittest.main()
