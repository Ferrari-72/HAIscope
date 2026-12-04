"""Record the exact local inference request bodies and check a saved pair."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener


TARGET = "http://127.0.0.1:18277/v1/chat/completions"
HEALTH = "http://127.0.0.1:18277/health"


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def read(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def send_body(guide, comment, preset):
    return {
        "messages": [{"role": "system", "content": guide},
                     {"role": "user", "content": f"评论：{comment}\n\n{preset['instruction']}"}],
        "temperature": 0, "seed": 42, "max_tokens": preset["max_new_tokens"], "cache_prompt": False,
    }


def expected_requests(preset, stage, guide, corpus, case_ids):
    if stage == "new":
        guide += "\n" + preset["patch"]
    return [(case, send_body(guide, corpus[int(case)]["content"], preset)) for case in case_ids]


class LocalRequestRecorder:
    def __init__(self, opener, rows, log):
        self.opener = opener
        self.rows = iter(rows)
        self.log = log

    def append(self, event, **fields):
        data = {"event": event, "utc": datetime.now(timezone.utc).isoformat(), **fields}
        self.log.write(json.dumps(data, ensure_ascii=False) + "\n")
        self.log.flush()

    def open(self, request, **kwargs):
        if isinstance(request, str) and request == HEALTH:
            return self.opener.open(request, **kwargs)
        if not isinstance(request, Request) or request.full_url != TARGET or request.get_method() != "POST":
            raise ValueError("Unexpected inference request destination or method")
        case, expected = next(self.rows, (None, None))
        if json.loads(request.data) != expected:
            raise ValueError(f"{case}: outgoing request differs from the frozen case, guide, or parameters")
        self.append("attempt", case_id=case, body=request.data.decode("utf-8"), body_sha256=digest(request.data))
        try:
            response = self.opener.open(request, **kwargs)
        except OSError as exc:
            self.append("transport_error", case_id=case, error_type=type(exc).__name__)
            raise
        self.append("response_headers", case_id=case, http_status=response.status)
        return response

    def verify_finished(self):
        if next(self.rows, None) is not None:
            raise ValueError("Local run did not consume its full case list")


def record_run(runner, trial, stage):
    preset = read(trial / "preset.json")
    original = runner.GUIDE.read_text(encoding="utf-8-sig")
    cases = [row["id"] for row in preset["cases"]]
    if stage == "new":
        freeze = read(trial / "freeze.json")
        cases = freeze["run_new"]
        if freeze["old_requests_sha256"] != digest((trial / "old.requests.jsonl").read_bytes()):
            raise ValueError("Local baseline request log differs from the freeze")
    if not cases or len(cases) != len(set(cases)):
        raise ValueError("Expected a nonempty list of distinct case IDs")
    rows = expected_requests(preset, stage, original, read(runner.CORPUS), cases)
    opener = runner.HTTP
    with (trial / (stage + ".requests.jsonl")).open("x", encoding="utf-8", newline="\n") as log:
        recorder = LocalRequestRecorder(build_opener(ProxyHandler({}), NoRedirect()), rows, log)
        runner.HTTP = recorder
        try:
            runner.main()
            recorder.verify_finished()
        finally:
            runner.HTTP = opener


def verify_stage(path, expected_rows, outputs):
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(events) != 2 * len(expected_rows) or list(outputs) != [case for case, _ in expected_rows]:
        raise ValueError("Request, response, and saved output counts or order differ")
    verified = []
    for i, (case, expected) in enumerate(expected_rows):
        request, response = events[2 * i:2 * i + 2]
        if request["event"] != "attempt" or response["event"] != "response_headers":
            raise ValueError(f"{case}: an attempt lacks a returned HTTP response")
        if request["case_id"] != case or response["case_id"] != case or response["http_status"] != 200:
            raise ValueError(f"{case}: recorded request and response do not match")
        body = request["body"].encode("utf-8")
        if digest(body) != request["body_sha256"] or json.loads(body) != expected:
            raise ValueError(f"{case}: request body differs from the frozen input")
        verified.append({"case_id": case, "request_body_sha256": digest(body), "output_status": outputs[case]["status"]})
    return verified


def verify_pair(trial, guide_path, corpus_path):
    preset, freeze, old, new = (read(trial / name) for name in ("preset.json", "freeze.json", "old.json", "new.json"))
    actual_hashes = {
        "preset_sha256": digest((trial / "preset.json").read_bytes()), "guide_sha256": digest(guide_path.read_bytes()),
        "corpus_sha256": digest(corpus_path.read_bytes()),
    }
    old_log = trial / "old.requests.jsonl"
    if (old["stage"] != "old" or new["stage"] != "new"
            or not old["manifest"] == new["manifest"] == freeze["manifest"]
            or any(freeze["manifest"][key] != value for key, value in actual_hashes.items())
            or freeze["old_sha256"] != digest((trial / "old.json").read_bytes())
            or freeze["old_requests_sha256"] != digest(old_log.read_bytes())):
        raise ValueError("The pair does not match the baseline, guide, corpus, or preset")
    guide, corpus = guide_path.read_text(encoding="utf-8-sig"), read(corpus_path)
    cases = [case["id"] for case in preset["cases"]]
    revised = freeze["run_new"]
    if not revised or len(set(revised)) != len(revised) or not set(revised) <= set(cases):
        raise ValueError("Revised cases must come from the baseline pool")
    reports = {}
    for stage, ids, answer in (("old", cases, old), ("new", revised, new)):
        log = trial / (stage + ".requests.jsonl")
        if stage == "new" and (trial / "freeze.json").stat().st_mtime_ns >= log.stat().st_mtime_ns:
            raise ValueError("Revised requests must follow the saved freeze")
        expected = expected_requests(preset, stage, guide, corpus, ids)
        reports[stage] = {
            "log_sha256": digest(log.read_bytes()),
            "output_sha256": digest((trial / (stage + ".json")).read_bytes()),
            "requests": verify_stage(log, expected, answer["records"]),
        }
    return {
        "status": "exact_local_request_bodies_verified_from_transport_boundary",
        "scope": "This checks submitted message and parameter bodies; it does not establish label correctness.",
        "verified_revised_pairs": len(revised),
        "freeze_sha256": digest((trial / "freeze.json").read_bytes()), "stages": reports,
        "tool_sha256": digest(Path(__file__).read_bytes()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "guide", "corpus", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        report = verify_pair(args.trial, args.guide, args.corpus)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, indent=2, ensure_ascii=False)
            output.write("\n")
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
