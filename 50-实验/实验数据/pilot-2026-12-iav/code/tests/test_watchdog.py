import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_watchdog as watchdog


class WatchdogTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.ledger = self.directory / "ledger.jsonl"
        self.ledger.write_text("", encoding="utf-8")

    def test_matching_hashes_separates_repeats_worlds_and_models(self):
        rows = [
            ("right", "B", "G-2", 1),
            ("different-rep", "B", "G-2", 0),
            ("different-world", "B", "G-1", 1),
            ("different-model", "A", "G-2", 1),
        ]
        with self.ledger.open("w", encoding="utf-8") as output:
            for request_hash, model, version, rep in rows:
                row = {
                    "request_hash": request_hash,
                    "model": model,
                    "cache_scope": json.dumps(["annotate", "socialtc", version, "item", rep, "base", 0]),
                }
                output.write(json.dumps(row) + "\n")
            output.write("{")
        scope = ["annotate", "socialtc", "G-2", None, 1, "base"]
        self.assertEqual(watchdog.matching_hashes(self.ledger, "B", scope), {"right"})

    def job(self, code):
        return {
            "cwd": str(self.directory), "job_id": "test", "model": "B",
            "ledger_path": self.ledger.name,
            "argv": [sys.executable, "-B", "-c", code],
            "verify_argv": [sys.executable, "-B", "-c", "raise SystemExit(0)"],
        }

    def test_provider_402_is_terminal_and_never_retried(self):
        job = self.job("import sys; print('Error code: 402', file=sys.stderr); raise SystemExit(1)")
        with patch.object(watchdog, "POLL_SECONDS", 0.01), patch.object(watchdog, "event") as record:
            self.assertEqual(watchdog.monitor(job, ["annotate"], self.directory), watchdog.BILLING_EXIT)
        self.assertEqual(sum(c.args[0] == "started" for c in record.call_args_list), 1)
        self.assertEqual(record.call_args.kwargs["reason"], "provider_402")

    def test_three_stalls_stop_without_leaving_the_child(self):
        job = self.job("import time; time.sleep(30)")
        with patch.object(watchdog, "QUIET_SECONDS", 0), patch.object(watchdog, "event") as record:
            self.assertEqual(watchdog.monitor(job, ["annotate"], self.directory), 2)
        terminals = [c for c in record.call_args_list if c.args[0] == "terminal"]
        self.assertEqual(len(terminals), 3)
        self.assertTrue(all(c.kwargs["stalled"] for c in terminals))
        self.assertEqual(record.call_args.kwargs["reason"], "three_attempts_without_progress")

    def test_tpm_terminal_halves_16_to_8_to_4(self):
        code = ("import sys; cap=int(sys.argv[-1]); "
                "print('Error code: 429 / 50602', file=sys.stderr) if cap > 4 else None; "
                "raise SystemExit(int(cap > 4))")
        job = self.job(code)
        job["argv"].extend(["--concurrency", "16"])
        with patch.object(watchdog, "POLL_SECONDS", 0.01), patch.object(watchdog, "event") as record:
            self.assertEqual(watchdog.monitor(job, ["annotate"], self.directory), 0)
        backoffs = [c.kwargs["concurrency"] for c in record.call_args_list if c.args[0] == "rate_limit_backoff"]
        self.assertEqual(backoffs, [8, 4])

    def test_string_generation_scope_keeps_candidate_worlds_separate(self):
        rows = [
            {"model": "S", "cache_scope": "task11:W2:reason:item:0"},
            {"model": "S", "cache_scope": "task11:W2:gen:medium:0"},
            {"model": "S", "cache_scope": "task11:W1:reason:item:0"},
            {"model": "A", "cache_scope": "task11:W2:gen:medium:0"},
        ]
        self.ledger.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        progress = [
            {"model": "S", "scope_text_prefix": f"task11:W2:{phase}:"}
            for phase in ("reason", "gen")
        ]
        self.assertEqual(list(watchdog.matching_rows(self.ledger, progress)), rows[:2])

    def test_only_opted_in_job_halves_its_batch_environment(self):
        code = ("import os,sys; cap=int(os.environ['HAISCOPE_BATCH_CONCURRENCY']); "
                "print('Error code: 429', file=sys.stderr) if cap > 2 else None; "
                "raise SystemExit(int(cap > 2))")
        job = self.job(code)
        job["env"] = {"HAISCOPE_BATCH_CONCURRENCY": "4"}
        job["halve_batch_environment"] = True
        job["minimum_concurrency"] = 1
        with patch.object(watchdog, "POLL_SECONDS", 0.01), patch.object(watchdog, "event") as record:
            self.assertEqual(watchdog.monitor(job, ["annotate"], self.directory), 0)
        backoffs = [c.kwargs["concurrency"] for c in record.call_args_list if c.args[0] == "rate_limit_backoff"]
        self.assertEqual(backoffs, [2])
