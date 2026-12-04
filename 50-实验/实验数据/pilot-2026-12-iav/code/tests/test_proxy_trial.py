import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_oracle as oracle


class ProxyTrialTests(unittest.TestCase):
    def test_only_next_worker_can_claim_parallelism_once(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        queue = directory / "queue"
        queue.mkdir()
        marker = queue / f"oracle-proxy-W2-R-broad-concurrency2.{os.getppid()}.armed"
        marker.touch()
        args = argparse.Namespace(
            command="run", world="W2", version="W2-R-broad", agent="PROXY",
            rep=0, test_only=True, concurrency=1,
        )
        concurrency = oracle.oracle_concurrency
        with (
            patch.object(oracle.llm, "RUNS_DIR", directory),
            patch.object(oracle.llm, "trace_proxy_trial", False),
        ):
            for change in (
                {"command": "verify"}, {"world": "W1"}, {"version": "W2-R-medium"},
                {"agent": "A"}, {"rep": 1}, {"test_only": False}, {"concurrency": 2},
            ):
                other = argparse.Namespace(**(vars(args) | change))
                self.assertEqual(concurrency(other), other.concurrency)
                self.assertTrue(marker.is_file())
            output = io.StringIO()
            with redirect_stdout(output), ThreadPoolExecutor(max_workers=2) as pool:
                levels = list(pool.map(concurrency, [args, args]))
        self.assertCountEqual(levels, [1, 2])
        self.assertEqual(args.concurrency, 1)
        self.assertFalse(marker.exists())
        self.assertTrue(marker.with_suffix(".consumed").is_file())
        self.assertEqual(json.loads(output.getvalue())["concurrency"], 2)
