import json
import multiprocessing
import os
import unittest
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hai import refs
from hai.data import load_socialtc, load_toxicn, split
from hai.schemas import Item


def _read_references(ref_path, log_path, gate, worker):
    refs.REFS_PATH = ref_path
    refs.ACCESS_LOG_PATH = log_path
    gate.wait(timeout=20)
    for index in range(64):
        item_id = f"{worker}-{index}"
        if refs.get(item_id, "iav_verify") != "A":
            raise AssertionError(item_id)


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = Path(self.enterContext(TemporaryDirectory()))

    def test_majority_filter(self):
        source = self.temp_dir / "socialtc.json"
        rows = [
            {"query": name, **{f"annotation_{index}": vote for index, vote in enumerate(votes, 1)}}
            for name, votes in [("keep", "AAAAB"), ("drop", "AAABB")]
        ]
        source.write_text(json.dumps(rows), encoding="utf-8")

        [(item, label)] = load_socialtc(source)
        self.assertEqual(
            (item.dataset, item.text, item.votes, label),
            ("socialtc", "keep", ("A", "A", "A", "A", "B"), "A"),
        )

    def test_toxic_labels(self):
        source = self.temp_dir / "toxicn.csv"
        source.write_text('content,toxic\n"first, with comma",1\nsecond,0\n', encoding="utf-8")

        self.assertEqual(
            [(item.text, label) for item, label in load_toxicn(source)],
            [("first, with comma", "有毒"), ("second", "无毒")],
        )

    @staticmethod
    def pairs():
        return [
            (Item(f"socialtc-{index}", "socialtc", str(index), "", ()), "A" if index < 600 else "B")
            for index in range(800)
        ]

    def test_split_sizes(self):
        result = split(self.pairs(), n_total=699, n_seed=60)
        splits = {
            name: {item.id for item, _ in result if item.split == name}
            for name in ("seed", "dev", "test")
        }

        self.assertEqual(len(result), 699)
        self.assertEqual(len(splits["seed"]), 60)
        self.assertLessEqual(abs(len(splits["dev"]) - len(splits["test"])), 1)
        self.assertEqual(len(set.union(*splits.values())), 699)
        self.assertEqual(Counter(label for _, label in result), {"A": 524, "B": 175})

    def test_split_deterministic(self):
        pairs = self.pairs()
        first = split(pairs, n_total=700, n_seed=60, seed=20261202)
        second = split(pairs, n_total=700, n_seed=60, seed=20261202)
        different = split(pairs, n_total=700, n_seed=60, seed=20261203)

        self.assertEqual(first, second)
        self.assertNotEqual({item.id for item, _ in first}, {item.id for item, _ in different})

    def test_refs_logs_and_rejects(self):
        ref_path = self.temp_dir / "data" / "refs.jsonl"
        ref_path.parent.mkdir()
        ref_path.write_text('{"item_id": "socialtc-0", "label": "A"}\n', encoding="utf-8")
        log_path = self.temp_dir / "runs" / "ref_access.jsonl"
        self.enterContext(patch.object(refs, "REFS_PATH", ref_path))
        self.enterContext(patch.object(refs, "ACCESS_LOG_PATH", log_path))

        purposes = ["seed", "sim_user", "iav_verify", "group_eval", "oracle_eval"]
        for purpose in purposes:
            self.assertEqual(refs.get("socialtc-0", purpose), "A")
        with self.assertRaisesRegex(ValueError, "peek"):
            refs.get("socialtc-0", "peek")
        with self.assertRaises(KeyError):
            refs.get("missing", "seed")

        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row["purpose"] for row in rows], purposes + ["peek", "seed"])
        self.assertEqual([row["item_id"] for row in rows], ["socialtc-0"] * 6 + ["missing"])
        for row in rows:
            self.assertEqual(row.keys(), {"time", "item_id", "purpose", "caller"})
            self.assertTrue(row["caller"].endswith(".test_refs_logs_and_rejects"))
            self.assertIsNotNone(datetime.fromisoformat(row["time"]).tzinfo)

    def test_refs_index_reloads_after_edit_and_replacement(self):
        ref_path = self.temp_dir / "refs.jsonl"
        log_path = self.temp_dir / "runs" / "ref_access.jsonl"
        self.enterContext(patch.object(refs, "REFS_PATH", ref_path))
        self.enterContext(patch.object(refs, "ACCESS_LOG_PATH", log_path))

        def source(label):
            return json.dumps({"item_id": "one", "label": label}) + "\n"

        ref_path.write_text(source("A"), encoding="utf-8")
        with patch.object(Path, "open", autospec=True, side_effect=Path.open) as open_file:
            self.assertEqual(refs.get("one", "seed"), "A")
            self.assertEqual(refs.get("one", "seed"), "A")
            initial = ref_path.stat()
            ref_path.write_text(source("B"), encoding="utf-8")
            os.utime(ref_path, ns=(initial.st_atime_ns, initial.st_mtime_ns + 2_000_000_000))
            self.assertEqual(refs.get("one", "seed"), "B")
            self.assertEqual(refs.get("one", "seed"), "B")
            edited = ref_path.stat()
            replacement = self.temp_dir / "replacement.jsonl"
            replacement.write_text(source("C"), encoding="utf-8")
            os.utime(replacement, ns=(edited.st_atime_ns, edited.st_mtime_ns))
            replacement.replace(ref_path)
            self.assertEqual(refs.get("one", "seed"), "C")
            self.assertEqual(refs.get("one", "seed"), "C")

        reference_reads = [
            call for call in open_file.call_args_list
            if call.args[0] == ref_path and call.kwargs.get("mode", "r") == "r"
        ]
        self.assertEqual(len(reference_reads), 3)
        self.assertEqual(len(log_path.read_text(encoding="utf-8").splitlines()), 6)

    def test_reference_session_opens_once_and_flushes_exceptions_in_order(self):
        ref_path = self.temp_dir / "refs.jsonl"
        ref_path.write_text('{"item_id":"one","label":"A"}\n', encoding="utf-8")
        log_path = self.temp_dir / "runs/ref_access.jsonl"
        self.enterContext(patch.object(refs, "REFS_PATH", ref_path))
        self.enterContext(patch.object(refs, "ACCESS_LOG_PATH", log_path))

        def rows():
            return [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]

        with patch.object(Path, "open", autospec=True, side_effect=Path.open) as opened:
            with self.assertRaises(KeyError), refs.access_log_session():
                self.assertEqual(refs.get("one", "iav_verify"), "A")
                self.assertEqual(len(rows()), 1)
                with refs.access_log_session(), self.assertRaisesRegex(ValueError, "peek"):
                    refs.get("one", "peek")
                refs.get("missing", "iav_verify")
            self.assertEqual(refs.get("one", "seed"), "A")
            log_appends = [entry for entry in opened.call_args_list if entry.args[:2] == (log_path, "a")]
            self.assertEqual(len(log_appends), 2)
            self.assertEqual(log_appends[0].kwargs["buffering"], 1)
            lock_path = log_path.with_suffix(".lock")
            lock_opens = [entry for entry in opened.call_args_list if entry.args[:2] == (lock_path, "a+b")]
            self.assertEqual(len(lock_opens), 2)
        actual = rows()
        self.assertEqual([(r["item_id"], r["purpose"]) for r in actual], [
            ("one", "iav_verify"), ("one", "peek"), ("missing", "iav_verify"), ("one", "seed"),
        ])
        for record in actual:
            self.assertEqual(record.keys(), {"time", "item_id", "purpose", "caller"})
            self.assertTrue(record["caller"].endswith(".test_reference_session_opens_once_and_flushes_exceptions_in_order"))
            self.assertIsNotNone(datetime.fromisoformat(record["time"]).tzinfo)

    def test_refs_multiprocess_log_keeps_every_record(self):
        ref_path = self.temp_dir / "refs.jsonl"
        log_path = self.temp_dir / "runs" / "ref_access.jsonl"
        worker_count = 8
        ids = [f"{worker}-{index}" for worker in range(worker_count) for index in range(64)]
        ref_path.write_text(
            "".join(json.dumps({"item_id": item_id, "label": "A"}) + "\n" for item_id in ids),
            encoding="utf-8",
        )
        context = multiprocessing.get_context("spawn")
        gate = context.Barrier(worker_count)
        workers = [
            context.Process(target=_read_references, args=(ref_path, log_path, gate, index))
            for index in range(worker_count)
        ]
        for worker in workers:
            worker.start()
        try:
            for worker in workers:
                worker.join(timeout=25)
            self.assertEqual([worker.exitcode for worker in workers], [0] * worker_count)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.terminate()
                    worker.join()

        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertCountEqual([row["item_id"] for row in rows], ids)
        self.assertTrue(all(row["purpose"] == "iav_verify" for row in rows))
