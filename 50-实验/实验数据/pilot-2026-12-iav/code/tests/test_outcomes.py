import hashlib
import json
import sys
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from hai.outcomes import outcome
from hai.schemas import Annotation, Item
import run_oracle
from run_oracle import PILOT, Revision, compare_revision, jobs_for, load_feedback, load_manifest, main, summarize


def annotation(label: str | None, *, valid: bool = True) -> Annotation:
    return Annotation("item-1", "A", "version", 0, "base", label, None, None, valid, "hash")


class OutcomeTests(unittest.TestCase):
    def test_fix(self):
        self.assertEqual(outcome(annotation("B"), annotation("A"), "A"), "fix")

    def test_regress(self):
        self.assertEqual(outcome(annotation("A"), annotation("B"), "A"), "regress")

    def test_still_wrong(self):
        self.assertEqual(outcome(annotation("B"), annotation("C"), "A"), "still_wrong")

    def test_still_right(self):
        self.assertEqual(outcome(annotation("A"), annotation("A"), "A"), "still_right")

    def test_invalid(self):
        self.assertEqual(outcome(annotation(None, valid=False), annotation("A"), "A"), "invalid")

    def test_invalid_counted(self):
        for old_label in ("A", "B"):
            with self.subTest(old_label=old_label):
                self.assertEqual(
                    outcome(annotation(old_label), annotation(None, valid=False), "A"),
                    "invalid",
                )

    def test_world_grid_has_fixed_agents_and_repeats(self):
        roles = ["baseline", "R-medium", "other", "other", "other", "other", "other"]
        revisions = [Revision(f"r{i}", role, Path(f"r{i}.md")) for i, role in enumerate(roles)]
        jobs = jobs_for("W2", revisions)
        self.assertEqual(len(jobs), 26)
        self.assertEqual({j.version for j in jobs if j.rep == 1}, {"r0", "r1"})
        self.assertEqual({j.agent for j in jobs if j.rep == 1}, {"A", "B"})
        self.assertEqual(len([j for j in jobs if j.agent == "PROXY"]), 8)
        self.assertIn(("G-2", "PROXY", 0), {(j.version, j.agent, j.rep) for j in jobs})

    def test_d9_world_grid_and_coverage(self):
        roles = ["baseline", "R-medium", *("other",) * 5]
        revisions = [Revision(f"r{i}", role, Path("guide.md")) for i, role in enumerate(roles)]
        items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        for world in ("W1", "W3"):
            jobs = jobs_for(world, revisions)
            self.assertEqual(len(jobs), 22)
            self.assertTrue(all(job.rep == 0 for job in jobs))
            for job in jobs:
                expected = ["dev", "test"] if job.agent == "A" else ["test"]
                self.assertEqual([item.id for item in run_oracle.oracle_coverage(
                    world, job.version, job.agent, job.rep, items
                )], expected)
        for job in jobs_for("W2", revisions):
            expected = ["test"] if job.rep == 1 or (job.agent == "PROXY" and job.version != "G-2") else ["dev", "test"]
            self.assertEqual([item.id for item in run_oracle.oracle_coverage(
                "W2", job.version, job.agent, job.rep, items
            )], expected)

    def test_d9_asymmetric_outcomes_use_common_coverage_for_stability(self):
        items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        references = {"dev": "A", "test": "A"}
        old = {agent: {"dev": annotation("A"), "test": annotation("B")} for agent in ("A", "B")}
        new = {"A": {"dev": annotation("B"), "test": annotation("A")}, "B": {"test": annotation("A")}}
        records, stability, counts = compare_revision(
            Revision("w1-r0", "baseline", Path("g.md")), ("A", "B"), items, references,
            old, new, {}, {"A": set(), "B": set()},
        )
        self.assertEqual([(r.agent, r.item_id, r.kind) for r in records], [
            ("A", "dev", "regress"), ("A", "test", "fix"), ("B", "test", "fix"),
        ])
        self.assertEqual(stability, "1/1 (100.00%)")
        self.assertEqual(counts["A"]["regress"], 1)
        self.assertEqual(counts["B"]["regress"], 0)

    def test_d9_proxy_checks_require_the_right_model_and_coverage(self):
        items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        for world, version, expected, expected_model in (
            ("W1", "G-1", items[1:], "Pro/Qwen/Qwen2.5-7B-Instruct"),
            ("W3", "candidate", items[1:], "Pro/Qwen/Qwen2.5-7B-Instruct"),
            ("W2", "G-2", items, None),
            ("W2", "candidate", items[1:], None),
        ):
            with self.subTest(world=world, version=version), patch("run_oracle.read_job") as read:
                job = run_oracle.Job(version, Path("guide.md"), "PROXY", 0)
                run_oracle.read_world_job(world, job, items)
                options = {"expected_model": expected_model} if expected_model else {}
                read.assert_called_once_with(job, expected, **options)

    def test_table_metrics_preserve_invalid_in_the_denominator(self):
        ids = ("fix", "regress", "invalid")
        items = [Item(item_id, "socialtc", "", "test", ()) for item_id in ids]
        refs = dict.fromkeys(ids, "A")
        old = {agent: dict(zip(ids, map(annotation, ("B", "A", "A")), strict=True))
               for agent in ("A", "B")}
        new = {
            "A": dict(zip(ids, (annotation("A"), annotation("B"), annotation(None, valid=False)), strict=True)),
            "B": dict(zip(ids, map(annotation, ("A", "B", "A")), strict=True)),
        }
        repeat = {agent: {**rows, "invalid": annotation("A")} for agent, rows in new.items()}
        revision = Revision("r0", "baseline", Path("r0.md"))
        records, stability, by_agent = compare_revision(
            revision, ("A", "B"), items, refs, old, new, repeat,
            {"A": {"fix"}, "B": {"fix"}},
        )
        self.assertEqual([r.kind for r in records if r.agent == "A"], ["fix", "regress", "invalid"])
        self.assertEqual(stability, "2/3 (66.67%)")
        self.assertEqual(by_agent["A"]["region_fix"], 1)
        self.assertEqual(by_agent["A"]["generalization"], 1)
        self.assertEqual(by_agent["A"]["retention_harm"], 1)
        self.assertEqual(by_agent["A"]["repeat_diff"], 1)
        self.assertEqual(by_agent["A"]["repeat_test"], 3)

    def test_partial_manifest_can_select_one_world(self):
        revisions = [
            {"revision_id": f"w2-r{i}", "role": role, "guide": "guides/W2/G-2.md"}
            for i, role in enumerate(["baseline", "R-medium", *("other",) * 5])
        ]
        document = {"W2": {"deletion_labels": ["A", "B"], "revisions": revisions}}
        with patch.object(Path, "read_text", return_value=json.dumps(document)), \
                patch.object(Path, "is_file", return_value=True):
            self.assertEqual(set(load_manifest(Path("manifest.json"))), {"W2"})
            self.assertEqual(set(load_manifest(Path("manifest.json"), ("W2",))), {"W2"})
            with self.assertRaisesRegex(ValueError, "W1"):
                load_manifest(Path("manifest.json"), ("W1",))

    def test_d8_four_role_manifest_is_specific_to_w3(self):
        roles = ["R-narrow", "R-medium", "R-broad", "baseline"]
        revisions = [
            {"revision_id": f"w3-{role}", "role": role, "guide": "guides/W3/G-3.md"}
            for role in roles
        ]
        entry = {"deletion_labels": ["A", "B"], "revisions": revisions}
        document = {"W2": entry}
        with patch.object(Path, "read_text", side_effect=lambda *args, **kwargs: json.dumps(document)), \
                patch.object(Path, "is_file", return_value=True):
            with self.assertRaisesRegex(ValueError, "W2"):
                load_manifest(Path("manifest.json"))
            document = {"W3": entry}
            self.assertEqual([row.role for row in load_manifest(Path("manifest.json"))["W3"][1]], roles)
            revisions[0]["role"] = "L-narrow"
            with self.assertRaisesRegex(ValueError, "W3"):
                load_manifest(Path("manifest.json"))

    def test_feedback_is_excluded_from_metrics_and_retained_in_raw_outcomes(self):
        items = [Item("feedback", "socialtc", "", "dev", ()), Item("test", "socialtc", "", "test", ())]
        references = {"feedback": "A", "test": "A"}
        old = {agent: {"feedback": annotation("B"), "test": annotation("A")} for agent in ("A", "B")}
        new = {agent: dict.fromkeys(references, annotation("A")) for agent in ("A", "B")}
        region = {agent: {"feedback"} for agent in ("A", "B")}
        records, stability, counts = compare_revision(
            Revision("w2-r0", "baseline", Path("g.md")), ("A", "B"), items,
            references, old, new, {}, region, excluded_feedback={"feedback"},
        )
        self.assertEqual(len(records), 4)
        self.assertEqual(sum(r.kind == "fix" for r in records), 2)
        self.assertEqual(counts["A"]["fix"], 0)
        self.assertEqual(counts["A"]["region"], 0)
        self.assertEqual(stability, "— (0/0)")

    def test_feedback_manifest_is_world_specific_and_dev_only(self):
        items = [Item("dev-1", "socialtc", "", "dev", ()), Item("test-1", "socialtc", "", "test", ())]
        document = {"W1": {"feedback_ids": ["dev-1"]}, "W2": {"feedback_ids": ["test-1"]}}
        with patch.object(Path, "read_text", return_value=json.dumps(document)):
            self.assertEqual(load_feedback(Path("feedback.json"), items, ("W1",)), {"W1": {"dev-1"}})
            with self.assertRaisesRegex(ValueError, "W2"):
                load_feedback(Path("feedback.json"), items, ("W1", "W2"))

    def test_single_world_publishes_outcomes_without_table(self):
        item = Item("item-1", "socialtc", "", "test", ())
        revisions = [
            Revision(f"w2-r{i}", role, Path("g.md"))
            for i, role in enumerate(["baseline", "R-medium", *("other",) * 5])
        ]
        manifest = {"W2": (("A", "B"), revisions)}
        records = {item.id: annotation("A")}

        def read_ab(job, items):
            if job.agent == "PROXY":
                raise ValueError("missing PROXY")
            return records

        with (
            patch.object(Path, "read_bytes", return_value=b""),
            patch("run_oracle.parse_guide", return_value=SimpleNamespace(labels=("A", "B"))),
            patch("run_oracle.read_cell", return_value=records),
            patch("run_oracle.read_job", side_effect=read_ab) as read,
            patch("run_oracle.refs.get", return_value="A"),
            patch("run_oracle.write_atomic") as write,
        ):
            summarize(manifest, [item], [item], table=False)
            self.assertEqual(read.call_count, 18)
            self.assertEqual(write.call_count, 7)
            for call in write.call_args_list:
                path, content = call.args
                self.assertEqual(path.parent.name, "outcomes")
                self.assertEqual(len(content.splitlines()), 2)
        with self.assertRaisesRegex(ValueError, "Table 2 requires"):
            summarize(manifest, [item], [item])

    def test_formal_table_requires_proxy_coverage(self):
        item = Item("item-1", "socialtc", "", "test", ())
        revisions = [
            Revision(f"r{i}", role, Path("g.md"))
            for i, role in enumerate(["baseline", "R-medium", *("other",) * 5])
        ]
        manifest = {world: (("A", "B"), revisions) for world in ("W1", "W2", "W3")}
        region_document = {f"region_{i}": {"A": [], "B": []} for i in range(1, 4)}
        with (
            patch.object(Path, "read_text", return_value=json.dumps(region_document)),
            patch.object(Path, "read_bytes", return_value=b""),
            patch("run_oracle.load_feedback", return_value={}),
            patch("run_oracle.parse_guide", return_value=SimpleNamespace(labels=("A", "B"))),
            patch("run_oracle.read_cell", return_value={item.id: annotation("A")}),
            patch("run_oracle.read_job", side_effect=ValueError("missing PROXY")) as read,
            patch("run_oracle.write_atomic") as write,
        ):
            with self.assertRaisesRegex(ValueError, "missing PROXY"):
                summarize(manifest, [item], [item])
            self.assertEqual(read.call_args.args[0].agent, "PROXY")
            write.assert_not_called()

    def test_initial_proxy_runs_before_manifest_without_reference_access(self):
        old_guide = PILOT / "guides/G.md"
        argv = ["run_oracle.py", "--manifest", "missing.json", "run",
                "--world", "W2", "--version", "G-2", "--agent", "PROXY", "--rep", "0"]
        all_items = [Item("seed", "socialtc", "", "seed", ()),
                     Item("item-1", "socialtc", "", "test", ())]
        with (
            patch.object(sys, "argv", argv),
            patch("run_oracle.guide_path", return_value=old_guide),
            patch("run_oracle.load_items", return_value=all_items),
            patch("run_oracle.run_job") as run,
            patch("run_oracle.read_job", return_value={"item-1": annotation("A")}),
            patch("run_oracle.refs.get") as ref,
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(run.call_args.args[0].version, "G-2")
            self.assertEqual(run.call_args.args[1], all_items[1:])
            ref.assert_not_called()

    def test_w2_revised_proxy_runs_only_the_frozen_test_split(self):
        old_guide = PILOT / "guides/G.md"
        revision = Revision("w2-r0", "baseline", old_guide)
        argv = ["run_oracle.py", "--manifest", str(old_guide), "run",
                "--world", "W2", "--version", revision.id, "--agent", "PROXY", "--rep", "0", "--test-only"]
        all_items = [Item("dev", "socialtc", "", "dev", ()),
                     Item("item-1", "socialtc", "", "test", ())]
        with (
            patch.object(sys, "argv", argv),
            patch("run_oracle.guide_path", return_value=old_guide),
            patch("run_oracle.load_items", return_value=all_items),
            patch("run_oracle.load_manifest", return_value={"W2": (("A", "B"), [revision])}),
            patch("run_oracle.run_job") as run,
            patch("run_oracle.read_job", return_value={"item-1": annotation("A")}) as read,
            patch("run_oracle.refs.get") as ref,
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(run.call_args.args[1], all_items[1:])
            self.assertEqual(read.call_args.args[1], all_items[1:])
            ref.assert_not_called()

    def test_d9_paid_proxy_initial_and_revision_command_use_test_only(self):
        old_guide = PILOT / "guides/G.md"
        all_items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        for world, version in (("W1", "G-1"), ("W3", "W3-R-narrow")):
            with (
                self.subTest(world=world),
                patch.object(sys, "argv", ["run_oracle.py", "--manifest", str(old_guide), "run",
                    "--world", world, "--version", version, "--agent", "PROXY", "--rep", "0"]),
                patch("run_oracle.guide_path", return_value=old_guide),
                patch("run_oracle.load_items", return_value=all_items),
                patch("run_oracle.load_manifest", return_value={world: (("A", "B"), [
                    Revision(version, "R-narrow", old_guide)
                ])}),
                patch("run_oracle.run_job") as run,
                patch("run_oracle.read_job", return_value={"test": annotation("A")}),
            ):
                self.assertEqual(main(), 0)
                self.assertEqual(run.call_args.args[0].agent, "PROXY")
                self.assertEqual(run.call_args.args[1], all_items[1:])
                self.assertEqual(run.call_args.kwargs["model_override"], "Pro/Qwen/Qwen2.5-7B-Instruct")

    def test_d9_paid_proxy_roundtrip_reads_model_scoped_evidence(self):
        guide = PILOT / "guides/G.md"
        item = Item("test", "socialtc", "text", "test", ())
        label = run_oracle.parse_guide(guide.read_text(encoding="utf-8"), "G-1").labels[0]
        reply = {"choices": [{"message": {"content": json.dumps({
            "label": label, "rule": "rule", "reason": "reason",
        })}}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}}
        with (
            TemporaryDirectory(dir=Path(__file__).parent) as directory,
            patch.object(run_oracle.llm, "RUNS_DIR", Path(directory)),
            patch.dict(run_oracle.os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "90"}),
            patch.object(run_oracle.llm, "_send", return_value=reply) as send,
        ):
            job = run_oracle.Job("G-1", guide, "PROXY", 0)
            run_oracle._run_world_job("W1", job, [item])
            payload = send.await_args.args[0]
            model = "Pro/Qwen/Qwen2.5-7B-Instruct"
            self.assertEqual(payload["model"], model)
            record = run_oracle.read_world_job("W1", job, [item])["test"]
            self.assertEqual(record.label, label)
            scope = '["annotate","socialtc","G-1","test",0,"oracle",0,"Pro/Qwen/Qwen2.5-7B-Instruct"]'
            request = {
                "model": model, "system": payload["messages"][0]["content"],
                "user": payload["messages"][1]["content"], "json_mode": True,
                "logprobs": False, "max_tokens": 300, "cache_scope": scope,
            }
            basis = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            self.assertEqual(record.request_hash, hashlib.sha256(basis.encode("utf-8")).hexdigest())
            with self.assertRaisesRegex(ValueError, "does not bind"):
                run_oracle.read_job(job, [item])

    def test_xing_route_is_test_only_in_separate_slot(self):
        guide = PILOT / "guides/G.md"
        items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        model = "XingChenAGI/Xing4.1-Preview"
        for version in ("G-2", "W2-R-broad"):
            job = run_oracle.Job(version, guide, "PROXY", 0, proxy_route="xing")
            self.assertEqual(job.path.name, "rep0-oracle-xing.jsonl")
            self.assertEqual(job.stamp.name, "rep0-oracle-xing.guide.sha256")
            with patch("run_oracle.run_job") as run, patch("run_oracle.read_job") as read:
                run_oracle._run_world_job("W2", job, items)
                run.assert_called_once_with(job, items[1:], model_override=model)
                run_oracle.read_world_job("W2", job, items)
                read.assert_called_once_with(job, items[1:], expected_model=model)
            with self.assertRaisesRegex(ValueError, "W2"):
                run_oracle.read_world_job("W1", job, items)

    def test_xing_selection_requires_original_and_all_seven_revisions(self):
        revisions = [Revision(f"W2-r{i}", "other", Path("guide.md")) for i in range(7)]
        selected = {"world": "W2", "route": "xing", "model": "XingChenAGI/Xing4.1-Preview",
                    "split": "test", "versions": ["G-2", *(revision.id for revision in revisions)]}
        with TemporaryDirectory(dir=Path(__file__).parent) as directory, patch.object(
            run_oracle, "PILOT", Path(directory)
        ):
            self.assertIsNone(run_oracle.w2_proxy_selection("W2", revisions))
            path = Path(directory) / "runs/proxy_routes/W2.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(selected), encoding="utf-8")
            self.assertEqual(run_oracle.w2_proxy_selection("W2", revisions), (path, selected))
            jobs = run_oracle.jobs_for("W2", revisions, proxy_route="xing")
            self.assertEqual([job.version for job in jobs if job.cell == "oracle-xing"], selected["versions"])
            selected["versions"].pop()
            path.write_text(json.dumps(selected), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "every revision"):
                run_oracle.w2_proxy_selection("W2", revisions)

    def test_xing_roundtrip_cannot_reuse_legacy_qwen_evidence(self):
        guide = PILOT / "guides/G.md"
        items = [Item(split, "socialtc", "", split, ()) for split in ("dev", "test")]
        label = run_oracle.parse_guide(guide.read_text(encoding="utf-8"), "G-2").labels[0]
        reply = {"choices": [{"message": {"content": json.dumps({
            "label": label, "rule": "rule", "reason": "reason",
        })}}], "usage": {"prompt_tokens": 12, "completion_tokens": 4}}
        with TemporaryDirectory(dir=Path(__file__).parent) as directory, (
            patch.object(run_oracle.llm, "RUNS_DIR", Path(directory))
        ), patch.object(run_oracle.llm, "_send", return_value=reply) as send:
            qwen = run_oracle.Job("G-2", guide, "PROXY", 0)
            xing = run_oracle.Job("G-2", guide, "PROXY", 0, proxy_route="xing")
            run_oracle._run_world_job("W2", qwen, items)
            old_bytes = qwen.path.read_bytes()
            run_oracle._run_world_job("W2", xing, items)
            run_oracle._run_world_job("W2", xing, items)
            self.assertEqual([call.args[0]["model"] for call in send.await_args_list], [
                "Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-7B-Instruct", "XingChenAGI/Xing4.1-Preview",
            ])
            self.assertEqual(qwen.path.read_bytes(), old_bytes)
            rows = run_oracle.read_world_job("W2", xing, items)
            self.assertEqual(list(rows), ["test"])
            self.assertEqual((rows["test"].agent, rows["test"].cell), ("PROXY", "oracle-xing"))
            qwen_rows = run_oracle.read_world_job("W2", qwen, items)
            self.assertEqual(set(qwen_rows), {"dev", "test"})
            xing.path.write_text(xing.path.read_text(encoding="utf-8").replace(
                rows["test"].request_hash, qwen_rows["test"].request_hash,
            ), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "model-bound PROXY request scope"):
                run_oracle.read_world_job("W2", xing, items)
