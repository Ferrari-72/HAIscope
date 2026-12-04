from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, call, patch

from hai import llm
from hai.module1 import decide, group_truth, group_truth_rules
from hai.prompts import ORACLE_BASIS_PROMPT
from hai.schemas import Annotation, Group, Guide, Item, RuleEntry, Section
import run_triage


class TriageTests(unittest.TestCase):
    def test_decide_execution(self):
        self.assertEqual(decide(dict(base=.2, AA=.2, L=.8, N=.25, R=.3)), "execution")

    def test_decide_gap(self):
        self.assertEqual(decide(dict(base=.2, AA=.25, L=.3, N=.2, R=.8)), "gap")

    def test_decide_mixed(self):
        self.assertEqual(decide(dict(base=.2, AA=.2, L=.8, N=.2, R=.8)), "mixed")

    def test_decide_noise_blocks(self):
        self.assertEqual(decide(dict(base=.2, AA=.6, L=.7, N=.2, R=.2)), "unresolved")

    def test_decide_includes_exact_thresholds(self):
        self.assertEqual(decide(dict(base=.4, AA=.5, L=.7, N=.3, R=.69)), "execution")

    def test_decide_uses_higher_control(self):
        self.assertEqual(decide(dict(base=.3, AA=.3, L=.7, N=.5, R=.7)), "unresolved")

    @staticmethod
    def ann(item_id, agent, label, valid=True):
        return Annotation(item_id, agent, "G", 0, "base", label, None, None, valid, "test")

    @patch("hai.module1.refs.get", return_value="right")
    def test_group_truth_majority(self, get_reference):
        group = Group("W1-1", "W1", "", ("a", "b"), "")
        regions = {"A": {"a", "b"}, "B": {"a"}}
        anns = {
            "A": [self.ann("a", "A", "right"), self.ann("b", "A", "right")],
            "B": [self.ann("a", "B", "right"), self.ann("b", "B", "wrong")],
        }
        self.assertEqual(group_truth(group, regions, anns), "gap")
        get_reference.assert_called_once_with("b", "oracle_eval")

    @patch("hai.module1.refs.get", return_value="right")
    def test_group_truth_counts_invalid_and_ties(self, _):
        group = Group("W2-1", "W2", "", ("a",), "")
        anns = {"A": [self.ann("a", "A", "right")], "B": [self.ann("a", "B", None, False)]}
        self.assertEqual(group_truth(group, {"A": {"a"}}, anns), "mixed")
        self.assertEqual(group_truth(group, {}, anns), "execution")

    @patch("hai.module1.refs.get", return_value="right")
    def test_group_truth_returns_other_without_gap_or_execution(self, _):
        group = Group("T-1", "T", "", ("a",), "")
        anns = {agent: [self.ann("a", agent, "right")] for agent in ("A", "B")}
        self.assertEqual(group_truth(group, {}, anns), "other")


class TriageFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.item = Item("a", "toxicn", "synthetic text", "dev", ())
        self.group = Group("T-eval-1", "T", "", ("a",), "")
        self.guide = Guide("G", None, (Section("1", "甲", 1, "# 甲\n"), Section("2", "乙", 1, "# 乙\n")),
                           ("wrong", "neighbor", "reference-only"))
        self.rules = [
            RuleEntry("1", "wrong", (), (), (), ("neighbor",), "乙", "guide"),
            RuleEntry("2", "neighbor", (), (), (), (), "甲", "guide"),
            RuleEntry("3", "reference-only", (), (), (), (), "第三章", "guide"),
        ]
        self.anns = {
            "A": [TriageTests.ann("a", "A", "wrong")],
            "B": [TriageTests.ann("a", "B", "reference-only")],
        }

    async def test_world_checkpoint_reuses_valid_row_and_rejects_tampering(self):
        validate = unittest.mock.Mock()
        produce = AsyncMock(return_value={"decision": "execution"})
        with TemporaryDirectory() as directory, patch.object(run_triage, "OUTPUT", Path(directory)):
            binding = {"inputs": {"guide": "original"}, "world": "W2"}
            expected = await run_triage._checkpoint_group(binding, "decision", "W2-seed-1", produce, validate)
            self.assertEqual(expected, {"decision": "execution"})
            self.assertEqual(await run_triage._checkpoint_group(
                binding, "decision", "W2-seed-1", produce, validate,
            ), expected)
            produce.assert_awaited_once()
            self.assertEqual(validate.call_count, 2)
            path, = Path(directory).rglob("*.json")
            checkpoint = json.loads(path.read_text())
            checkpoint["row"]["decision"] = "mixed"
            path.write_text(json.dumps(checkpoint))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                await run_triage._checkpoint_group(binding, "decision", "W2-seed-1", produce, validate)
            await run_triage._checkpoint_group(
                {**binding, "inputs": {"guide": "revised"}}, "decision", "W2-seed-1", produce, validate,
            )
            self.assertEqual(produce.await_count, 2)

    async def test_world_run_waits_for_all_decisions_before_loading_oracle(self):
        first = replace(self.group, world="W2", group_id="W2-eval-1")
        second = replace(first, group_id="W2-eval-2")
        groups = [("eval", first), ("eval", second)]
        models = {"A": "flash", "B": "glm"}
        events = []

        async def decide_group(source, group, *_, r_deletion):
            events.append(("decision", group.group_id))
            if group == second:
                raise ValueError("unfinished decision")
            return {"group_id": group.group_id}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("input", "regions.json"):
                (root / name).write_text(name)
            guide = root / "input"
            patches = (
                patch.object(run_triage, "ROOT", root),
                patch.object(run_triage, "RESULTS", root),
                patch.object(run_triage, "OUTPUT", root),
                patch.object(run_triage.refs, "REFS_PATH", guide),
                patch.object(run_triage.prompts, "__file__", str(guide)),
                patch.object(run_triage.run_base_grid, "active_models", return_value=models),
                patch.object(run_triage.run_base_grid, "process_models", return_value=models),
                patch.object(run_triage.run_base_grid, "profile_path", return_value=guide),
                patch.object(run_triage.run_base_grid, "guide_path", return_value=guide),
                patch.object(run_triage.run_base_grid, "cell_path", return_value=guide),
                patch.object(run_triage, "_digest", return_value="digest"),
                patch.object(run_triage, "_group_inputs", return_value=(
                    {"groups_sha256": "group digest", "inputs": {}},
                    [self.item], {"a": self.item}, self.guide, self.anns, groups,
                )),
                patch.object(run_triage, "_rep1", return_value={"A": {}, "B": {}}),
                patch.object(run_triage, "_deletion_inputs", return_value=(self.guide, {}, self.anns)),
                patch.object(run_triage, "verified_deletion", return_value=(
                    "deleted", "deleted", (), run_triage.render(self.guide),
                )),
                patch.object(run_triage, "_rules", return_value=[]),
                patch.object(run_triage, "_verify_checkpoint_decision"),
                patch.object(run_triage, "_run_group", side_effect=decide_group),
                patch.object(run_triage, "_add_truth"),
            )
            with ExitStack() as stack:
                mocks = [stack.enter_context(context) for context in patches]
                read_rules, _, _, truth = mocks[-4:]
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "unfinished decision"):
                        await run_triage._run("W2")
            self.assertEqual(events, [("decision", first.group_id), ("decision", second.group_id),
                                      ("decision", second.group_id)])
            self.assertEqual([entry.args[0].name for entry in read_rules.call_args_list], ["rules.json", "rules.json"])
            truth.assert_not_called()
            self.assertFalse((root / "W2.jsonl").exists())

    @patch("hai.module1.refs.get", return_value="reference-only")
    @patch("hai.module1.llm.chat", new_callable=AsyncMock)
    async def test_oracle_queries_only_errors_and_retries_invalid_json(self, chat, reference):
        chat.side_effect = [
            {"text": 'garbled', "request_hash": "old"},
            {"text": '{"basis":"guide"}', "request_hash": "retry"},
        ]
        audit = {}
        result = await group_truth_rules(
            self.group, self.rules, self.guide, self.anns, items={"a": self.item}, audit=audit,
        )
        self.assertEqual(result, "execution")
        self.assertEqual(chat.await_count, 2)
        self.assertIn("synthetic text", chat.await_args.kwargs["user"])
        self.assertIn("reference-only", chat.await_args.kwargs["user"])
        reference.assert_called_once_with("a", "oracle_eval")
        self.assertEqual(audit["pairs"][0]["request_hashes"], ["old", "retry"])
        self.assertFalse(audit["pairs"][1]["queried"])

    @patch("hai.module1.refs.get", return_value="reference-only")
    async def test_oracle_batches_legacy_cache_keys_and_keeps_pair_order(self, reference):

        another = replace(self.item, id="b", text="second synthetic text")
        group = replace(self.group, item_ids=("b", "a"))
        anns = {
            "A": [*self.anns["A"], TriageTests.ann("b", "A", "wrong")],
            "B": [*self.anns["B"], TriageTests.ann("b", "B", "wrong")],
        }
        rules = json.dumps([asdict(rule) for rule in self.rules], ensure_ascii=False)
        legacy_hashes = {}
        with TemporaryDirectory() as directory, patch.object(llm, "RUNS_DIR", Path(directory)):
            for item, agent, attempt, output in [
                (another, "A", 0, "malformed"),
                (another, "A", 1, "malformed again"),
                (another, "B", 0, '{"basis":"guide"}'),
                (self.item, "A", 0, '{"basis":"inferred"}'),
            ]:
                user = ORACLE_BASIS_PROMPT.replace("{oracle_rules}", rules).replace("{text}", item.text)
                user = user.replace("{reference_label}", "reference-only")
                scope = json.dumps(["triage", group.world, group.group_id, "oracle_basis", item.id, agent, attempt])
                response = {"choices": [{"message": {"content": output}}]}
                with patch.object(llm, "_send", new_callable=AsyncMock, return_value=response):
                    legacy = await llm.chat(llm.MODELS["STRONG"], "", user, cache_scope=scope)
                legacy_hashes[item.id, agent, attempt] = legacy["request_hash"]

            audit = {}
            with (
                patch.object(llm, "_send", new_callable=AsyncMock, side_effect=AssertionError("Cache miss")),
                patch.object(llm, "run_batch", wraps=llm.run_batch) as batch,
            ):
                result = await group_truth_rules(
                    group, self.rules, self.guide, anns, items={"a": self.item, "b": another}, audit=audit,
                )
        self.assertIsNone(result)
        self.assertEqual([len(batch_call.args[0]) for batch_call in batch.await_args_list], [3, 1])
        self.assertEqual([batch_call.kwargs["concurrency"] for batch_call in batch.await_args_list], [16, 16])
        self.assertEqual(reference.call_args_list, [call("b", "oracle_eval"), call("a", "oracle_eval")])
        self.assertEqual([
            (row["item_id"], row["agent"], row["vote"], row["request_hashes"]) for row in audit["pairs"]
        ], [
            ("b", "A", None, [legacy_hashes["b", "A", 0], legacy_hashes["b", "A", 1]]),
            ("b", "B", "execution", [legacy_hashes["b", "B", 0]]),
            ("a", "A", "gap", [legacy_hashes["a", "A", 0]]),
            ("a", "B", "other", []),
        ])

    @patch("run_triage.refs.get", return_value="reference-only")
    @patch("run_triage.annotate", new_callable=AsyncMock)
    @patch("hai.module1.llm.chat", new_callable=AsyncMock)
    async def test_flow_reuses_AA_and_L_only_exposes_known_predicted_neighbors(self, chat, annotate, reference):
        chat.side_effect = [
            {"text": '{"medium":{"target_title":"甲","op":"add_exclusion","text":"text update",'
                     '"applies_when":"condition","excludes":""}}', "request_hash": "edit"},
            {"text": '{"type":"execution"}', "request_hash": "reason"},
        ]

        async def annotate_items(items, guide, agent, *, rep=0, cell, hint=""):
            label = "reference-only" if cell == "L" or (cell == "AA" and agent == "B") else "wrong"
            return [Annotation(item.id, agent, guide.version_id, rep, cell, label, None, None, True, cell)
                    for item in items]

        annotate.side_effect = annotate_items
        repeated = Annotation("a", "A", "G", 1, "base", "wrong", None, None, True, "AA-reused")
        row = await run_triage._run_group(
            "eval", self.group, self.guide, {"a": self.item}, run_triage._index(self.anns),
            {"A": {"a": repeated}, "B": {}}, self.rules,
        )
        self.assertEqual(row["pairs"][0]["arms"]["AA"]["request_hash"], "AA-reused")
        self.assertEqual(row["pairs"][1]["arms"]["AA"]["cell"], "AA")
        calls = {(call.args[2], call.kwargs["cell"]): call for call in annotate.await_args_list if call.args[0]}
        self.assertIn("「乙」「甲」", calls["A", "L"].kwargs["hint"])
        self.assertEqual(calls["B", "L"].kwargs["hint"], "")
        self.assertIn("text update", run_triage.render(calls["A", "R"].args[1]))
        self.assertEqual(row["decision"], "execution")
        self.assertEqual(row["R_edit"]["edit"]["origin"], "medium")
        self.assertEqual(chat.await_args_list[0].kwargs["max_tokens"], 900)
        self.assertEqual(chat.await_args_list[1].kwargs.get("max_tokens", 300), 300)
        self.assertEqual(row["reason_only"], "execution")
        self.assertEqual(row["reference_purpose"], "group_eval")
        reference.assert_called_once_with("a", "group_eval")

    @patch("run_triage.refs.get", return_value="reference-only")
    @patch("run_triage.annotate", new_callable=AsyncMock)
    @patch("hai.module1.llm.chat", new_callable=AsyncMock)
    async def test_invalid_R_edit_does_not_block_execution(self, chat, annotate, _):
        chat.side_effect = [
            {"text": '{"medium":', "request_hash": "edit-1"},
            {"text": '{"medium":', "request_hash": "edit-2"},
            {"text": '{"type":"execution"}', "request_hash": "reason"},
        ]

        async def annotate_items(items, guide, agent, *, rep=0, cell, hint=""):
            label = "reference-only" if cell == "L" or agent == "B" else "wrong"
            return [Annotation(item.id, agent, guide.version_id, rep, cell, label, None, None, True, cell)
                    for item in items]

        annotate.side_effect = annotate_items
        row = await run_triage._run_group(
            "eval", self.group, self.guide, {"a": self.item}, run_triage._index(self.anns),
            {"A": {}, "B": {}}, self.rules,
        )
        self.assertEqual(row["R_edit"]["request_hashes"], ["edit-1", "edit-2"])
        self.assertFalse(row["R_edit"]["valid"])
        self.assertEqual(row["invalid"]["R"], 2)
        self.assertEqual(row["rates"]["R"], 0)
        self.assertEqual(row["rates"]["L"], 1)
        self.assertEqual(row["decision"], "execution")
        self.assertTrue(row["decision_valid"])

    @patch("hai.module1.llm.chat", new_callable=AsyncMock)
    async def test_d7_r_edit_allows_only_retained_guide_and_rejects_response_exact(self, chat):
        exact = "单向信息发布"
        retained = "无实质内容的客套"
        leakage = f"不包含：{exact}、{retained}话"
        guide_text = f"# 说明\n## 甲\n{retained}\n"
        guide = run_triage.parse_guide(guide_text, "G-3")
        group = replace(self.group, world="W3", group_id="W3-eval-1")
        deletion = (exact, leakage, guide_text)
        valid = {"target_title": "甲", "op": "add_example", "text": "new example",
                 "applies_when": "condition", "excludes": ""}
        chat.side_effect = [
            {"text": json.dumps({"medium": valid | {"text": exact}}), "request_hash": "invalid"},
            {"text": json.dumps({"medium": valid}), "request_hash": "valid"},
        ]
        _, evidence = await run_triage._revised_arm(
            group, [self.item], guide, {"a": "甲"}, r_deletion=deletion,
        )
        self.assertEqual(evidence["request_hashes"], ["invalid", "valid"])
        self.assertIn("exact", evidence["errors"][0])
        self.assertIn(guide_text, chat.await_args.args[2])
        self.assertEqual(chat.await_args.kwargs["max_tokens"], 900)
        with self.assertRaisesRegex(ValueError, "eight"):
            await run_triage._revised_arm(
                group, [replace(self.item, text=retained)], guide, {"a": "甲"}, r_deletion=deletion,
            )
        self.assertEqual(chat.await_count, 2)

    @patch("hai.module1.llm.chat", new_callable=AsyncMock)
    async def test_d7_r_edit_forbidden_guide_blocks_without_faking_model_failure(self, chat):
        exact = "abcdefghi"
        guide_text = "# Guide\n## Rule\nabcdefgh\n"
        guide = run_triage.parse_guide(guide_text, "G-1")
        group = replace(self.group, world="W1", group_id="W1-eval-1")
        with self.assertRaisesRegex(ValueError, "eight"):
            await run_triage._revised_arm(
                group, [self.item], guide, {"a": "A"}, r_deletion=(exact, exact, guide_text),
            )
        chat.assert_not_awaited()

    @patch("run_triage.annotate", new_callable=AsyncMock)
    @patch("run_triage._revised_arm", new_callable=AsyncMock)
    @patch("run_triage.refs.get", return_value="reference-only")
    async def test_d2_replaces_only_R_and_retains_independent_evidence(self, reference, revise, annotate):
        revised = replace(self.guide, version_id="G-T-eval-1-R")
        revise.return_value = revised, {"valid": True, "request_hashes": ["new-edit"]}

        async def annotate_items(items, guide, agent, *, cell):
            return [Annotation(item.id, agent, guide.version_id, 0, cell, "reference-only",
                               None, None, True, "new-R") for item in items]

        annotate.side_effect = annotate_items
        base = asdict(TriageTests.ann("a", "A", "wrong"))
        row = {
            "R_edit": {"valid": False, "request_hashes": ["old-edit"]},
            "item_ids": ["a"], "source": "eval", "reference_purpose": "group_eval",
            "pairs": [{"item_id": "a", "agent": agent, "reference": "reference-only",
                       "arms": {cell: base for cell in run_triage.CELLS}} for agent in run_triage.AGENTS],
            "reason_only_request": {"request_hashes": ["reason"]},
            "oracle_evidence": {"pairs": [{"request_hashes": ["oracle"]}]},
        }
        new = await run_triage._rerun_R(row, self.group, self.guide, {"a": self.item})
        self.assertEqual(new["decision"], "gap")
        self.assertEqual(new["rates"]["R"], 1)
        self.assertEqual(new["R_edit"]["request_hashes"], ["new-edit"])
        self.assertEqual(row["R_edit"]["request_hashes"], ["old-edit"])
        self.assertEqual(new["reason_only_request"], row["reason_only_request"])
        self.assertEqual(new["oracle_evidence"], row["oracle_evidence"])
        for pair in new["pairs"]:
            self.assertEqual({cell: pair["arms"][cell] for cell in ("base", "AA", "L", "N")},
                             {cell: base for cell in ("base", "AA", "L", "N")})
        self.assertEqual([entry.kwargs["cell"] for entry in annotate.await_args_list], ["R", "R"])
        reference.assert_called_once_with("a", "group_eval")

    async def test_d2_publishes_only_after_staged_validation_and_preserves_backups(self):
        old_row = {"source": "eval", "group_id": self.group.group_id, "R_edit": {"valid": False}}
        new_row = {**old_row, "R_edit": {"valid": True}}
        with TemporaryDirectory() as directory, patch.object(run_triage, "OUTPUT", Path(directory)):
            path = Path(directory) / "T.jsonl"
            checkpoint = Path(directory) / "T.complete.json"
            old_rows = (json.dumps(old_row) + "\n").encode()
            path.write_bytes(old_rows)
            old_checkpoint = json.dumps({"run_sha256": run_triage._digest(path)}).encode()
            checkpoint.write_bytes(old_checkpoint)

            def verify(world, *, path=None, audit_path=None):
                if path is None:
                    return [old_row]
                raise ValueError("staged verification failed")

            with (
                patch.object(run_triage, "_verify", side_effect=verify),
                patch.object(run_triage, "_group_inputs", return_value=(
                    {}, [], {}, self.guide, {}, [("eval", self.group)],
                )),
                patch.object(run_triage, "_rerun_R", new_callable=AsyncMock, return_value=new_row) as rerun,
            ):
                with self.assertRaisesRegex(ValueError, "staged verification failed"):
                    await run_triage._rerun_t_d2()
                rerun.assert_awaited_once()
                self.assertEqual(path.read_bytes(), old_rows)
                self.assertEqual(checkpoint.read_bytes(), old_checkpoint)
                self.assertEqual(path.with_suffix(".jsonl.pre-d2").read_bytes(), old_rows)
                self.assertEqual(checkpoint.with_suffix(".json.pre-d2").read_bytes(), old_checkpoint)

            with (
                patch.object(run_triage, "_verify", return_value=[old_row]),
                patch.object(run_triage, "_group_inputs", return_value=(
                    {}, [], {}, self.guide, {}, [("eval", self.group)],
                )),
                patch.object(run_triage, "_rerun_R", new_callable=AsyncMock) as rerun,
            ):
                await run_triage._rerun_t_d2()
                rerun.assert_not_awaited()
                self.assertEqual(json.loads(path.read_bytes()), new_row)
                self.assertEqual(path.with_suffix(".jsonl.pre-d2").read_bytes(), old_rows)
                self.assertEqual(checkpoint.with_suffix(".json.pre-d2").read_bytes(), old_checkpoint)

    @patch("run_triage.run_base_grid.process_models", return_value={"A": "old", "B": "same"})
    @patch("run_triage.run_base_grid.active_models", return_value={"A": "flash", "B": "same"})
    @patch("run_triage._group_inputs", side_effect=AssertionError("unexpected group access"))
    async def test_world_run_rejects_process_model_mismatch_before_work(self, *_):
        with self.assertRaisesRegex(ValueError, "Process annotation profile"):
            await run_triage._run("W1")

    def test_world_arm_verification_binds_every_arm_to_scope_model_and_raw_label(self):
        initial = "G-2"
        revised = "G-2-W2-eval-1-R"
        labels = ("right", "wrong")
        identities = {"base": (initial, 0, "base"), "AA": (initial, 1, "base"),
                      "L": (initial, 0, "L"), "N": (initial, 0, "N"), "R": (revised, 0, "R")}
        arms, ledger = {}, {}
        with TemporaryDirectory() as directory, patch.object(llm, "RUNS_DIR", Path(directory)):
            for index, (arm, (version, rep, cell)) in enumerate(identities.items()):
                digest = f"{index:064x}"
                raw = run_triage.run_groups._raw_path(digest)
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_text(json.dumps({"choices": [{"message": {"content": '{"label":"right"}'}}]}))
                arms[arm] = asdict(Annotation("item", "A", version, rep, cell, "right", None, None, True, digest))
                ledger[digest] = {"model": "flash", "cache_scope": json.dumps(
                    ["annotate", "socialtc", version, "item", rep, cell, 0],
                )}
            row = {"world": "W2", "group_id": "W2-eval-1", "R_edit": {"valid": True, "version_id": revised},
                   "pairs": [{"agent": "A", "item_id": "item", "arms": arms}]}
            run_triage._verify_w_arms(row, labels, {"A": "flash"}, ledger)
            for arm, record in arms.items():
                with self.subTest(arm=arm), patch.dict(ledger[record["request_hash"]], {"model": "old"}):
                    with self.assertRaisesRegex(ValueError, "does not bind"):
                        run_triage._verify_w_arms(row, labels, {"A": "flash"}, ledger)
            with patch.dict(arms["L"], {"label": "wrong"}):
                with self.assertRaisesRegex(ValueError, "differs from its raw response"):
                    run_triage._verify_w_arms(row, labels, {"A": "flash"}, ledger)

