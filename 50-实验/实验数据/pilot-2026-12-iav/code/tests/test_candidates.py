from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
from threading import Barrier
from time import sleep
import unittest
from unittest.mock import AsyncMock, patch
import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hai import refs, simuser
from hai.guide import parse_guide
from hai.schemas import Edit, Item


class CandidateTests(unittest.IsolatedAsyncioTestCase):
    def test_concurrent_world_updates_preserve_both_json_registers(self):
        from hai.candidates import publish_world_json
        from run_base_grid import write_atomic

        def delayed_write(path, content):
            sleep(0.025)
            write_atomic(path, content)

        with tempfile.TemporaryDirectory() as directory, patch("run_base_grid.write_atomic", delayed_write):
            results = Path(directory)
            start = Barrier(3)

            def publish(world):
                start.wait()
                publish_world_json(results / "feedback_used.json", world, {"feedback_ids": [world]})
                publish_world_json(results / "revision_manifest.json", world, {"revisions": [world]})

            worlds = ("W1", "W2", "W3")
            with ThreadPoolExecutor(max_workers=3) as executor:
                list(executor.map(publish, worlds))
            for name, field in (("feedback_used.json", "feedback_ids"), ("revision_manifest.json", "revisions")):
                path = results / name
                self.assertTrue(path.with_suffix(".lock").is_file())
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")),
                                 {world: {field: [world]} for world in worlds})

    def test_gen_output_schema(self):
        from hai.candidates import parse_gen_output

        edit = {"target_title": "规则", "op": "add_example", "text": "补充规则",
                "applies_when": "适用条件", "excludes": ""}
        payload = {width: dict(edit) for width in ("narrow", "medium", "broad")}
        self.assertEqual(parse_gen_output(json.dumps(payload), "W1", "R")[1].edit_id, "W1-R-medium")
        for mutation in ({"op": "replace_everything"}, {"text": "长" * 151}, {"extra": "字段"}):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                parse_gen_output(json.dumps(payload | {"medium": edit | mutation}), "W1", "R")
        with self.assertRaises(ValueError):
            parse_gen_output(json.dumps(payload | {"medium": {"op": "add_example"}}), "W1", "R")

    def test_no_deleted_text_in_prompt(self):
        from hai.candidates import gen_prompt

        guide = parse_guide("# 试验指南\n## 条文\n规则 {examples}\n", "G-1")
        deleted = "删除内容连续八字必须拦截"
        example = {"text": "示例{guide}", "label": "甲"}
        prompt = gen_prompt(guide, [example], deleted, with_reason=False, rules="[]")
        self.assertFalse(simuser.leak(prompt, deleted))
        self.assertIn('{"narrow": {...}', prompt)
        self.assertIn("规则 {examples}", prompt)
        self.assertIn('=====规则表=====\n[{"category":"甲"}]',
                      gen_prompt(guide, [example], deleted, with_reason=False,
                                 rules='[{"category":"甲"}]'))
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(guide, [example], deleted, with_reason=False, rules=deleted)
        with self.assertRaisesRegex(ValueError, "exact deleted text"):
            gen_prompt(guide, [{"text": "仍然单向信息发布", "label": "甲"}],
                       "不包含：单向信息发布、无实质内容的客套话",
                       with_reason=False, rules="[]", exact_text="单向信息发布")
        for field in ("text", "reason"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "eight"):
                gen_prompt(guide, [example | {field: deleted[2:10]}], deleted, with_reason=True, rules="[]")

    def test_d7_exempts_retained_spans_only_in_verified_guide(self):
        from hai.candidates import _check_prompt, _parse_reason, gen_prompt

        exact = "单向信息发布"
        leakage = "不包含：单向信息发布、无实质内容的客套话"
        retained = "无实质内容的客套"
        guide_text = f"# 指南\n保留条文：{retained}\n"
        guide = parse_guide(guide_text, "G-3")
        opts = {"with_reason": True, "rules": "[]", "exact_text": exact, "verified_guide": guide_text}
        example = {"text": "安全文本", "label": "甲", "reason": "安全理由"}
        self.assertIn(guide_text, gen_prompt(guide, [example], leakage, **opts))
        for field in ("text", "reason"):
            with self.assertRaisesRegex(ValueError, "eight"):
                gen_prompt(guide, [example | {field: retained}], leakage, **opts)
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(guide, [example], leakage, **(opts | {
                "rules": json.dumps([{"conditions": [retained]}]),
            }))
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(guide, [example], leakage, **(opts | {"verified_guide": None}))
        with self.assertRaisesRegex(ValueError, "eight"):
            _check_prompt(retained, leakage, exact_text=exact, guide_span=(0, 7))
        with self.assertRaisesRegex(ValueError, "exact"):
            _parse_reason(json.dumps({"reason": exact}), leakage, exact_text=exact)

    def test_d7_overlap_is_forbidden_even_when_same_window_is_retained(self):
        from hai.candidates import gen_prompt

        exact = "abcdefghi"
        text = "# Guide\nabcdefgh\n"
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(parse_guide(text, "G-1"), [], exact + "abcdefgh", with_reason=False,
                       rules="[]", exact_text=exact, verified_guide=text)

    def test_w1_retained_windows_are_bound_to_frozen_guide_coordinates(self):
        from hai.candidates import gen_prompt, verified_deletion

        root = Path(__file__).resolve().parents[2]
        exact, leakage, _, text = verified_deletion(root, "W1")
        guide = parse_guide(text, "G-1")
        options = dict(with_reason=True, rules="[]", exact_text=exact, verified_guide=text)
        self.assertIn(text, gen_prompt(guide, [], leakage, **options))
        phrase = text[549:557]
        self.assertIn(phrase, exact)
        for examples in ([{"reason": phrase}], [{"text": phrase}]):
            with self.assertRaisesRegex(ValueError, "eight"):
                gen_prompt(guide, examples, leakage, **options)
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(guide, [], leakage, **(options | {"rules": json.dumps([phrase])}))
        shifted = "\n" + text
        with self.assertRaisesRegex(ValueError, "eight"):
            gen_prompt(parse_guide(shifted, "G-1"), [], leakage,
                       **(options | {"verified_guide": shifted}))
        with self.assertRaisesRegex(ValueError, "exact deleted text"):
            gen_prompt(guide, [{"text": exact}], leakage, **options)

    async def test_reduced_candidate_run_omits_label_only_requests(self):
        from hai.candidates import generate_revisions

        guide = parse_guide("# Guide\n", "G-3")
        for include_label_only, expected in (
            (False, ["R", "baseline"]),
            (True, ["R", "L", "baseline"]),
        ):
            with self.subTest(include_label_only=include_label_only):
                with patch("hai.candidates.reason_examples", new=AsyncMock(return_value=[])), patch(
                    "hai.candidates._json_request",
                    new=AsyncMock(side_effect=lambda prompt, scope, *args, **kwargs: [scope.rsplit(":", 1)[-1]]),
                ) as requests:
                    result = await generate_revisions(
                        "W3", guide, iter([{}, {}]), "removed text", "[]", {},
                        include_label_only=include_label_only,
                    )
                self.assertEqual(result, expected)
                self.assertEqual(requests.await_count, len(expected))

    def test_feedback_used_logged(self):
        from hai.candidates import collect_examples, select_examples

        items = [Item("seed-01", "socialtc", "seed", "seed", ())]
        items += [Item(f"dev-{i:02}", "socialtc", f"dev {i}", "dev", ()) for i in range(60)]
        triage = [
            {"source": "seed", "decision": "gap", "decision_valid": True, "item_ids": ["seed-01"]},
            {"source": "eval", "decision": "mixed", "decision_valid": True, "item_ids": ["dev-00"]},
        ]
        old_labels = {f"dev-{i:02}": ("甲", "乙") for i in (2, 4, 5, 7, 8)}
        selection = select_examples(items, triage, old_labels)
        self.assertEqual(selection.fill_ids, ("dev-02", "dev-04", "dev-05", "dev-07"))
        with tempfile.TemporaryDirectory() as directory:
            results = Path(directory)
            references = results / "refs.jsonl"
            accesses = results / "access.jsonl"
            references.write_text("".join(json.dumps({"item_id": item.id, "label": "甲"}) + "\n"
                                           for item in items), encoding="utf-8")
            with patch.object(refs, "REFS_PATH", references), patch.object(refs, "ACCESS_LOG_PATH", accesses):
                pending = collect_examples("W1", selection, items, ("甲", "乙"), results / "feedback_used.json")
                next(pending)
                initial = json.loads((results / "feedback_used.json").read_text(encoding="utf-8"))["W1"]
                self.assertEqual(initial["baseline_ids"], [])
                next(pending)
            logged = json.loads((results / "feedback_used.json").read_text(encoding="utf-8"))["W1"]
            accessed = [json.loads(line) for line in accesses.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(logged["n_fill"], 4)
        self.assertEqual(logged["fill_ids"], ["dev-02", "dev-04", "dev-05", "dev-07"])
        self.assertEqual(len(logged["baseline_ids"]), 54)
        self.assertEqual(logged["feedback_ids"], sorted(set(logged["fill_ids"]) | set(logged["baseline_ids"])))
        self.assertEqual([row["item_id"] for row in accessed if row["purpose"] == "seed"], ["seed-01"])
        self.assertEqual({row["item_id"] for row in accessed if row["purpose"] == "sim_user"},
                         set(logged["feedback_ids"]))

    async def test_scope_probability_and_fallback(self):
        from hai.scope import LocalScope, evaluate_scope

        edit = Edit("W1-baseline", "规则", "add_example", "规则", "条件", "排除", "generated")
        items = [Item(f"d{i}", "socialtc", str(i), "test", ()) for i in range(5)]
        client = LocalScope({"model": "D10-test", "parallel": 4})

        def response(tokens, digest):
            return ({"choices": [{"logprobs": {"content": tokens}}]}, digest)

        parsed = [
            response([{"token": "否", "logprob": -0.1, "top_logprobs": [
                {"token": "否", "logprob": -0.1}, {"token": " 是", "logprob": -2.0}]}], "one"),
            response([{"token": "是", "logprob": -0.1, "top_logprobs": [
                {"token": "是", "logprob": -0.1}]}], "two"),
            response(None, "three"),
            response([{"token": "其", "logprob": -0.1, "top_logprobs": [
                {"token": "其", "logprob": -0.1}]}], "four"),
            response([{"token": "其", "logprob": -0.1, "top_logprobs": [
                {"token": str(index), "logprob": -3} for index in range(11)]}], "five"),
        ]
        batch = AsyncMock(side_effect=[parsed, [parsed[2], parsed[4]]])
        with patch.object(LocalScope, "batch", batch):
            rows, evidence = await evaluate_scope(edit, items, "逐字指南\n", client)
        self.assertAlmostEqual(rows[0]["p"], 0.1301084744)
        self.assertEqual(rows[1:], [{"item_id": "d1", "p": 1.0}, {"item_id": "d2", "p": None},
                                    {"item_id": "d3", "p": 0.5}, {"item_id": "d4", "p": None}])
        self.assertEqual([entry["method"] for entry in evidence],
                         ["d10_logprobs", "d10_logprobs", "d10_invalid", "d10_logprobs", "d10_invalid"])
        self.assertFalse(evidence[2]["valid"])
        self.assertTrue(evidence[3]["valid"])
        self.assertEqual(len(evidence[2]["request_hashes"]), 2)
        self.assertEqual(len(evidence[4]["request_hashes"]), 2)
        self.assertTrue(all(job["payload"]["logprobs"] and job["payload"]["max_tokens"] == 1
                            and job["payload"]["top_logprobs"] == 10
                            and job["payload"]["messages"][0] == {"role": "system", "content": "逐字指南\n"}
                            for job in batch.await_args_list[0].args[0]))

    async def test_local_scope_preserves_raw_response_and_charges_zero(self):
        from hai.scope import LocalScope

        body = b'{ "usage": { "prompt_tokens": 41, "completion_tokens": 1 } }\r\n'
        calls = []

        def serve(request):
            calls.append(request)
            return httpx.Response(200, content=body, request=request)

        with tempfile.TemporaryDirectory() as directory:
            runs = Path(directory)
            job = {"cache_scope": "scope-test", "payload": {"messages": []}}
            async with httpx.AsyncClient(transport=httpx.MockTransport(serve)) as http:
                with patch("hai.scope.llm.RUNS_DIR", runs):
                    cpu = LocalScope({"model": "test", "runtime": "cpu"})
                    _, digest = await cpu._request(http, job)
                    _, repeated = await cpu._request(http, job)
                    _, vulkan = await LocalScope({"model": "test", "runtime": "vulkan"})._request(http, job)
            self.assertEqual(len(calls), 2)
            self.assertEqual(digest, repeated)
            self.assertNotEqual(digest, vulkan)
            response = runs / "cache" / digest[:2] / f"{digest}.json"
            self.assertEqual(response.read_bytes(), body)
            self.assertEqual(json.loads(response.with_suffix(".request").read_bytes())["identity"]["runtime"], "cpu")
            ledger = [json.loads(line) for line in (runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([(row["request_hash"], row["cost_cny"]) for row in ledger], [(digest, 0), (vulkan, 0)])

    async def test_invalid_scope_keeps_both_attempts_without_publishing_a_score(self):
        import run_candidates
        from hai.scope import LocalScope

        guide = parse_guide("# Guide\n## Rule\nContent\n", "G-2")
        edit = Edit("W2-baseline", "Rule", "add_example", "Sample", "Condition", "", "generated")
        item = Item("t1", "socialtc", "text", "test", ())
        entry = {"revisions": [{"revision_id": edit.edit_id, "edit": asdict(edit)}]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            pilot = Path(directory)
            audit_path = pilot / "audit.json"
            audit_path.write_text(json.dumps({"publication": entry, "scope": {}, "scope_sha256": {}}), encoding="utf-8")
            with (
                patch.object(run_candidates, "PILOT", pilot),
                patch.object(run_candidates, "_manifest", return_value={"W2": entry}),
                patch.object(run_candidates, "_verify_publication", return_value=entry),
                patch.object(run_candidates, "build_local_scope", return_value=LocalScope({"model": "mock"})),
                patch.object(LocalScope, "batch", side_effect=[[({}, "one")], [({}, "two")]]) as batch,
            ):
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "invalid D10 logprobs"):
                        await run_candidates._run_locked(
                            "W2", [item], guide, "", (), None, "", None, audit_path,
                            generate_only=False, scope_runtime="cpu", scope_parallel=4, scope_context=4096,
                        )
            self.assertEqual(batch.await_count, 2)
            audit = json.loads(audit_path.read_bytes())
            self.assertFalse(audit["complete"])
            self.assertFalse((pilot / "results/scope/W2-baseline.jsonl").exists())
            self.assertEqual(audit["scope_sha256"], {})
            self.assertEqual(audit["scope"][edit.edit_id], [{
                "item_id": item.id, "method": "d10_invalid", "valid": False, "request_hashes": ["one", "two"],
            }])

    def test_iav_rejects_scope_with_faked_validity_or_result(self):
        import run_iav
        from hai import llm, prompts, scope

        item = Item("t1", "socialtc", "text", "test", ())
        edit = Edit("W2-baseline", "Rule", "add_example", "Sample", "Condition", "", "generated")
        guide = "# Guide\n"
        identity = {
            "method": "D10", "model": scope.MODEL, "endpoint": scope.ENDPOINT, "parameters": scope.PARAMS,
            "prompt_sha256": sha256(prompts.SCOPE_PROMPT.encode("utf-8")).hexdigest(),
            "runtime": "cpu", "parallel": 4, "context": 4096, "threads": 8, "cache_reuse": 256, "gpu_layers": 0,
            "gguf_sha256": "a" * 64, "binary_sha256": {"llama-server.exe": "b" * 64},
        }
        request = {
            "identity": identity, "cache_scope": "task11:d10:scope:W2-baseline:t1:0",
            "payload": {"model": scope.GGUF, **scope.PARAMS, "messages": [
                {"role": "system", "content": guide},
                {"role": "user", "content": prompts.SCOPE_PROMPT.format(
                    text=item.text, applies_when=edit.applies_when, excludes=edit.excludes,
                )},
            ]},
        }
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = sha256(canonical).hexdigest()
        evidence = {"item_id": item.id, "valid": True, "method": "d10_logprobs", "request_hashes": [digest]}
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory, patch.object(
            llm, "RUNS_DIR", Path(directory)
        ):
            root = Path(directory)
            path = root / f"{edit.edit_id}.jsonl"
            path.write_bytes(b'{"item_id":"t1","p":0.5}\n')
            audit = {
                "world": "W2", "complete": True, "scope_identity": identity,
                "scope": {edit.edit_id: [evidence]}, "scope_sha256": {edit.edit_id: sha256(path.read_bytes()).hexdigest()},
            }
            cache = root / "cache" / digest[:2] / f"{digest}.json"
            cache.parent.mkdir(parents=True)
            cache.with_suffix(".request").write_bytes(canonical)
            cache.write_text(json.dumps({"choices": [{"logprobs": {"content": [{
                "token": "?", "logprob": -1, "top_logprobs": [{"token": "?", "logprob": -1}],
            }]}}]}), encoding="utf-8")
            def load():
                return run_iav._read_scope(path, {"t1": item}, audit, "W2", edit, guide, {digest: {
                    "model": scope.MODEL, "cache_scope": request["cache_scope"], "cost_cny": 0,
                }})
            self.assertEqual(load(), {"t1": 0.5})
            original = path.read_bytes()
            path.write_bytes(original.replace(b"0.5", b"0.4"))
            with self.assertRaisesRegex(ValueError, "hash"):
                load()
            path.write_bytes(original)
            evidence["valid"] = False
            with self.assertRaisesRegex(ValueError, "invalid D10"):
                load()
            evidence["valid"] = True
            cache.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid D10"):
                load()
            identity["method"] = "binary"
            with self.assertRaisesRegex(ValueError, "D10.*identity"):
                load()

    def test_preflight_blocks_before_writing_if_deletions_missing(self):
        import run_candidates

        with tempfile.TemporaryDirectory() as directory:
            pilot = Path(directory)
            errors = StringIO()
            with patch.object(run_candidates, "PILOT", pilot), redirect_stderr(errors):
                self.assertEqual(run_candidates.main(["--world", "W2", "--run"]), 1)
            self.assertIn("guides/deletions.json", errors.getvalue())
            self.assertEqual(list(pilot.iterdir()), [])

    def test_preflight_reports_shared_spans_before_reading_triage(self):
        import run_candidates

        deleted = "单向信息发布"
        leakage = "不包含：单向信息发布、无实质内容的客套话"
        match = "向信息发布、无实"
        source = ("# 试验\n## 类别定义\n#### 甲\n#### 乙\n"
                  f"{leakage}\n另一个条款：{match}\n")
        with tempfile.TemporaryDirectory() as directory:
            pilot = Path(directory)
            world = pilot / "guides/W3"
            world.mkdir(parents=True)
            (pilot / "guides/G.md").write_text(source, encoding="utf-8", newline="\n")
            (world / "G-3.md").write_text(source.replace(deleted, ""), encoding="utf-8", newline="\n")
            (pilot / "guides/deletions.json").write_text(json.dumps([
                {"world": "W3", "exact_text": deleted, "leakage_text": leakage,
                 "categories": ["甲", "乙"], "pool_count": 80}
            ]), encoding="utf-8")
            with (patch.object(run_candidates, "PILOT", pilot),
                  patch.object(run_candidates.run_triage, "_verify") as triage,
                  self.assertRaisesRegex(ValueError, "W3.*eight")):
                run_candidates.preflight("W3")
            triage.assert_not_called()

    def test_preflight_rejects_rule_leak_before_reading_group_inputs(self):
        import run_candidates

        with tempfile.TemporaryDirectory() as directory:
            pilot = Path(directory)
            world = pilot / "guides/W3"
            world.mkdir(parents=True)
            (world / "rules.json").write_text(json.dumps([{"rule": "retained-phrase"}]), encoding="utf-8")
            with (patch.object(run_candidates, "PILOT", pilot),
                  patch.object(run_candidates, "_deletion", return_value=("omit", "omit retained-phrase", ())),
                  patch.object(run_candidates.run_groups, "load_inputs", side_effect=AssertionError("read groups")),
                  self.assertRaisesRegex(ValueError, "W3.*rules.json.*eight")):
                run_candidates.preflight("W3")

    def test_zero_seed_fallback_requires_fresh_group_evidence(self):
        import run_candidates

        with tempfile.TemporaryDirectory() as directory:
            triage_path = Path(directory) / "W2.jsonl"
            inputs = {"guides/W2/G-2.md": "original-sha"}
            group_evidence = {"counts": {"seed": {"groups": 0, "grouped_items": 0},
                                         "eval": {"groups": 10}}, "inputs": inputs}
            with (patch.object(run_candidates.run_triage, "_path", return_value=triage_path),
                  patch.object(run_candidates.run_triage, "_verify") as triage,
                  patch.object(run_candidates.run_groups, "_verify", return_value=group_evidence) as groups):
                self.assertEqual(run_candidates._seed_triage("W2", inputs), [])
                with self.assertRaisesRegex(ValueError, "changed"):
                    run_candidates._seed_triage("W2", {"guides/W2/G-2.md": "new-sha"})
                group_evidence["counts"]["seed"] = {"groups": 1, "grouped_items": 4}
                with self.assertRaisesRegex(ValueError, "triage"):
                    run_candidates._seed_triage("W2", inputs)
                group_evidence["counts"]["seed"] = {"groups": 0, "grouped_items": 0}
                groups.side_effect = ValueError("stale evidence")
                with self.assertRaisesRegex(ValueError, "stale evidence"):
                    run_candidates._seed_triage("W2", inputs)
                triage.assert_not_called()
                triage_path.write_text("", encoding="utf-8")
                triage.side_effect = ValueError("stale triage")
                with self.assertRaisesRegex(ValueError, "stale triage"):
                    run_candidates._seed_triage("W2", inputs)
                triage.assert_called_once_with("W2")

    async def test_world_manifest_and_scope_include_baseline(self):
        import run_candidates
        from hai.candidates import Selection
        from hai.scope import LocalScope

        guide = parse_guide("# 实验\n## 规则\n现有条文\n", "G-1")
        items = [Item("seed", "socialtc", "文本甲", "seed", ()),
                 Item("dev", "socialtc", "文本乙", "dev", ()),
                 Item("test", "socialtc", "文本丙", "test", ())]
        edit = {"target_title": "规则", "op": "add_example", "text": "补充规则",
                "applies_when": "适用条件", "excludes": ""}
        payload = json.dumps({width: edit for width in ("narrow", "medium", "broad")})

        async def completion(*args, **kwargs):
            scope = kwargs["cache_scope"]
            if ":gen:" in scope:
                self.assertIn('=====规则表=====\n[{"category":"甲"}]', args[2])
                self.assertEqual(kwargs["max_tokens"], 900)
                if scope.endswith(":0"):
                    return {"text": "{", "request_hash": scope}
            else:
                self.assertNotIn("=====规则表=====", args[2])
            result = '{"reason":"这是理由"}' if ":reason:" in scope else payload
            return {"text": result, "request_hash": scope}

        scope_attempts = []

        async def batch(jobs):
            first_scope = jobs[0]["cache_scope"]
            scope_attempts.append(first_scope)
            manifest = json.loads((pilot / "results/revision_manifest.json").read_text(encoding="utf-8"))
            manifest_rows = manifest["W1"]["revisions"]
            self.assertEqual(len(manifest_rows), 7)
            self.assertTrue(all((pilot / row["guide"]).is_file() for row in manifest_rows))
            audit = json.loads((pilot / "runs/candidates/W1.json").read_text(encoding="utf-8"))
            self.assertFalse(audit["complete"])
            if len(scope_attempts) == 2:
                raise OSError("scope interruption")
            return [({"choices": [{"logprobs": {"content": [
                {"token": "是", "logprob": 0, "top_logprobs": [{"token": "是", "logprob": 0}]}
            ]}}]}, job["cache_scope"]) for job in jobs]

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            pilot = Path(directory)
            references = pilot / "refs.jsonl"
            references.write_text('{"item_id":"seed","label":"甲"}\n{"item_id":"dev","label":"乙"}\n',
                                  encoding="utf-8")
            with (patch.object(run_candidates, "PILOT", pilot),
                  patch.object(refs, "REFS_PATH", references),
                  patch.object(refs, "ACCESS_LOG_PATH", pilot / "access.jsonl"),
                  patch("hai.candidates.llm.chat", side_effect=completion),
                  patch("run_candidates.build_local_scope", return_value=LocalScope(
                      {"model": "D10-test", "parallel": 4})),
                  patch("hai.scope.LocalScope.batch", side_effect=batch)):
                inputs = ("W1", items, guide, "被删除的独立条款段落", ("甲", "乙"),
                          Selection(("seed",), (), ("dev",)), '[{"category":"甲"}]')
                await run_candidates.run_world(*inputs, generate_only=True)
                self.assertEqual(scope_attempts, [])
                old_scope = pilot / "results/scope/W1-R-narrow.jsonl"
                old_scope.parent.mkdir(parents=True)
                old_content = b'{"item_id":"dev","p":1.0}\n'
                old_scope.write_bytes(old_content)
                audit_path = pilot / "runs/candidates/W1.json"
                old_audit = json.loads(audit_path.read_bytes())
                old_audit["scope"]["W1-R-narrow"] = [{"method": "text", "request_hashes": ["binary"]}]
                audit_path.write_text(json.dumps(old_audit), encoding="utf-8")
                accesses = (pilot / "access.jsonl").read_bytes()
                published_guide = pilot / "guides/W1/W1-R-narrow.md"
                unchanged = published_guide.read_bytes()
                published_guide.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "guide.*changed"):
                    await run_candidates.run_world(*inputs)
                published_guide.write_bytes(unchanged)
                with patch("hai.candidates.llm.chat", side_effect=AssertionError("regeneration")):
                    with self.assertRaisesRegex(OSError, "scope interruption"):
                        await run_candidates.run_world(*inputs)
                    await run_candidates.run_world(*inputs)
                    await run_candidates.run_world(*inputs)
                self.assertEqual((pilot / "access.jsonl").read_bytes(), accesses)
                self.assertEqual(len(scope_attempts), 8)
                self.assertEqual(scope_attempts[1], scope_attempts[2])
                self.assertEqual(scope_attempts.count(scope_attempts[0]), 1)
            manifest = json.loads((pilot / "results/revision_manifest.json").read_text(encoding="utf-8"))
            revisions = manifest["W1"]["revisions"]
            self.assertEqual(len(revisions), 7)
            baseline = next(row for row in revisions if row["role"] == "baseline")
            self.assertEqual(baseline["revision_id"], "W1-baseline")
            self.assertEqual(Edit(**baseline["edit"]).edit_id, "W1-baseline")
            self.assertIn("补充规则", (pilot / baseline["guide"]).read_text(encoding="utf-8"))
            scope_path = pilot / "results/scope/W1-baseline.jsonl"
            self.assertEqual([json.loads(line) for line in scope_path.read_text(encoding="utf-8").splitlines()],
                             [{"item_id": "test", "p": 1.0}])
            audit = json.loads((pilot / "runs/candidates/W1.json").read_text(encoding="utf-8"))
            self.assertTrue(audit["complete"])
            self.assertEqual(json.loads((pilot / "results/scope_binary/W1.audit.json").read_bytes()), old_audit)
            self.assertEqual((pilot / "results/scope_binary/W1-R-narrow.jsonl").read_bytes(), old_content)
            self.assertEqual(audit["scope_identity"]["model"], "D10-test")


if __name__ == "__main__":
    unittest.main()
