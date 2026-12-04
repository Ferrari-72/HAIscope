import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch

from hai import annotate
from hai.schemas import Guide, Item, Section


LABELS = ("甲", "乙")
VALID = '{"label":"甲","rule":"甲的定义","reason":"符合甲的条件。"}'
GUIDE = Guide("G", None, (Section("S1", "说明", 1, "# 说明"),), LABELS)
ITEMS = [
    Item("socialtc-1", "socialtc", "第一条", "dev", ()),
    Item("socialtc-2", "socialtc", "第二条", "dev", ()),
]


def _response(text, request_hash):
    return {"text": text, "request_hash": request_hash}


class ParseTests(TestCase):
    def test_parse_valid(self):
        self.assertEqual(annotate.parse(VALID, LABELS), ("甲", "甲的定义", "符合甲的条件。", True))

    def test_parse_label_not_in_set(self):
        self.assertFalse(annotate.parse('{"label":"丙","rule":"","reason":""}', LABELS)[3])

    def test_parse_strips_fence(self):
        self.assertEqual(annotate.parse(f"```json\n{VALID}\n```", LABELS), annotate.parse(VALID, LABELS))


class AnnotateTests(IsolatedAsyncioTestCase):
    async def test_pro_proxy_preserves_agent_and_separates_scope_on_retry(self):
        model = "Pro/Qwen/Qwen2.5-7B-Instruct"
        item = Item("item", "socialtc", "text", "test", ())
        with TemporaryDirectory() as directory, patch.object(
            annotate.llm, "RUNS_DIR", Path(directory)
        ), patch.object(annotate.llm, "run_batch", side_effect=[
            [_response(VALID, "free")], [_response("invalid", "paid-0")], [_response(VALID, "paid-1")],
        ]) as run_batch:
            await annotate.annotate([item], GUIDE, "PROXY", cell="oracle")
            result = await annotate.annotate([item], GUIDE, "PROXY", cell="oracle", model_override=model)
            payloads = [call.args[0][0] for call in run_batch.await_args_list]
            prefix = ["annotate", "socialtc", "G", "item", 0, "oracle"]
            self.assertEqual([json.loads(job["cache_scope"]) for job in payloads], [
                [*prefix, 0], [*prefix, 0, model], [*prefix, 1, model],
            ])
            self.assertEqual([job["model"] for job in payloads], [
                "Qwen/Qwen2.5-7B-Instruct", model, model,
            ])
            self.assertEqual((result[0].agent, result[0].request_hash), ("PROXY", "paid-1"))

    async def test_free_profile_routes_mixed_datasets_and_preserves_retry_models(self):
        toxic_item = Item("toxicn-1", "toxicn", ITEMS[0].text, "dev", ())
        items = [ITEMS[0], toxic_item]
        expected_models = {
            "A": ("Qwen/Qwen3-8B", "deepseek-ai/DeepSeek-V4.1-Flash"),
            "B": ("THUDM/GLM-4-9B-0414", "zai-org/GLM-5.3-Flash"),
        }
        for agent, models in expected_models.items():
            with self.subTest(agent=agent), TemporaryDirectory() as directory, patch.object(
                annotate.llm, "_ANNOTATION_PROFILE", "free"
            ), patch.object(annotate.llm, "RUNS_DIR", Path(directory)), patch.object(
                annotate.llm, "run_batch",
                side_effect=[
                    [_response("无效", "s0"), _response("无效", "t0")],
                    [_response(VALID, "s1"), _response(VALID, "t1")],
                ],
            ) as run_batch:
                result = await annotate.annotate(items, GUIDE, agent)
                first, retry = [call.args[0] for call in run_batch.await_args_list]
                for index, model in enumerate(models):
                    self.assertEqual(first[index]["model"], model)
                    self.assertEqual(retry[index]["model"], model)
                    self.assertEqual(first[index]["user"], retry[index]["user"])
                    self.assertEqual(first[index]["system"], retry[index]["system"])
                    scope = ["annotate", items[index].dataset, "G", items[index].id, 0, "base"]
                    self.assertEqual(json.loads(first[index]["cache_scope"]), [*scope, 0])
                    self.assertEqual(json.loads(retry[index]["cache_scope"]), [*scope, 1])
                    annotation_file = (
                        Path(directory) / "ann" / items[index].dataset / "G" / agent / "rep0-base.jsonl"
                    )
                    row = json.loads(annotation_file.read_text(encoding="utf-8"))
                    self.assertEqual(row["item_id"], items[index].id)
                    self.assertEqual(row["request_hash"], result[index].request_hash)
                    self.assertTrue(result[index].valid)

    async def test_invalid_retried_once(self):
        batches = [[_response("无效", "first")], [_response("仍无效", "second")]]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(annotate.llm, "RUNS_DIR", root), patch.object(
                annotate.llm, "run_batch", side_effect=batches
            ) as run_batch:
                result = await annotate.annotate(ITEMS[:1], GUIDE, "A", rep=1, cell="L")
            output = root / "ann/socialtc/G/A/rep1-L.jsonl"
            row, = map(json.loads, output.read_text(encoding="utf-8").splitlines())

        self.assertEqual(run_batch.await_count, 2)
        first, second = [call.args[0][0] for call in run_batch.await_args_list]
        self.assertNotEqual(first["cache_scope"], second["cache_scope"])
        self.assertEqual(first["system"], second["system"])
        self.assertEqual(first["user"], second["user"])
        annotation, = result
        self.assertFalse(annotation.valid)
        self.assertEqual(annotation.request_hash, "second")
        self.assertEqual(row["item_id"], ITEMS[0].id)
        self.assertEqual(row["request_hash"], "second")
        self.assertFalse(row["valid"])

    async def test_system_prefix_identical(self):
        batch = [_response(VALID, "a"), _response(VALID, "b")]
        with TemporaryDirectory() as directory, patch.object(
            annotate.llm, "RUNS_DIR", Path(directory)
        ), patch.object(annotate.llm, "run_batch", return_value=batch) as run_batch:
            await annotate.annotate(ITEMS, GUIDE, "B")
            await annotate.annotate(ITEMS, GUIDE, "B", rep=1)

        first, second = run_batch.await_args_list[0].args[0]
        repeated = run_batch.await_args_list[1].args[0][0]
        self.assertEqual(first["system"], second["system"])
        self.assertEqual(first["system"], repeated["system"])
        self.assertIn("标签。\n=====标注指南开始=====", first["system"])
        self.assertNotEqual(first["user"], second["user"])
        self.assertNotEqual(first["cache_scope"], second["cache_scope"])
        self.assertNotEqual(first["cache_scope"], repeated["cache_scope"])
