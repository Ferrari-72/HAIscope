import asyncio
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hai import llm, module1, refs
from hai.schemas import Annotation, Group, Guide, Item, Section
import run_groups


GUIDE = Guide("G", None, (Section("S1", "说明", 1, "# 说明"),), ("甲", "乙"))


def annotations(item_ids, *, version="G-1"):
    return {
        agent: [
            Annotation(item_id, agent, version, 0, "base", label, rule, "理由。", True, "hash")
            for item_id in item_ids
        ]
        for agent, label, rule in (("A", "甲", "甲类定义"), ("B", "乙", "其他章节"))
    }


class GroupTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(module1, "_GUIDES_DIR", self.root))
        for world in ("W1", "T"):
            folder = self.root / world
            folder.mkdir()
            entries = [{"category": "甲", "source_title": "甲类定义"}]
            if world == "T":
                entries.append({"category": "乙", "source_title": "甲类定义"})
            (folder / "rules.json").write_text(json.dumps(entries), encoding="utf-8")

    def test_signature_normalizes_rule(self):
        anns = annotations(["socialtc-1", "socialtc-2"])
        anns["A"][1] = Annotation(
            "socialtc-2", "A", "G-1", 0, "base", "甲", "## ２.１ 《甲类定义》", "理由。", True, "hash",
        )
        self.assertEqual(module1.signature("socialtc-1", anns), "甲 | 甲 | 乙 | other")
        self.assertEqual(module1.signature("socialtc-2", anns), "甲 | 甲 | 乙 | other")

    def test_signature_uses_agent_label_for_shared_title(self):
        anns = annotations(["toxicn-1"], version="G")
        anns["B"][0] = Annotation(
            "toxicn-1", "B", "G", 0, "base", "乙", "甲类定义", "理由。", True, "hash",
        )
        self.assertEqual(module1.signature("toxicn-1", anns), "甲 | 甲 | 乙 | 乙")

    def test_group_min_size(self):
        ids = ["socialtc-1", "socialtc-2"]
        self.assertEqual(module1.make_groups("W1", ids, annotations(ids)), [])

    def test_group_cap(self):
        ids = [f"socialtc-{n}" for n in range(15)]
        anns = annotations(ids)
        group, = module1.make_groups("W1", ids, anns)
        self.assertEqual(len(set(group.item_ids)), 12)
        self.assertLessEqual(set(group.item_ids), set(ids))
        self.assertEqual(module1.make_groups("W1", list(reversed(ids)), anns), [group])

    def test_ref_purpose(self):
        items = [
            Item("socialtc-1", "socialtc", "种子", "seed", ()),
            Item("socialtc-2", "socialtc", "开发", "dev", ()),
            Item("socialtc-3", "socialtc", "测试", "test", ()),
        ]
        references = self.root / "refs.jsonl"
        references.write_text(
            "\n".join(json.dumps({"item_id": item.id, "label": "甲"}) for item in items), encoding="utf-8",
        )
        access_log = self.root / "ref_access.jsonl"
        with patch.object(refs, "REFS_PATH", references), patch.object(refs, "ACCESS_LOG_PATH", access_log):
            result = module1.error_items("W1", annotations([item.id for item in items]), items)
        self.assertEqual(result, ["socialtc-1", "socialtc-2"])
        accesses = [json.loads(line) for line in access_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["item_id"], row["purpose"]) for row in accesses], [
            ("socialtc-1", "seed"), ("socialtc-2", "group_eval"),
        ])

    def test_invalid_summary_retries_and_is_audited(self):
        item = Item("toxicn-1", "toxicn", "样本文本", "seed", ())
        group = Group("T-seed-1", "T", "甲 | 甲 | 乙 | other", (item.id,), "")
        responses = iter([
            {"text": "甲" * 81, "request_hash": "first"},
            {"text": "样本 toxicn-1 被误判。", "request_hash": "retry"},
        ])

        async def chat(**kwargs):
            self.assertEqual(kwargs["model"], llm.MODELS["STRONG"])
            self.assertTrue(kwargs["user"].startswith(
                "以下样本被模型以相同方式标注。用一句话（≤80字）概括它们的共同错误模式，不要提样本编号。",
            ))
            self.assertIn("样本文本", kwargs["user"])
            self.assertNotIn(item.id, kwargs["user"])
            return next(responses)

        audit = {}
        with patch.object(llm, "chat", chat):
            result = asyncio.run(module1.summarize(group, [item], GUIDE, audit=audit))
        self.assertEqual(result, "")
        self.assertFalse(audit["valid"])
        self.assertEqual(audit["request_hashes"], ["first", "retry"])

    def test_group_sources_are_separate(self):
        items = [
            Item(f"socialtc-{n}", "socialtc", "文本", "seed" if n <= 3 else "dev", ())
            for n in range(1, 6)
        ]
        with patch.object(refs, "get", return_value="甲"):
            groups, counts = run_groups.prepare_groups("W1", items, annotations([item.id for item in items]))
        self.assertEqual([(source, group.group_id, group.item_ids) for source, group in groups], [
            ("seed", "W1-seed-1", ("socialtc-1", "socialtc-2", "socialtc-3")),
        ])
        self.assertEqual(counts["seed"]["groups"], 1)
        self.assertEqual(counts["seed"]["grouped_items"], 3)
        self.assertEqual(counts["eval"]["groups"], 0)
        self.assertEqual(counts["eval"]["errors"], 2)

    def test_empty_result_has_verifiable_completion(self):
        items = [Item("toxicn-1", "toxicn", "文本", "seed", ())]
        anns = annotations(["toxicn-1"], version="G")
        result_path = self.root / "results" / "groups.jsonl"
        audit_dir = self.root / "runs" / "groups"
        self.enterContext(patch.multiple(run_groups, ROOT=self.root, RESULT_PATH=result_path, AUDIT_DIR=audit_dir))
        with self.assertRaises(FileNotFoundError):
            run_groups._verify("T")
        with (
            patch.object(run_groups, "load_inputs", return_value=(items, GUIDE, anns, {})),
            patch.object(refs, "get", return_value="甲"),
            patch.object(llm, "chat", side_effect=AssertionError("zero groups require no requests")),
            redirect_stdout(StringIO()),
        ):
            asyncio.run(run_groups._run("T", count_only=False, max_summary_requests=0))
        audit = run_groups._verify("T")
        self.assertEqual(result_path.read_text(encoding="utf-8"), "")
        self.assertTrue(audit["complete"])
        self.assertEqual(audit["counts"]["seed"]["errors"], 1)
        self.assertEqual(audit["counts"]["seed"]["groups"], 0)
        self.assertEqual(audit["counts"]["eval"]["groups"], 0)
        self.assertEqual(audit["summary_requests"], [])
