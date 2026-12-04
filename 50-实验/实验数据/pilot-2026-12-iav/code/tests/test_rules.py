import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

from hai import llm, refs
from hai.guide import render
from hai.rules import extract_rules, infer_rules, neighbors, parse_rule
from hai.schemas import Guide, Item, RuleEntry, Section
from run_rules import build_world


BASE_FIELDS = {
    "conditions": ["A condition"],
    "exclusions": [],
    "priority_over": ["B"],
    "competes_with": [],
    "source_title": "Definitions",
}
GUIDE = Guide("G-1", "G", (Section("S1", "Definitions", 1, "# Initial A and B\n"),), ("A", "B"))
RULE = RuleEntry("source-A", "A", ("A condition",), (), ("B",), (), "Definitions", "guide")


def reply(fields, request_hash="h"):
    return {"text": json.dumps(fields), "request_hash": request_hash}


class TestRules(IsolatedAsyncioTestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        ref_file = self.root / "refs.jsonl"
        ref_file.write_text(
            '{"item_id":"s1","label":"A"}\n{"item_id":"d1","label":"B"}\n'
            '{"item_id":"t1","label":"B"}\n', encoding="utf-8",
        )
        self.access_log = self.root / "access.jsonl"
        for field, path in (("REFS_PATH", ref_file), ("ACCESS_LOG_PATH", self.access_log)):
            p = patch.object(refs, field, path)
            self.addCleanup(p.stop)
            p.start()
        self.seed = Item("s1", "socialtc", "seed example", "seed", ())
        self.dev = Item("d1", "socialtc", "dev example", "dev", ())
        self.test_item = Item("t1", "socialtc", "test example", "test", ())

    def test_rule_schema(self):
        for fields in (
            {k: v for k, v in BASE_FIELDS.items() if k != "exclusions"},
            {**BASE_FIELDS, "priority_over": ["outside"]},
            {**BASE_FIELDS, "competes_with": ["outside"]},
            {**BASE_FIELDS, "conditions": "not a list"},
            {**BASE_FIELDS, "conditions": ["词" * 41]},
        ):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                parse_rule(json.dumps(fields), "A", GUIDE.labels)
        with self.assertRaises(ValueError):
            parse_rule(json.dumps(BASE_FIELDS), "outside", GUIDE.labels)

    async def test_infer_appends_only(self):
        prior = [RULE]
        with patch.object(llm, "chat", side_effect=[
            reply({"conditions": ["A condition", "New condition", "New condition"], "competes_with": ["B"]}),
            reply({"conditions": [], "competes_with": []}),
        ]):
            result = await infer_rules(GUIDE, prior, [self.seed])
        self.assertEqual(prior, [RULE])
        self.assertIs(result[0], RULE)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[1].origin, "inferred")
        self.assertEqual(result[1].conditions, ("New condition",))
        self.assertEqual(result[1].competes_with, ("B",))
        self.assertEqual(result[1].source_title, "Definitions")

    async def test_infer_seed_only(self):
        empty = reply({"conditions": [], "competes_with": []})
        with patch.object(llm, "chat", return_value=empty) as chat:
            with self.assertRaises(ValueError):
                await infer_rules(GUIDE, [RULE], [self.seed, self.dev])
            self.assertEqual(chat.await_count, 0)
            self.assertFalse(self.access_log.exists())
            await infer_rules(GUIDE, [RULE], [self.seed])
        rows = [json.loads(line) for line in self.access_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["item_id"], row["purpose"]) for row in rows], [("s1", "seed")])

    def test_neighbors_bidirectional(self):
        third = RuleEntry("source-C", "C", (), (), (), ("B",), "Other", "guide")
        self.assertEqual(neighbors([RULE, third], {"B", "missing"}), {"A", "B", "C", "missing"})
        self.assertEqual(neighbors([RULE, third], {"A"}), {"A", "B"})
        self.assertEqual(neighbors([RULE, third], {"C"}), {"C", "B"})

    def make_world(self, world, dataset):
        world_dir = self.root / "guides" / world
        world_dir.mkdir(parents=True)
        if dataset == "socialtc":
            md = "# SocialTC\n## 类别定义\n### 任务\n#### A\n初始文字{label}\n#### B\n初始文字\n"
            (self.root / "guides" / "G.md").write_text(md + "删除的文字", encoding="utf-8")
            src = world_dir / f"G-{world[1]}.md"
        else:
            md = "# ToxiCN\n## 本包任务与标签\nGuide T\n"
            src = world_dir / "G.md"
        src.write_bytes(md.encode("utf-8"))
        data = self.root / "data"
        data.mkdir(exist_ok=True)
        items = [self.seed, self.dev, self.test_item]
        (data / f"{dataset}.jsonl").write_text(
            "".join(json.dumps({**asdict(item), "dataset": dataset}) + "\n" for item in items),
            encoding="utf-8",
        )
        return md

    async def test_prompt_uses_initial_guide(self):
        initial = self.make_world("W1", "socialtc")
        empty = reply({"conditions": [], "competes_with": []})
        with patch.object(llm, "chat", side_effect=[reply(BASE_FIELDS), reply(BASE_FIELDS), empty, empty]) as chat:
            entries, audits = await build_world(self.root, "W1", oracle=False)
        self.assertEqual(len(entries), 2)
        self.assertEqual(len(audits), 4)
        for call in chat.await_args_list[:2]:
            sent = call.kwargs["user"]
            self.assertEqual(sent.split("=====指南=====\n", 1)[1], initial)
            self.assertEqual(call.kwargs["model"], llm.MODELS["STRONG"])

    async def test_oracle_uses_all_splits_and_separate_path(self):
        self.make_world("W2", "socialtc")
        source = reply(BASE_FIELDS)
        empty = reply({"conditions": [], "competes_with": []})
        with patch.object(llm, "chat", side_effect=[source, source, empty, empty]) as chat:
            await build_world(self.root, "W2", oracle=True)
        self.assertIn("删除的文字", chat.await_args_list[0].kwargs["user"])
        self.assertTrue((self.root / "results" / "oracle_rules" / "W2.json").is_file())
        self.assertFalse((self.root / "guides" / "W2" / "rules.json").exists())
        rows = [json.loads(line) for line in self.access_log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["item_id"], row["purpose"]) for row in rows],
                         [("s1", "oracle_eval"), ("d1", "oracle_eval"), ("t1", "oracle_eval")])

    async def test_all_world_entries_use_the_expected_initial_path(self):
        for world, dataset in (("W2", "socialtc"), ("W3", "socialtc"), ("T", "toxicn")):
            with self.subTest(world=world):
                md = self.make_world(world, dataset)
                fields = {**BASE_FIELDS, "priority_over": []}
                empty = reply({"conditions": [], "competes_with": []})
                if dataset == "toxicn":
                    refs.REFS_PATH.write_text('{"item_id":"s1","label":"有毒"}\n', encoding="utf-8")
                with patch.object(llm, "chat", side_effect=[reply(fields), reply(fields), empty, empty]) as chat:
                    await build_world(self.root, world, oracle=False)
                self.assertTrue((self.root / "guides" / world / "rules.json").is_file())
                self.assertTrue(chat.await_args_list[0].kwargs["user"].endswith(md))

    async def test_failed_parse_retried_once_and_audited(self):
        audits = []
        bad_missing = reply({}, "first")
        bad_category = reply({**BASE_FIELDS, "competes_with": ["C"]}, "second")
        with patch.object(llm, "chat", side_effect=[bad_missing, reply(BASE_FIELDS, "third"), bad_category]) as chat:
            rules = await extract_rules(GUIDE, audit=audits)
        self.assertEqual([rule.category for rule in rules], ["B"])
        self.assertNotEqual(chat.await_args_list[0].kwargs["cache_scope"],
                            chat.await_args_list[2].kwargs["cache_scope"])
        self.assertEqual(
            [(r["category"], r["request_hashes"], r["valid"]) for r in audits],
            [("A", ["first", "second"], False), ("B", ["third"], True)],
        )

    async def test_missing_initial_guide_stops_oracle_before_requests(self):
        with patch.object(llm, "chat") as chat:
            with self.assertRaises(FileNotFoundError):
                await build_world(self.root, "W3", oracle=True)
        self.assertEqual(chat.await_count, 0)

    async def test_world_rule_tables_follow_replacement_guide_hash(self):
        from hashlib import sha256
        from run_rules import verify_world

        md = self.make_world("W1", "socialtc")
        first_hash = sha256(md.encode("utf-8")).hexdigest()
        fields = {**BASE_FIELDS, "priority_over": []}
        empty = reply({"conditions": [], "competes_with": []}, "h")
        raw = self.root / "runs" / "cache" / "h" / "h.json"
        raw.parent.mkdir(parents=True)
        raw.write_text("{}", encoding="utf-8")
        source = reply(fields)
        inferred = reply({"conditions": ["New condition"], "competes_with": []})
        with patch.object(llm, "chat", side_effect=[source, source, inferred, inferred] * 2) as chat:
            await build_world(self.root, "W1", oracle=False, expected_guide_sha256=first_hash)
            await build_world(self.root, "W1", oracle=True, expected_guide_sha256=first_hash)
        initial_scope = [call.kwargs["cache_scope"] for call in chat.await_args_list]
        self.assertEqual(verify_world(self.root, "W1", oracle=False, expected_guide_sha256=first_hash), (3, 1, 0, 4))
        self.assertEqual(verify_world(self.root, "W1", oracle=True, expected_guide_sha256=first_hash), (4, 2, 0, 4))
        guide_path = self.root / "guides" / "W1" / "G-1.md"
        guide_path.write_bytes((md + "new deletion").encode("utf-8"))
        second_hash = sha256(guide_path.read_bytes()).hexdigest()
        for oracle in (False, True):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                verify_world(self.root, "W1", oracle=oracle, expected_guide_sha256=second_hash)
            with patch.object(llm, "chat") as chat:
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    await build_world(self.root, "W1", oracle=oracle, expected_guide_sha256=first_hash)
                self.assertEqual(chat.await_count, 0)
        source = reply(fields)
        with patch.object(llm, "chat", side_effect=[source, source, empty, empty]) as chat:
            await build_world(self.root, "W1", oracle=True, expected_guide_sha256=second_hash)
        self.assertNotEqual(chat.await_args_list[0].kwargs["cache_scope"], initial_scope[4])
        self.assertEqual(verify_world(self.root, "W1", oracle=True, expected_guide_sha256=second_hash), (2, 0, 0, 4))

    async def test_extract_and_infer_use_their_planned_token_limits(self):
        source = reply(BASE_FIELDS)
        inferred = reply({"conditions": [], "competes_with": []})
        with patch.object(llm, "chat", side_effect=[source, source, inferred, inferred]) as chat:
            extracted = await extract_rules(GUIDE)
            await infer_rules(GUIDE, extracted, [self.seed])
        self.assertEqual([call.kwargs.get("max_tokens") for call in chat.await_args_list],
                         [300, 300, 900, 900])
