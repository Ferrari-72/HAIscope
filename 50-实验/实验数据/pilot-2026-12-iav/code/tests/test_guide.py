from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from hai.guide import apply_edit, delete_span, parse_guide, render
from hai.schemas import Edit
import run_prepare_guides


ROOT = Path(__file__).resolve().parents[5]
SOCIALTC = (
    ROOT / "30-数据/ANT-A/upstream/benchmark/social_text_classification"
    / "social_text_classification_rules_zh.md"
)
TOXICN = (
    ROOT / "50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断"
    / "guides/ToxiCN.md"
)


class GuideTests(TestCase):
    def test_roundtrip(self):
        md = SOCIALTC.read_bytes().decode("utf-8")
        self.assertEqual(render(parse_guide(md, "G")), md)

    def test_socialtc_labels(self):
        guide = parse_guide(SOCIALTC.read_bytes().decode("utf-8"), "G")
        self.assertEqual(guide.labels, (
            "政策法规", "行业规范", "生活常识", "百科知识", "统计数据", "时效资讯",
            "标准流程", "场景化指南", "操作教程", "攻略教程", "问答对话", "点评评价",
            "案例报告", "观点洞察", "解决方案",
        ))

    def test_toxicn_labels(self):
        guide = parse_guide(TOXICN.read_bytes().decode("utf-8"), "G")
        self.assertEqual(guide.labels, ("有毒", "无毒"))

    def test_delete_exact(self):
        md = "前言\r\n\r\n## 三、边界划分\r\n第一条  \r\n第二条\r\n第三条"
        source = parse_guide(md, "G")

        revised = delete_span(source, "第二条\r\n", "G-1")

        self.assertEqual(render(revised), "前言\r\n\r\n## 三、边界划分\r\n第一条  \r\n第三条")
        self.assertEqual(render(source), md)
        self.assertEqual((revised.version_id, revised.parent), ("G-1", "G"))

    def test_delete_ambiguous_raises(self):
        guide = parse_guide("## 三、边界划分\n重复重复重复\n", "G")

        for exact_text in ("重复", "复重复"):
            with self.subTest(exact_text=exact_text), self.assertRaises(ValueError):
                delete_span(guide, exact_text, "G-1")

    def test_delete_absent_raises(self):
        guide = parse_guide("## 三、边界划分\n原条文\n", "G")

        for exact_text in ("不存在", ""):
            with self.subTest(exact_text=exact_text), self.assertRaises(ValueError):
                delete_span(guide, exact_text, "G-1")

    def test_apply_edit_only_target(self):
        md = "# 标题\r\n前文\r\n\r\n## 目标\r\n原文  \r\n\r\n## 其他\r\n原文"
        original = parse_guide(md, "G")
        edit = Edit("e1", "目标", "append", "新增条文", "", "", "test")

        revised = apply_edit(original, edit, "G-1")

        self.assertEqual(revised.sections[0], original.sections[0])
        self.assertEqual(revised.sections[2], original.sections[2])
        self.assertEqual(render(revised), (
            "# 标题\r\n前文\r\n\r\n## 目标\r\n原文  \r\n\r\n新增条文\r\n\r\n## 其他\r\n原文"
        ))
        self.assertEqual(render(original), md)
        self.assertEqual((revised.version_id, revised.parent), ("G-1", "G"))

    def test_apply_edit_falls_back_to_boundary_title(self):
        guide = parse_guide("## 三、边界划分\n原文", "G")
        edit = Edit("e1", "缺失标题", "append", "新增条文", "", "", "test")

        self.assertEqual(
            render(apply_edit(guide, edit, "G-1")),
            "## 三、边界划分\n原文\n\n新增条文\n",
        )

class PrepareWorldTests(TestCase):
    def setUp(self):
        self.pilot = Path(self.enterContext(TemporaryDirectory()))
        self.directory = self.pilot / "guides"
        self.directory.mkdir()
        self.spans = (
            "甲与乙：按是否有正式发布来源区分。\r\n示例：官方发布归甲。  \r\n",
            "甲与丙：按是否提供具体操作区分。\r\n",
            "乙与丙：按是否表达使用评价区分。\r\n示例：用户评价归乙。\r\n",
        )
        self.md = (
            "# 测试指南\r\n## 二、类别定义\r\n### 类别组\r\n"
            "#### 甲\r\n#### 乙\r\n#### 丙\r\n"
            "## 三、边界划分\r\n" + self.spans[0] + "\r\n"
            "### 其他比较\r\n" + self.spans[1] + "\r\n" + self.spans[2]
            + "## 四、其他\r\n边界外文字\r\n"
        )
        self.guide = parse_guide(self.md, "G")
        self.counts = {"甲": 20, "乙": 61, "丙": 60}
        self.manifest = [
            {"world": "W3", "exact_text": self.spans[2], "categories": ["乙", "丙"], "pool_count": 121},
            {"world": "W1", "exact_text": self.spans[0], "categories": ["甲", "乙"], "pool_count": 81},
            {"world": "W2", "exact_text": self.spans[1], "categories": ["甲", "丙"], "pool_count": 80},
        ]

    def write_manifest(self):
        (self.directory / "deletions.json").write_text(
            json.dumps(self.manifest, ensure_ascii=False), encoding="utf-8"
        )

    def test_prepare_worlds_from_reviewed_manifest(self):
        self.write_manifest()
        socialtc = Path("SocialTC.md")
        toxicn = Path("ToxiCN.md")
        (self.pilot / socialtc).write_bytes(self.md.encode("utf-8"))
        (self.pilot / toxicn).write_bytes(TOXICN.read_bytes())
        (self.directory / "G.md").write_bytes(self.md.encode("utf-8"))
        (self.directory / "T").mkdir()
        (self.directory / "T/G.md").write_bytes(TOXICN.read_bytes())
        aggregate = "socialtc dev+test labels: " + json.dumps(self.counts)

        with (
            patch.multiple(
                run_prepare_guides, _PILOT=self.pilot, _ROOT=self.pilot,
                _SOCIALTC=socialtc, _TOXICN=toxicn,
            ),
            patch("sys.argv", ["run_prepare_guides.py", "--data-prep-stdout"]),
            patch("sys.stdin", StringIO(aggregate)),
            patch("sys.stdout", StringIO()),
        ):
            self.assertEqual(run_prepare_guides.main(), 0)

        for index, span in enumerate(self.spans, start=1):
            with self.subTest(world=index):
                world = self.directory / f"W{index}"
                version = f"G-{index}"
                md = (world / f"{version}.md").read_bytes()
                self.assertEqual(md, self.md.replace(span, "").encode("utf-8"))
                meta = json.loads((world / "meta.json").read_bytes())
                self.assertEqual((meta["version_id"], meta["parent"]), (version, "G"))
                self.assertEqual(meta["sha256"], sha256(md).hexdigest())

    def test_malformed_manifest_writes_no_worlds(self):
        invalid_rows = (
            {"world": "W3"},
            {"categories": ["丙", "丁"]},
            {"categories": ["甲", "甲"]},
            {"categories": ["乙", "甲"], "pool_count": 81},
            {"exact_text": "边界外文字\r\n"},
            {"exact_text": "## 三、边界划分\r\n"},
            {"exact_text": "甲与丙：按是否提供具体操作"},
            {"exact_text": "不存在"},
            {"pool_count": 81},
            {"pool_count": 80.0},
        )
        original = self.manifest[-1]
        for changed in invalid_rows:
            with self.subTest(changed=changed):
                self.manifest[-1] = original | changed
                self.write_manifest()

                with self.assertRaises(ValueError):
                    run_prepare_guides.prepare_worlds(self.guide, self.directory, self.counts)

                self.assertEqual(list(self.directory.glob("W*")), [])

    def test_aggregate_below_threshold_writes_no_worlds(self):
        self.manifest[-1]["pool_count"] = 79
        self.write_manifest()

        with self.assertRaises(ValueError):
            run_prepare_guides.prepare_worlds(
                self.guide, self.directory, self.counts | {"丙": 59}
            )

        self.assertEqual(list(self.directory.glob("W*")), [])

    def test_ambiguous_span_writes_no_worlds(self):
        self.write_manifest()
        guide = parse_guide(self.md + self.spans[1], "G")

        with self.assertRaises(ValueError):
            run_prepare_guides.prepare_worlds(guide, self.directory, self.counts)

        self.assertEqual(list(self.directory.glob("W*")), [])

    def test_d1_worlds_delete_only_the_approved_phrases(self):
        md = SOCIALTC.read_bytes().decode("utf-8")
        guide = parse_guide(md, "G")
        counts = {"时效资讯": 307, "观点洞察": 82, "点评评价": 86, "问答对话": 31}
        records = run_prepare_guides.d1_records(guide, counts)

        run_prepare_guides.prepare_worlds(guide, self.directory, counts, records=records)

        manifest = json.loads((self.directory / "deletions.json").read_bytes())
        expected = (
            ("深度分析（归入情景性经验知识-观点洞察）", 389),
            ("无服务依据的主观臆断", 168),
            ("单向信息发布", 338),
        )
        self.assertEqual(
            [(entry["exact_text"], entry["pool_count"]) for entry in manifest], list(expected)
        )
        self.assertEqual(manifest[2]["leakage_text"], "不包含：单向信息发布、无实质内容的客套话")
        for index, (text, _) in enumerate(expected, start=1):
            with self.subTest(world=index):
                self.assertEqual(md.count(text), 1)
                self.assertEqual(
                    (self.directory / f"W{index}/G-{index}.md").read_bytes(),
                    md.replace(text, "").encode("utf-8"),
                )

    def test_d1_rejects_a_partial_clause_or_incomplete_leakage_text(self):
        guide = parse_guide(SOCIALTC.read_bytes().decode("utf-8"), "G")
        counts = {"时效资讯": 307, "观点洞察": 82, "点评评价": 86, "问答对话": 31}
        for change in ({"exact_text": "单向信息"}, {"leakage_text": "单向信息发布"}):
            with self.subTest(change=change):
                records = run_prepare_guides.d1_records(guide, counts)
                records[2].update(change)

                with self.assertRaises(ValueError):
                    run_prepare_guides.prepare_worlds(guide, self.directory, counts, records=records)

                self.assertFalse((self.directory / "deletions.json").exists())
                self.assertEqual(list(self.directory.glob("W*")), [])
