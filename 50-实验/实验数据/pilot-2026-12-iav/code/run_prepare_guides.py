"""Prepare the source guides and generate worlds from reviewed SocialTC deletions."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys

from hai.guide import delete_span, parse_guide, render
from hai.schemas import Guide


_PILOT = Path(__file__).resolve().parents[1]
_ROOT = _PILOT.parents[2]
_SOCIALTC = Path(
    "30-数据/ANT-A/upstream/benchmark/social_text_classification/"
    "social_text_classification_rules_zh.md"
)
_TOXICN = Path(
    "50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断/guides/ToxiCN.md"
)
_AGGREGATE_PREFIX = "socialtc dev+test labels: "
_MIN_POOL_COUNT = 80
_WORLDS = {"W1": "G-1", "W2": "G-2", "W3": "G-3"}
_D1_SELECTIONS = (
    ("W1", "深度分析（归入情景性经验知识-观点洞察）", ("时效资讯", "观点洞察")),
    ("W2", "无服务依据的主观臆断", ("点评评价", "观点洞察")),
    ("W3", "单向信息发布", ("问答对话", "时效资讯")),
)
# The original boundary examples map to these three category definitions.
_ORIGINAL_BOUNDARY_LABELS = ("标准流程", "操作教程", "攻略教程")


def write_guide(dataset: str, guide: Guide, source: Path, destination: Path) -> None:
    raw = render(guide).encode("utf-8")
    metadata = {
        "dataset": dataset,
        "version_id": guide.version_id,
        "parent": guide.parent,
        "source": source.as_posix(),
        "sha256": sha256(raw).hexdigest(),
        "labels": guide.labels,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(raw)
    destination.with_name("meta.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        newline="\n",
    )


def read_baseline(source: Path, destination: Path) -> Guide:
    raw = (_ROOT / source).read_bytes()
    guide = parse_guide(raw.decode("utf-8"), "G")
    if render(guide).encode("utf-8") != raw or destination.read_bytes() != raw:
        raise ValueError(f"{destination} differs from its authoritative source")
    print(f"{destination.relative_to(_PILOT).as_posix()}: {len(raw.splitlines())} lines")
    return guide


def read_aggregate(lines: list[str], labels: tuple[str, ...]) -> dict[str, int]:
    entries = [line[len(_AGGREGATE_PREFIX):] for line in lines if line.startswith(_AGGREGATE_PREFIX)]
    if len(entries) != 1:
        raise ValueError("Expected one SocialTC dev+test aggregate line from run_prepare_data.py")
    counts = json.loads(entries[0])
    if (
        not isinstance(counts, dict)
        or not counts
        or any(label not in labels or type(count) is not int or count < 0
               for label, count in counts.items())
    ):
        raise ValueError("Invalid SocialTC aggregate labels or counts")
    return counts


def boundary_body(guide: Guide) -> str:
    headings = [
        index for index, section in enumerate(guide.sections)
        if section.level == 2 and section.title == "三、边界划分"
    ]
    if len(headings) != 1:
        raise ValueError("指南需要一个「三、边界划分」章节。")
    index = headings[0]
    heading = guide.sections[index]
    _, _, text = heading.text.partition("\n")
    descendants = [text]
    for section in guide.sections[index + 1:]:
        if section.level <= heading.level:
            break
        descendants.append(section.text)
    return "".join(descendants)


def exclusion_line(guide: Guide, labels: list[str], exact_text: str) -> str | None:
    for section in guide.sections:
        if section.level != 4 or section.title not in labels:
            continue
        in_boundary = False
        for line in section.text.splitlines()[1:]:
            if line.strip() == "边界说明":
                in_boundary = True
            elif line.strip() == "语料示例":
                break
            elif in_boundary and line.lstrip().startswith("不包含："):
                clauses = line.lstrip().removeprefix("不包含：").split("、")
                if exact_text in clauses or exact_text == line:
                    return line
    return None


def d1_records(guide: Guide, counts: dict[str, int]) -> list[dict]:
    records = []
    for world, exact_text, pair in _D1_SELECTIONS:
        categories = list(pair)
        line = exclusion_line(guide, categories, exact_text)
        if line is None:
            raise ValueError(f"{world} 的 D1 短语未匹配到原文的「不包含」条款。")
        records.append({
            "world": world,
            "exact_text": exact_text,
            "categories": categories,
            "pool_count": sum(counts.get(label, 0) for label in categories),
            "leakage_text": line if len(exact_text) < 8 else exact_text,
        })
    return records


def prepare_worlds(
    guide: Guide, directory: Path, counts: dict[str, int] | None,
    *, records: list[dict] | None = None,
) -> None:
    """Validate all three human-reviewed selections before writing any world files."""
    if counts is None:
        raise ValueError("请通过 --data-prep-stdout 提供 Task 2 的独立 dev+test 聚合。")
    manifest = directory / "deletions.json"
    write_manifest = records is not None
    if records is None:
        records = json.loads(manifest.read_bytes())
    if not isinstance(records, list) or len(records) != len(_WORLDS):
        raise ValueError("deletions.json 需要包含 W1、W2、W3 三项。")

    body = boundary_body(guide)
    line_starts = set()
    line_ends = set()
    offset = 0
    for line in body.splitlines(keepends=True):
        line_starts.add(offset)
        line_ends.add(offset + len(line.rstrip("\r\n")))
        offset += len(line)
        line_ends.add(offset)

    pairs = set()
    spans = set()
    revisions = {}
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("每个删除项必须是 JSON 对象。")
        world = record.get("world")
        if not isinstance(world, str) or world not in _WORLDS or world in revisions:
            raise ValueError("删除项的 world 必须是不同的 W1、W2、W3。")
        labels = record.get("categories")
        if (
            not isinstance(labels, list)
            or len(labels) != 2
            or labels[0] == labels[1]
            or any(label not in guide.labels for label in labels)
        ):
            raise ValueError(f"{world} 需要指南中的两个不同类别。")
        pair = frozenset(labels)
        if pair in pairs:
            raise ValueError(f"{world} 的类别对重复。")

        count = sum(counts.get(label, 0) for label in labels)
        reported_count = record.get("pool_count")
        if type(reported_count) is not int or reported_count != count or count < _MIN_POOL_COUNT:
            raise ValueError(f"{world} 独立汇总为 {count}，清单值须一致且至少为 {_MIN_POOL_COUNT}。")

        exact_text = record.get("exact_text")
        if not isinstance(exact_text, str) or not exact_text.strip() or exact_text in spans:
            raise ValueError(f"{world} 的 exact_text 必须是非空且不同的删除单元。")
        start = body.find(exact_text)
        source_line = exclusion_line(guide, labels, exact_text)
        if source_line is None and (start not in line_starts or start + len(exact_text) not in line_ends):
            raise ValueError(f"{world} 的 exact_text 须匹配类别排除条款或边界章节内的完整行。")
        if source_line is not None and len(exact_text) < 8:
            if record.get("leakage_text") != source_line:
                raise ValueError(f"{world} 的短语需要以完整来源句填写 leakage_text。")
        revisions[world] = delete_span(guide, exact_text, _WORLDS[world])
        pairs.add(pair)
        spans.add(exact_text)

    if write_manifest:
        manifest.write_text(
            json.dumps(records, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )
    for world, version in _WORLDS.items():
        write_guide("SocialTC", revisions[world], _SOCIALTC, directory / world / f"{version}.md")


def audit_original_boundary(guide: Guide, counts: dict[str, int] | None) -> None:
    body = boundary_body(guide)
    heading = "1. 标准化步骤、操作流程和攻略经验的区别"
    if heading not in body.splitlines():
        return
    print("SocialTC 原版边界划分有 1 个三类比较条目、3 个单类说明、0 个独立两类条目。")
    if counts is not None:
        for first, second in combinations(_ORIGINAL_BOUNDARY_LABELS, 2):
            pool_count = counts.get(first, 0) + counts.get(second, 0)
            condition = "达到阈值" if pool_count >= _MIN_POOL_COUNT else "低于阈值"
            print(f"{first} + {second}: {pool_count}，{condition} {_MIN_POOL_COUNT}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-prep-stdout", action="store_true",
        help="read the aggregate SocialTC dev+test counts from Task 2 stdout on stdin",
    )
    parser.add_argument("--select-d1", action="store_true", help="record the three approved D1 selections")
    args = parser.parse_args()

    directory = _PILOT / "guides"
    socialtc = read_baseline(_SOCIALTC, directory / "G.md")
    read_baseline(_TOXICN, directory / "T/G.md")
    try:
        counts = None
        if args.data_prep_stdout:
            counts = read_aggregate(sys.stdin.read().splitlines(), socialtc.labels)
        if args.select_d1:
            if counts is None:
                raise ValueError("--select-d1 需要 Task 2 的 dev+test 聚合。")
            prepare_worlds(socialtc, directory, counts, records=d1_records(socialtc, counts))
        elif not (directory / "deletions.json").exists():
            audit_original_boundary(socialtc, counts)
            print("Task 3 合格删除单元：0/3。缺少人工复核的 guides/deletions.json。", file=sys.stderr)
            return 1
        else:
            prepare_worlds(socialtc, directory, counts)
    except (ValueError, OSError) as error:
        print(f"Task 3 删除清单验证失败。{error}", file=sys.stderr)
        return 1

    print("Task 3 已生成 W1/G-1.md、W2/G-2.md、W3/G-3.md 及元数据。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
