"""Probe named category output with the old SocialTC guide and the same local runtime."""

import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

import run_local_socialtc_check as baseline


INSTRUCTION = baseline.INSTRUCTION.replace(
    "1 至 15 的整数类别编号", "冻结指南中的类别全名字符串，不要输出编号或缩写",
)


def category_ids(guide):
    listing = guide.split("### 数据类型：", 1)[1].split("## 二、类别定义", 1)[0]
    ordered = re.findall(r"^(\d+)-([^\n]+)$", listing, re.MULTILINE)
    if [int(i) for i, _ in ordered] != list(range(1, 16)) or len({name for _, name in ordered}) != 15:
        raise ValueError("Expected exactly the 15 named SocialTC categories")
    return {name: int(i) for i, name in ordered}


def assess_named(text, article, categories):
    output = text.strip()
    if not output:
        return {"status": "missing", "label": None}
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", output, re.DOTALL)
    try:
        response = json.loads(fence[1] if fence else output)
    except ValueError:
        return {"status": "invalid", "label": None}
    name = response.get("label") if isinstance(response, dict) else None
    if not isinstance(name, str) or name not in categories:
        return {"status": "invalid", "label": None}
    evidence = response.get("evidence")
    return {
        "status": "valid", "label": categories[name], "emitted_category": name, "reason": response.get("reason"),
        "evidence": evidence, "verbatim_evidence": isinstance(evidence, str) and bool(evidence.strip()) and evidence in article,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "weights", "server"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    preset = json.loads((args.trial / "preset.json").read_bytes())
    if preset["instruction"] != INSTRUCTION:
        parser.error("Named output instruction differs from the saved preset")
    names = category_ids(baseline.GUIDE.read_text(encoding="utf-8-sig"))
    baseline.INSTRUCTION = INSTRUCTION
    baseline.assessment = lambda text, article: assess_named(text, article, names)
    baseline.run(SimpleNamespace(trial=args.trial, weights=args.weights, server=args.server, stage="old"))


if __name__ == "__main__":
    main()
