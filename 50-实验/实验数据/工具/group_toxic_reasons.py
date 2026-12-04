"""Refine a frozen ToxiCN label-disagreement group by its archived rationales."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from discover_diagnostic_groups import discover
from replay_diagnostic_selection import digest, encode, read
from reproduce_haiscope import ARCHIVE


SIGNALS = {
    "reporting_label_rule": r"(?:reporting|转述|歧视经历).{0,48}(?:计为|视为|判定|判为|toxic[ =]+1|标记为)",
    "speaker_attribution": r"转述|引用|发布者立场|作者立场|反问|质疑|归咎|归责",
    "implicit_attack": r"隐式|隐含|隐性|刻板印象|嘲弄|讽刺|自嘲|反讽|偏见表达",
    "target_or_scope": r"攻击指向|攻击对象|作为整体|针对特定|具体行为|群体攻击|整体性贬损",
}


def reason_signals(reason):
    return [name for name, pattern in SIGNALS.items() if re.search(pattern, reason, re.I)]


def group(archive, frozen):
    if discover(archive, frozen["budget"]) != frozen:
        raise ValueError("Archived responses differ from the frozen discovery")
    groups = defaultdict(list)
    candidates = []
    sources = frozen["input_sha256"]
    for cluster in frozen["clusters"]:
        if cluster["task"] != "ToxiCN":
            continue
        for case in cluster["cases"]:
            i = case["id"]
            rows = {}
            for model in frozen["models"]:
                suffix = f"{i}--{model}--r1.json"
                matches = [name for name in sources if name.endswith("/" + suffix)]
                if len(matches) != 1:
                    raise ValueError(f"Missing or duplicate rationale source: {i}/{model}")
                raw = (archive / matches[0]).read_bytes()
                if digest(raw) != sources[matches[0]]:
                    raise ValueError(f"Rationale input differs: {i}/{model}")
                value = json.loads(raw)["value"]
                signals = reason_signals(value.get("reason") or "")
                rows[model] = {"label": value["label"], "signals": signals, "source": matches[0]}
            labels_by_signal = defaultdict(set)
            for row in rows.values():
                for signal in row["signals"]:
                    labels_by_signal[signal].add(row["label"])
            for signal, labels in labels_by_signal.items():
                # Shared vocabulary on opposing sides is a review lead, not a verified diagnosis.
                if len(labels) > 1:
                    groups[signal].append(i)
            candidates.append({"id": i, "rationales": rows})
    return {
        "scope": "retrospective_rationale_signal_grouping",
        "limitations": "Lexical signals may overlap and neither prove a rule conflict nor certify attribution. "
                       "The selected case was previously exposed. No reference answers are read here.",
        "source_freeze_sha256": digest(encode(frozen)),
        "shared_signals_on_opposing_labels": dict(sorted(groups.items())),
        "case_candidates": candidates,
        "policy_question_ready": False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "freeze", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = encode(group(args.workspace.resolve() / ARCHIVE, read(args.freeze)))
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("Saved grouping differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(data)


if __name__ == "__main__":
    main()
