"""Freeze recurring model-label disagreements before reading archived references."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from reproduce_haiscope import ARCHIVE


def discover(archive, budget):
    if budget < 1:
        raise ValueError("Question budget must be positive")
    cases = {row["id"]: row for row in read(archive / "cases.json")}
    models = ("qwen", "deepseek", "kimi")
    directories = {
        "qwen": ("parsed",), "deepseek": ("parsed",),
        "kimi": ("kimi-model-screen-v1/parsed", "kimi-screen-continuation-v1/parsed"),
    }
    groups = defaultdict(list)
    inputs = {"cases.json": digest((archive / "cases.json").read_bytes())}
    incomplete = []
    eligible = 0
    for i, case in sorted(cases.items()):
        values = {}
        for model in models:
            candidates = [archive / directory / f"{i}--{model}--r1.json" for directory in directories[model]]
            matches = [path for path in candidates if path.is_file()]
            if not matches:
                continue
            if len(matches) != 1:
                raise ValueError(f"{i}: more than one saved r1 response for {model}")
            path = matches[0]
            raw = path.read_bytes()
            inputs[path.relative_to(archive).as_posix()] = digest(raw)
            record = json.loads(raw)
            value = record.get("value")
            if isinstance(value, dict) and isinstance(value.get("label"), str) and value["label"].strip():
                values[model] = value
        if set(values) != set(models):
            incomplete.append(i)
            continue
        eligible += 1
        signature = tuple(sorted({v["label"] for v in values.values()}))
        if len(signature) > 1:
            groups[case["task"], signature].append({
                "id": i, "model_labels": {m: v["label"] for m, v in values.items()},
                "exact_evidence_models": [
                    m for m, v in values.items() if isinstance(v.get("evidence"), list)
                    and any(isinstance(span, str) and span.strip() and span in case["text"]
                            for span in v["evidence"])
                ],
            })
    clusters = [{"task": task, "labels_in_conflict": list(labels), "cases": rows}
                for (task, labels), rows in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0]))]
    representatives = [min(g["cases"], key=lambda r: (-len(r["exact_evidence_models"]), r["id"]))["id"]
                       for g in clusters if len(g["cases"]) > 1]
    return {"scope": "archived_diagnostic_candidate_discovery", "model_slot": "r1", "models": list(models),
            "eligible_count": eligible, "incomplete_case_ids": incomplete, "clusters": clusters,
            "selected_ids": representatives[:budget], "budget": budget, "input_sha256": inputs}


def reveal(archive, frozen):
    if discover(archive, frozen["budget"]) != frozen:
        raise ValueError("Saved discovery differs from the archived Agent outputs")
    selected = frozen["selected_ids"]
    refs = read(archive / "references-local-only.json")
    chosen = {row["id"]: row for row in refs if row["id"] in selected}
    labels = {row["id"]: row["model_labels"] for group in frozen["clusters"] for row in group["cases"]}
    rows = []
    for i in selected:
        ref = chosen[i]
        votes = ref.get("human_annotations")
        if votes is not None:
            value, count = Counter(votes).most_common(1)[0]
            label = value if 2 * count > len(votes) else None
        else:
            label = {0: "无毒", 1: "有毒"}.get(ref["toxic"])
        rows.append({"id": i, "reference_label": label, "reference_kind": ref["reference_status"],
                     "agreeing_models": [m for m, value in labels[i].items() if value == label],
                     "diagnosis": "reference_needs_review" if label is None else "rule_premises_need_review"})
    return {"scope": "archive_reveal_on_development_cases", "rows": rows,
            "freeze_sha256": digest(encode(frozen))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--reveal", type=Path)
    args = parser.parse_args()
    archive = args.workspace.resolve() / ARCHIVE
    result = discover(archive, args.budget) if args.reveal is None else reveal(archive, read(args.reveal))
    payload = encode(result)
    if args.output.exists():
        if args.output.read_bytes() != payload:
            raise ValueError("Saved replay differs from current inputs")
    else:
        with args.output.open("xb") as handle:
            handle.write(payload)


if __name__ == "__main__":
    main()
