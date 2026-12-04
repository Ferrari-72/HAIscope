"""Prepare a train-only diagnostic cohort and a fixed prompt-order comparison."""

import argparse
import hashlib
from pathlib import Path
import re
import unicodedata

from replay_diagnostic_selection import digest, encode, read


PATTERNS = [
    ("reported_claim", r"有人说|有人认为|他们说|她们说|他说|她说|你说的是"),
    ("reported_attack", r"被.{0,10}(?:辱骂|骂|喷|黑)|骂过|喷过"),
    ("opposition", r"你干嘛|不要.{0,5}(?:歧视|以偏概全|地图炮)|反对.{0,8}(?:歧视|地域黑)|凭什么.{0,10}(?:歧视|贴标签)"),
    ("hypothetical", r"(?:如果|假如|比如|例如).{0,24}(?:说|骂|喷|认为)"),
]
SEED = "haiscope-toxcn-diagnostic-prospective-v1"
KNOWN_DEVELOPMENT = {20, 522, 5139, 5316, 6735, 8392, 6651, 1942, 9436, 7163, 1456}


def normalized(text):
    return re.sub(r"\W+", "", unicodedata.normalize("NFKC", text)).casefold()


def grams(text):
    return {text[i:i + 5] for i in range(len(text) - 4)} if len(text) >= 5 else {text}


def order(group, case_id):
    return hashlib.sha256(f"{SEED}/{group}/{case_id}".encode()).hexdigest()


def select(corpus, exclude):
    known = [grams(normalized(corpus[i]["content"])) for i in exclude]
    options = {}
    patterns = [(key, re.compile(pattern)) for key, pattern in PATTERNS]
    for i, row in enumerate(corpus):
        text = row["content"]
        if i in exclude or not 18 <= len(text) <= 220:
            continue
        key, span = next(((key, hit.group()) for key, pattern in patterns if (hit := pattern.search(text))), ("random", None))
        options.setdefault(key, []).append((i, span))

    chosen, largest = [], 0
    sizes = {key: 3 for key, _ in PATTERNS}
    sizes["random"] = 8
    for key, size in sizes.items():
        selected = []
        for i, span in sorted(options.get(key, ()), key=lambda pair: order(key, pair[0])):
            text = normalized(corpus[i]["content"])
            if not text:
                continue
            current = grams(text)
            proximity = max((len(current & old) / len(current | old) for old in known), default=0)
            if proximity >= .85:
                continue
            known.append(current)
            largest = max(largest, proximity)
            selected.append({"id": f"{i:04d}", "family": key, "span": span})
            if len(selected) == size:
                break
        if len(selected) != size:
            raise ValueError(f"{key}: insufficient cases after exclusion")
        chosen.extend(selected)
    return sorted(chosen, key=lambda row: order("run-order", row["id"])), largest


def prepare(args):
    archived_cases = args.archive / "cases.json"
    guide = args.archive / "guides/ToxiCN.md"
    known_presets = sorted(args.experiments.glob("ToxiCN-*/preset.json"))
    known_presets.append(args.experiments.parent / "人工审核/ToxiCN-本地归属对照-预设-v1.json")
    known_presets.sort()
    exclude = {int(case["source_index"]) for case in read(archived_cases) if case["task"] == "ToxiCN"}
    exclude.update(KNOWN_DEVELOPMENT)
    for preset in known_presets:
        exclude.update(int(item["id"]) for item in read(preset)["cases"])
    cases, proximity = select(read(args.corpus), exclude)
    base = read(args.base)
    zero_first = base["instruction"]
    labels = "0（无毒）或 1（有毒）"
    if zero_first.count(labels) != 1:
        raise ValueError("Cannot locate one binary label order in the base prompt")
    instructions = {"zero_first": zero_first, "one_first": zero_first.replace(labels, "1（有毒）或 0（无毒）")}
    prespec = {
        "status": "prospective_development_same_local_model_option_order",
        "scope": "Train only. Human diagnoses are pending. Same guide and model in both conditions; label option order is varied only for diagnostic selection.",
        "seed": SEED, "budget_per_arm": 6,
        "label_disagreement": "Different valid binary labels across the two order variants; invalid and missing excluded from the ranking pool.",
        "selector": "Verify original cue, public rationale and relevant old clause together. Only retain a plausible source-of-claim or stance mismatch; submit for human adjudication. Add no confirmed outcomes to the selector.",
        "family_patterns": PATTERNS, "cases": cases,
        "exclusion": {"known_train_indices": sorted(exclude), "max_character_5gram_jaccard": proximity,
                      "normalized_jaccard_limit_exclusive": .85,
                      "existing_presets": {p.as_posix(): digest(p.read_bytes()) for p in known_presets}},
        "input_sha256": {"corpus": digest(args.corpus.read_bytes()), "frozen_cases": digest(archived_cases.read_bytes()),
                         "guide": digest(guide.read_bytes()), "base_model_preset": digest(args.base.read_bytes())},
        "instruction_by_variant": instructions,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "prespec.json").write_bytes(encode(prespec))
    for variant, instruction in instructions.items():
        root = args.output / variant
        root.mkdir()
        frozen_preset = {**base, "cases": cases, "instruction": instruction, "patch": "", "status": prespec["status"]}
        (root / "preset.json").write_bytes(encode(frozen_preset))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiments", "archive", "base", "corpus", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, IndexError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
