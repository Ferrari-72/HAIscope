import csv
import json
import random
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .schemas import Item


def load_socialtc(path: str | Path) -> list[tuple[Item, str]]:
    with Path(path).open(encoding="utf-8-sig") as source:
        rows = json.load(source)

    pairs = []
    for index, row in enumerate(rows):
        votes = tuple(row[f"annotation_{number}"] for number in range(1, 6))
        label, count = Counter(votes).most_common(1)[0]
        if count >= 4:
            item = Item(f"socialtc-{index}", "socialtc", row["query"], "", votes)
            pairs.append((item, label))
    return pairs


def load_toxicn(path: str | Path) -> list[tuple[Item, str]]:
    labels = {"1": "有毒", "0": "无毒"}
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        return [
            (Item(f"toxicn-{index}", "toxicn", row["content"], "", ()), labels[row["toxic"]])
            for index, row in enumerate(csv.DictReader(source))
        ]


def _draw(
    pairs: list[tuple[Item, str]], size: int, rng: random.Random
) -> tuple[list[tuple[Item, str]], list[tuple[Item, str]]]:
    if not pairs:
        return [], []

    groups = defaultdict(list)
    for pair in pairs:
        groups[pair[1]].append(pair)

    # Assign proportional quotas, then distribute the remaining slots by largest remainder.
    quotas = {label: divmod(size * len(group), len(pairs)) for label, group in groups.items()}
    remaining_slots = size - sum(quota for quota, _ in quotas.values())
    ranked = sorted(groups, key=lambda label: (-quotas[label][1], label))
    extra_slot = set(ranked[:remaining_slots])

    selected = []
    remaining = []
    for label in sorted(groups):
        group = groups[label]
        rng.shuffle(group)
        count = quotas[label][0] + (label in extra_slot)
        selected.extend(group[:count])
        remaining.extend(group[count:])
    rng.shuffle(selected)
    rng.shuffle(remaining)
    return selected, remaining


def split(
    pairs: list[tuple[Item, str]], *, n_total: int, n_seed: int, seed: int = 20261202
) -> list[tuple[Item, str]]:
    if not 0 <= n_seed <= n_total <= len(pairs):
        raise ValueError("Expected 0 <= n_seed <= n_total <= number of items")
    if len({item.id for item, _ in pairs}) != len(pairs):
        raise ValueError("Item IDs must be unique")

    rng = random.Random(seed)
    sampled, _ = _draw(pairs, n_total, rng)
    seed_items, remaining = _draw(sampled, n_seed, rng)
    dev_items, test_items = _draw(remaining, len(remaining) // 2, rng)
    return [
        (replace(item, split=name), label)
        for name, group in (("seed", seed_items), ("dev", dev_items), ("test", test_items))
        for item, label in group
    ]
