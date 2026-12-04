"""Rank local regression cases before scoring them against paired outputs."""

import argparse
from collections import defaultdict, deque
import hashlib
import json
from math import comb
from pathlib import Path
import unicodedata

from score_attribution_pairs import score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def ngrams(text):
    normalized = "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())
    return {normalized[i:i + 2] for i in range(len(normalized) - 1)}


def similarity(first, second):
    return len(first & second) / max(1, len(first | second))


def order_cases(cases, description, seed):
    ids = sorted(cases)

    def shuffled_key(case_id):
        return hashlib.sha256(f"{seed}\n{case_id}".encode()).hexdigest(), case_id

    random_order = sorted(ids, key=shuffled_key)
    patch_terms = ngrams(description["patch"])
    lexical_scores = {i: similarity(ngrams(cases[i]["text"]), patch_terms) for i in ids}
    lexical = sorted(ids, key=lambda i: (-lexical_scores[i], shuffled_key(i)))
    priority = description["priority"]
    if len(set(priority)) != len(priority) or any(not family for family in priority):
        raise ValueError("Priority families must be unique and nonempty")
    by_family = defaultdict(deque)
    for case_id in random_order:
        by_family[cases[case_id]["family"]].append(case_id)
    relevant = [by_family[family] for family in priority]
    guided = []
    while any(relevant):
        guided.extend(queue.popleft() for queue in relevant if queue)
    guided.extend(i for i in random_order if cases[i]["family"] not in priority)
    return {"impact": guided, "patch_similarity": lexical, "random_seeded": random_order}, lexical_scores


def freeze(args):
    original, description, preset, trial = map(read, (args.corpus, args.description, args.preset, args.trial_freeze))
    definitions = {case["id"]: case for case in description["cases"]}
    ids = trial["run_new"]
    if len(set(ids)) != len(ids) or len(definitions) != len(description["cases"]) or set(ids) != definitions.keys():
        raise ValueError("Family annotations must cover exactly the trial pool")
    if not 1 <= args.budget <= len(ids):
        raise ValueError("Budget must be between one and the pool size")
    if digest(args.preset) != trial["manifest"]["preset_sha256"]:
        raise ValueError("Preset differs from the trial freeze")
    if digest(args.corpus) != trial["manifest"]["corpus_sha256"]:
        raise ValueError("Corpus differs from the trial freeze")
    cases = {}
    for case_id in ids:
        entry = definitions[case_id]
        text = original[int(case_id)]["content"]
        if not entry["span"].strip() or entry["span"] not in text:
            raise ValueError(f"{case_id}: clause evidence span differs from corpus")
        cases[case_id] = {"family": entry["family"], "text": text}
    orders, lexical_scores = order_cases(cases, {**description, "patch": preset["patch"]}, args.seed)
    write(args.output, {
        "status": description["status"], "seed": args.seed, "budget": args.budget,
        "orders": orders, "lexical_scores": lexical_scores,
        "priority_families": description["priority"],
        "strategy": "Round robin across prioritized clause-linked families, ordered within family by fixed seeded rank.",
        "input_sha256": {
            "tool": digest(Path(__file__)), "description": digest(args.description),
            "trial_freeze": digest(args.trial_freeze), "preset": digest(args.preset),
            "corpus": digest(args.corpus),
        },
    })


def valid_labels(records, ids):
    if records.keys() != set(ids):
        raise ValueError("Saved responses do not match the frozen trial pool")
    labels = {}
    for case_id, record in records.items():
        label = record.get("label")
        if record["status"] == "valid":
            if type(label) is not int or label not in (0, 1):
                raise ValueError(f"{case_id}: valid output has an illegal label")
            labels[case_id] = label
        elif record["status"] in ("invalid", "missing") and label is None:
            labels[case_id] = None
        else:
            raise ValueError(f"{case_id}: invalid status or label")
    return labels


def curve(order, cases, a, b, budget):
    points = []
    expected_ids = set(cases)
    for k in range(1, budget + 1):
        prefix = order[:k]
        comparable = [i for i in prefix if i in expected_ids and a[i] is not None and b[i] is not None]
        regressions = [i for i in comparable if a[i] == cases[i] and b[i] != cases[i]]
        fixes = [i for i in comparable if a[i] != cases[i] and b[i] == cases[i]]
        points.append({"budget": k, "regressed": regressions, "fixed": fixes,
                       "unresolved_expectation": [i for i in prefix if i not in expected_ids],
                       "missing_pair": [i for i in prefix if a[i] is None or b[i] is None]})
    return points


def evaluate(args):
    frozen, trial, old, new = map(read, (args.ranking, args.trial_freeze, args.old, args.new))
    if (frozen["input_sha256"]["trial_freeze"] != digest(args.trial_freeze)
            or trial["old_sha256"] != digest(args.old)
            or not (old["stage"] == "old" and new["stage"] == "new")
            or not (old["manifest"] == new["manifest"] == trial["manifest"])):
        raise ValueError("The ranking and outputs must refer to the same paired trial")
    ids = trial["run_new"]
    expected = {r["id"]: r["expected"] for r in trial["score_cases"]}
    all_ids = set(ids)
    if (len(expected) != len(trial["score_cases"]) or not expected.keys() <= all_ids
            or expected.keys() & set(trial["uncertain"]) or expected.keys() | set(trial["uncertain"]) != all_ids):
        raise ValueError("Expected labels and unresolved cases must partition the pool")
    a, b = [valid_labels(stage["records"], ids) for stage in (old, new)]
    score_summary = score(trial["score_cases"], {i: a[i] for i in expected}, {i: b[i] for i in expected})
    maximum = frozen["budget"]
    if not 1 <= maximum <= len(ids):
        raise ValueError("Budget is outside the selection pool")
    if any(len(order) != len(ids) or set(order) != all_ids for order in frozen["orders"].values()):
        raise ValueError("Each method must provide a full permutation of the pool")
    results = {name: curve(order, expected, a, b, maximum) for name, order in frozen["orders"].items()}
    total = sum(row["regressed"] for row in score_summary.values())
    n = len(ids)
    uniform = [{"budget": k, "mean_regressions": k * total / n,
                "probability_at_least_one": 1 - comb(n - total, k) / comb(n, k)}
               for k in range(1, maximum + 1)]
    write(args.output, {
        "status": frozen["status"],
        "expected_author": trial["expected_author"],
        "total_pool": n, "known_pool_regressions": total,
        "pool_score": score_summary,
        "curves": results, "uniform_random_exact": uniform,
        "sha256": {"ranking": digest(args.ranking), "new": digest(args.new)},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    make = sub.add_parser("freeze")
    for name in ("corpus", "description", "preset", "trial_freeze", "output"):
        make.add_argument(name, type=Path)
    make.add_argument("--seed", required=True)
    make.add_argument("--budget", type=int, required=True)
    make.set_defaults(action=freeze)
    report = sub.add_parser("score")
    for name in ("ranking", "trial_freeze", "old", "new", "output"):
        report.add_argument(name, type=Path)
    report.set_defaults(action=evaluate)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
