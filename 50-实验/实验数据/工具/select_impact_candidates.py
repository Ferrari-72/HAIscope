"""Rank unlabelled text for revision verification using its structured scope."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from math import log1p, sqrt
from pathlib import Path

from replay_diagnostic_selection import digest, encode
from replay_regression_selection import ngrams, similarity


SCOPE_FIELDS = ("behavior", "trigger", "exceptions", "preserve", "patch", "clauses")
LANES = ("trigger", "boundary", "preserve")


def project_revision(spec):
    if "impact_scope" in spec:
        spec = spec["impact_scope"]
    scope = {field: spec[field] for field in SCOPE_FIELDS}
    clauses = scope["clauses"]
    if not isinstance(clauses, list) or not clauses:
        raise ValueError("Supply the old clauses affected by the revision")
    if any(not isinstance(value, str) or not ngrams(value) for value in (
            *(scope[field] for field in SCOPE_FIELDS[:-1]), *clauses)):
        raise ValueError("Scope and clause entries must contain text suitable for retrieval")
    return scope


def pool_texts(rows):
    if not isinstance(rows, list):
        raise ValueError("The unlabelled pool must be a list of cases")
    texts = {}
    for row in rows:
        if set(row) != {"id", "text"}:
            raise ValueError("Ranking accepts only IDs and raw text, with one row per case")
        case_id, body = row["id"], row["text"]
        if (not isinstance(case_id, str) or not case_id.strip() or case_id in texts
                or not isinstance(body, str) or not body.strip()):
            raise ValueError(f"Invalid or duplicate case: {case_id!r}")
        texts[case_id] = body
    return texts


def rank(rows, spec, seed, budget):
    scope = project_revision(spec)
    texts = {case_id: ngrams(body) for case_id, body in pool_texts(rows).items()}
    if not 1 <= budget <= len(texts):
        raise ValueError("Budget must be within the pool size")

    patch_terms = ngrams(scope["patch"])
    trigger_terms = ngrams(scope["trigger"]) | ngrams(scope["behavior"])
    exception_terms = ngrams(scope["exceptions"])
    protection_terms = ngrams(scope["preserve"]) | set().union(*(ngrams(clause) for clause in scope["clauses"]))
    queries = {"trigger": trigger_terms, "exceptions": exception_terms, "preserve": protection_terms,
               "patch": patch_terms}
    frequency = Counter(term for terms in texts.values() for term in terms)
    weights = {term: log1p((len(texts) - n + 0.5) / (n + 0.5)) for term, n in frequency.items()}
    query_weights = {name: sum(weights[term] for term in sorted(terms & weights.keys()))
                     for name, terms in queries.items()}

    def coverage(name, terms):
        hit = sorted(terms & queries[name])
        return sum(weights[term] for term in hit) / query_weights[name] if hit else 0.0

    signals = {case_id: {name: coverage(name, terms) for name in queries} for case_id, terms in texts.items()}
    scores = {}
    for case_id, values in signals.items():
        relevance = max(values["trigger"], values["patch"])
        scores[case_id] = {
            "trigger": values["trigger"],
            "boundary": sqrt(relevance * values["exceptions"]),
            "preserve": values["preserve"],
        }

    def seeded(case_id):
        return sha256(f"{seed}\n{case_id}".encode("utf-8")).hexdigest(), case_id

    random_order = sorted(texts, key=seeded)
    lexical = sorted(texts, key=lambda i: (-similarity(texts[i], patch_terms), seeded(i)))
    queues = {lane: iter(sorted((i for i in texts if scores[i][lane] > 0),
                                key=lambda i: (-scores[i][lane], seeded(i)))) for lane in LANES}
    selected = {}
    while len(selected) < budget:
        before = len(selected)
        for lane, queue in queues.items():
            case_id = next((i for i in queue if i not in selected), None)
            if case_id is not None:
                selected[case_id] = lane
            if len(selected) == budget:
                break
        if len(selected) == before:
            break
    for case_id in random_order:
        if len(selected) == budget:
            break
        selected.setdefault(case_id, "fallback")

    traces = []
    for case_id, lane in selected.items():
        traces.append({"id": case_id, "retrieval_lane": lane,
                       "scope_scores": {name: round(value, 8) for name, value in scores[case_id].items()},
                       "matching_terms": {name: sorted(texts[case_id] & terms) for name, terms in queries.items()}})
    return {"budget": budget, "seed": seed, "pool_size": len(texts),
            "orders": {"automatic_impact": list(selected), "patch_similarity": lexical[:budget],
                       "random_seeded": random_order[:budget]}, "impact_trace": traces}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("pool", "revision", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--budget", type=int, required=True)
    parser.add_argument("--seed", required=True)
    args = parser.parse_args()
    try:
        pool, revision = (path.read_bytes() for path in (args.pool, args.revision))
        # The canonical content hashes also bind the explicit field projection used by the selector.
        rows, spec = json.loads(pool), json.loads(revision)
        result = rank(rows, spec, args.seed, args.budget)
        result["input_sha256"] = {"pool": digest(pool), "revision_file": digest(revision),
                                 "scope": digest(encode(project_revision(spec))),
                                 "selector": digest(Path(__file__).read_bytes())}
        with args.output.open("xb") as output:
            output.write(encode(result))
    except (TypeError, KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
