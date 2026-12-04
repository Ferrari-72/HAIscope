"""Prioritize a human diagnostic audit from observable annotation cues."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

from prepare_diagnostic_observations import has_text, read_rows
from replay_diagnostic_selection import digest, encode


IDENTITY = ("request_id", "case_id", "agent")
LABEL_ISSUES = {"missing_label", "invalid_label"}
QUOTE_ISSUES = {"missing_quote", "invalid_quote", "non_verbatim_quote"}
DISAGREEMENT = "cross_agent_label_disagreement"


def indexed(rows, field, name):
    result = {}
    for row in rows:
        key = row[field]
        if not has_text(key) or key in result:
            raise ValueError(f"{name}: blank or duplicate {field}")
        result[key] = row
    return result


def conflicting_request_ids(labels):
    by_label = defaultdict(set)
    agents = set()
    for row in labels:
        agents.add(row["agent"])
        by_label[row["label"]].add(row["agent"])
    if len(agents) < 2 or len(by_label) < 2:
        return set()
    return {row["request_id"] for row in labels if any(
        label != row["label"] and differing_agents - {row["agent"]}
        for label, differing_agents in by_label.items()
    )}


def usable_label(row, status):
    label = row["label"]
    return (status["status"] != "missing" and not LABEL_ISSUES.intersection(status["issues"])
            and (type(label) is int or has_text(label)))


def category_pairs(cases, by_case):
    groups = defaultdict(list)
    for case_id, case in sorted(cases.items()):
        seen, by_label = set(), defaultdict(list)
        for row, status, clauses in by_case[case_id]:
            if not usable_label(row, status):
                continue
            label = row["label"]
            seen.add(label)
            if not clauses or not has_text(label):
                continue
            quote = row.get("quote")
            by_label[label].append({"request_id": row["request_id"], "agent": row["agent"],
                                    "guide_clauses": sorted(clauses),
                                    "quote": quote if has_text(quote) and quote in case["text"] else None})
        for left, right in combinations(sorted(by_label), 2):
            left_agents = {row["agent"] for row in by_label[left]}
            right_agents = {row["agent"] for row in by_label[right]}
            if len(left_agents | right_agents) < 2:
                continue
            others = sorted(seen - {left, right}, key=lambda label: (isinstance(label, str), label))
            evidence = {label: sorted(by_label[label], key=lambda row: row["request_id"]) for label in (left, right)}
            groups[(case["task"], left, right)].append({"id": case_id, "evidence_by_category": evidence,
                                                       "other_observed_labels": others})
    candidates = [{"task": task, "categories": [left, right], "distinct_case_count": len(rows),
                   "cases_with_two_observed_labels": sum(not row["other_observed_labels"] for row in rows),
                   "cases": rows} for (task, left, right), rows in groups.items()]
    return sorted(candidates, key=lambda row: (-row["cases_with_two_observed_labels"], -row["distinct_case_count"],
                                               row["task"], row["categories"]))


def assess_case(case_id, case, rows, patterns):
    labels, clause_labels = [], defaultdict(list)
    pattern_keys, unbound = set(), defaultdict(set)
    unusable, unavailable = [], []

    def record(cue, clause, requests):
        key = (case["task"], cue, clause)
        patterns[key][case_id].update(requests)
        pattern_keys.add(key)

    for row, status, clues in rows:
        request_id = row["request_id"]
        issues = set(status["issues"])
        if status["status"] == "missing":
            unavailable.append(request_id)
        if not usable_label(row, status):
            unusable.append(request_id)
        else:
            labels.append(row)
            for clause in clues:
                clause_labels[clause].append(row)
        for cue in issues & QUOTE_ISSUES:
            if clues:
                for clause in clues:
                    record(cue, clause, (request_id,))
            else:
                unbound[cue].add(request_id)

    conflicts = conflicting_request_ids(labels)
    attributed = set()
    for clause, comparable in clause_labels.items():
        shared = conflicting_request_ids(comparable)
        if shared:
            record(DISAGREEMENT, clause, shared)
            attributed.update(shared)
    if conflicts - attributed:
        unbound[DISAGREEMENT].update(conflicts - attributed)

    return {"id": case_id, "task": case["task"], "annotation_count": len(rows),
            "cross_agent_label_disagreement": bool(conflicts) if len({r["agent"] for r in labels}) >= 2 else None,
            "unbound_signals": [{"cue": cue, "request_ids": sorted(requests)}
                                for cue, requests in sorted(unbound.items())],
            "unusable_label_request_ids": sorted(unusable), "unavailable_request_ids": sorted(unavailable)}, pattern_keys


def build_triage(guide_path, cases_path, bundle_path):
    paths = {"guide": guide_path, "cases": cases_path}
    paths.update({name: bundle_path / f"{name}.json" for name in ("manifest", "annotations", "requests", "evidence_audit")})
    raw = {name: path.read_bytes() for name, path in paths.items()}
    hashes = {name: digest(data) for name, data in raw.items()}
    manifest = json.loads(raw["manifest"])
    for name in ("guide", "cases"):
        if hashes[name] != manifest["input_sha256"][name]:
            raise ValueError(f"{name} hash differs from the annotation run")
    guide = raw["guide"].decode("utf-8-sig")
    cases = indexed(read_rows(raw["cases"], "Cases"), "id", "Cases")
    for row in cases.values():
        if not has_text(row["task"]) or not has_text(row["text"]):
            raise ValueError(f"{row['id']}: case needs task and source text")
    annotations, statuses, evidence = (indexed(read_rows(raw[name], name), "request_id", name)
                                       for name in ("annotations", "requests", "evidence_audit"))
    count = manifest["expected_requests"]
    if type(count) is not int or count < 0 or not (annotations.keys() == statuses.keys() == evidence.keys()) or len(annotations) != count:
        raise ValueError("Annotation, status and evidence request rosters differ from the manifest")
    by_case = defaultdict(list)
    for request_id, row in annotations.items():
        status, clues = statuses[request_id], evidence[request_id]
        identity = tuple(row[key] for key in IDENTITY)
        if (not all(has_text(value) for value in identity) or identity[1] not in cases or
                any(tuple(other[key] for key in IDENTITY) != identity for other in (status, clues))):
            raise ValueError(f"{request_id}: request identity does not match across run artifacts")
        if (status["status"] not in ("ok", "invalid", "missing") or not isinstance(status["issues"], list)
                or any(not has_text(issue) for issue in status["issues"])):
            raise ValueError(f"{request_id}: invalid request status or issues")
        clauses = clues["verified_clauses"]
        if (not isinstance(clauses, list) or any(not has_text(clause) or clause not in guide for clause in clauses)
                or type(clues["requested"]) is not bool or not clues["requested"] and clauses):
            raise ValueError(f"{request_id}: expected a literal guide clause from the verified evidence audit")
        by_case[row["case_id"]].append((row, status, set(clauses)))

    patterns = defaultdict(lambda: defaultdict(set))
    assessed = [assess_case(i, cases[i], by_case[i], patterns) for i in sorted(cases)]
    ranked_patterns = sorted(patterns, key=lambda key: (-len(patterns[key]), *key))
    pattern_ids = {key: f"pattern-{index:04d}" for index, key in enumerate(ranked_patterns, 1)}
    groups = []
    for key in ranked_patterns:
        task, cue, clause = key
        members = patterns[key]
        groups.append({"id": pattern_ids[key], "task": task, "cue": cue, "guide_clause": clause,
                       "distinct_case_count": len(members),
                       "cases": [{"id": i, "request_ids": sorted(ids)} for i, ids in sorted(members.items())]})
    queue = []
    for row, keys in assessed:
        row["pattern_ids"] = sorted(pattern_ids[key] for key in keys)
        if keys or row["unbound_signals"] or row["unusable_label_request_ids"] or not row["annotation_count"]:
            queue.append({"id": row["id"], "task": row["task"], "pattern_ids": row["pattern_ids"],
                          "largest_observed_pattern": max((len(patterns[key]) for key in keys), default=0)})
    queue.sort(key=lambda row: (-row["largest_observed_pattern"], -len(row["pattern_ids"]), row["id"]))
    return {"status": "pre_human_evidence_triage", "input_sha256": hashes,
            "case_count": len(cases), "request_count": count,
            "requests_by_status": dict(sorted(Counter(row["status"] for row in statuses.values()).items())),
            "cases": [row for row, _ in assessed], "patterns": groups, "review_queue": queue,
            "category_pair_candidates": category_pairs(cases, by_case)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("guide", "cases", "bundle", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        report = build_triage(args.guide, args.cases, args.bundle)
        with args.output.open("xb") as result:
            result.write(encode(report))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")


if __name__ == "__main__":
    main()
