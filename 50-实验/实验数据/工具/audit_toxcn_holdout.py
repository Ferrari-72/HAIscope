"""Check the reserved ToxiCN test split for textual overlap without exporting cases."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from prepare_multimodel_cases import grams, norm
from replay_diagnostic_selection import digest, encode, read
from sample_local_diagnostic_cases import KNOWN_DEVELOPMENT


def summarize_components(development, reserved):
    roots, exact, postings = [], {}, defaultdict(list)
    sets = []
    members = []
    empty_groups = Counter()
    direct_cross_nodes = set()

    def root(i):
        while i != roots[i]:
            roots[i] = roots[roots[i]]
            i = roots[i]
        return i

    for group, texts in (("development", development), ("reserved", reserved)):
        for text in texts:
            clean = norm(text)
            if not clean:
                empty_groups[group] += 1
                continue
            node = exact.get(clean)
            if node is None:
                tokens = grams(text)
                node = len(roots)
                roots.append(node)
                exact[clean] = node
                members.append(Counter())
                matches = Counter(previous for token in tokens for previous in postings[token])
                for previous, overlap in matches.items():
                    union = len(tokens) + len(sets[previous]) - overlap
                    if overlap * 100 >= 85 * union:
                        roots[root(node)] = root(previous)
                        if group == "reserved" and members[previous]["development"]:
                            direct_cross_nodes.add(node)
                for token in tokens:
                    postings[token].append(node)
                sets.append(tokens)
            elif group == "reserved" and members[node]["development"]:
                direct_cross_nodes.add(node)
            members[node][group] += 1

    components = defaultdict(Counter)
    for node, sides in enumerate(members):
        components[root(node)].update(sides)
    cross = [c for c in components.values() if c["development"] and c["reserved"]]
    internal = [c for c in components.values() if c["reserved"] and not c["development"]]
    return {
        "development_rows": len(development), "reserved_rows": len(reserved),
        "empty_after_normalization": {side: empty_groups[side] for side in ("development", "reserved")},
        "reserved_cross_overlap_exact_rows": sum(m["reserved"] for m in members if m["development"]),
        "reserved_cross_overlap_direct_rows": sum(members[node]["reserved"] for node in direct_cross_nodes),
        "reserved_cross_overlap_transitive_rows": sum(c["reserved"] for c in cross),
        "cross_overlap_components": len(cross),
        "reserved_without_detected_development_overlap_rows": sum(c["reserved"] for c in internal),
        "reserved_without_detected_development_overlap_components": len(internal),
        "reserved_internal_multirow_components": sum(c["reserved"] > 1 for c in internal),
        "largest_reserved_internal_component": max((c["reserved"] for c in internal), default=0),
    }


def audit(args):
    archive = args.archive
    sampling = read(archive / "sampling-manifest.json")
    frozen_path = archive / "cases.json"
    exposure_path = archive / "user-exposure.json"
    reserved = sampling["future_holdout"]
    train_bytes = args.train.read_bytes()
    test_bytes = args.reserved.read_bytes()
    if digest(test_bytes) != reserved["sha256"] or reserved["selected_count"] != 0:
        raise ValueError("Expected the intact, unselected reserved test split")
    if digest(frozen_path.read_bytes()) != sampling["artifacts"]["cases.json"]["sha256"]:
        raise ValueError("Archived development list differs from its frozen version")
    train, test = read(args.train), read(args.reserved)
    if len(test) != reserved["rows"]:
        raise ValueError("Reserved row count differs")
    history = set(KNOWN_DEVELOPMENT)
    for case in read(frozen_path):
        if case["task"] == "ToxiCN":
            i = case["source_index"]
            if train[i]["content"] != case["text"]:
                raise ValueError(f"Archived case differs from the source: {case['id']}")
            history.add(i)
    for row in read(exposure_path)["records"]:
        prefix = "ToxiCN-train-"
        if row["case_id"].startswith(prefix):
            history.add(int(row["case_id"].removeprefix(prefix)))
    if args.snapshot:
        frozen_presets = read(args.snapshot)["input_sha256"]["presets"]
        local_specs = {Path(path) for path in frozen_presets}
        actual_hashes = {path.as_posix(): digest(path.read_bytes()) for path in sorted(local_specs)}
        if actual_hashes != frozen_presets or args.earliest_preset.resolve() not in {path.resolve() for path in local_specs}:
            raise ValueError("Local presets differ from the archived audit scope")
    else:
        local_specs = set(args.experiments.glob("ToxiCN-*/preset.json"))
        local_specs.update(args.experiments.glob("ToxiCN-*/prespec.json"))
        local_specs.update(args.experiments.glob("ToxiCN-*/*/preset.json"))
        local_specs.add(args.earliest_preset)
        actual_hashes = {path.as_posix(): digest(path.read_bytes()) for path in sorted(local_specs)}
    for path in sorted(local_specs):
        history.update(int(case["id"]) for case in read(path)["cases"])
    if any(not 0 <= i < len(train) for i in history):
        raise ValueError("Development index outside the training source")

    result = summarize_components([train[i]["content"] for i in sorted(history)], [row["content"] for row in test])
    result.update({
        "status": "textual_overlap_audit_only_no_formal_split",
        "method": "Exact normalized match or character 5-gram Jaccard >= 0.85; connected components over known development and official test.",
        "limits": "No source-thread IDs, semantic adjudication, human visibility attestation or evaluation labels were used. Inputs cover registered local development and the archived diagnosis.",
        "input_sha256": {
            "train": digest(train_bytes), "reserved": digest(test_bytes),
            "frozen_development": digest(frozen_path.read_bytes()),
            "archived_exposure": digest(exposure_path.read_bytes()),
            "sampling_manifest": digest((archive / "sampling-manifest.json").read_bytes()),
            "presets": actual_hashes,
            "tool": digest(Path(__file__).read_bytes()),
        },
    })
    if args.snapshot:
        result["input_sha256"]["audit_scope_snapshot"] = digest(args.snapshot.read_bytes())
    with args.output.open("xb") as output:
        output.write(encode(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("train", "reserved", "archive", "experiments", "earliest_preset", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--snapshot", type=Path, help="Use and validate the preset inventory from a prior audit")
    args = parser.parse_args()
    try:
        audit(args)
    except (ValueError, IndexError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
