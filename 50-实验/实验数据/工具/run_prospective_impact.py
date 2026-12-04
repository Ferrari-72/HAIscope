"""Freeze a fresh shared ToxiCN pool, rank from old reasons, and run the revision."""

import argparse
import os
from pathlib import Path
import sys

import run_local_toxicity_trial as local
from local_trial_request_log import expected_requests, verify_pair, verify_stage
from prepare_impact_development import REVISION, TRAIN, hash_file, new_pool
from prepare_impact_local_pair import save
from prepare_multimodel_cases import DuplicateIndex
from rank_impact_by_scope import attribution_signal, scope_order
from rank_impact_with_reasons import rank_impact
from replay_diagnostic_selection import digest, encode, read
from select_impact_candidates import rank


SEED = "haiscope-impact-prospective-shared-v1"
SIZE_PER_SOURCE = 9
WEIGHTS_SHA = "a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50"


def run(workspace, directory, weights, server, *, attribution=False):
    corpus_path = workspace / TRAIN
    revision_path = workspace / (REVISION.with_name("attribution.json") if attribution else REVISION)
    seed = SEED + "-attribution" if attribution else SEED
    corpus = read(corpus_path)
    revision = read(revision_path)
    guide = workspace / revision["guide"]
    if hash_file(guide) != revision["guide_sha256"]:
        raise ValueError("Unexpected guide revision")
    pool, exclusions = new_pool(workspace, [row["content"] for row in corpus], None)
    by_id = {row["id"]: row for row in pool}
    orders = rank(pool, revision, seed, SIZE_PER_SOURCE * 6)["orders"]
    index, selected = DuplicateIndex(), {}
    sources = ("random_seeded", "automatic_impact") if attribution else ("automatic_impact", "random_seeded")
    for source in sources:
        count = 0
        for case_id in orders[source]:
            text = by_id[case_id]["text"]
            if index.match(text):
                continue
            index.add(text, case_id)
            selected[case_id] = source
            count += 1
            if count == SIZE_PER_SOURCE:
                break
        if count != SIZE_PER_SOURCE:
            raise ValueError(f"Could not form the prespecified cohort for {source}")
    ids = sorted(selected)
    directory.mkdir()
    save(directory / "cohort.json", {
        "scope": "prospective_development_shared_pool",
        "sampling": "Equal groups from text-scope and seeded random after exposure and text deduplication",
        "seed": seed, "corpus_sha256": hash_file(corpus_path), "revision_sha256": hash_file(revision_path),
        **({"revision_path": revision_path.relative_to(workspace).as_posix(),
            "scope_selector_sha256": hash_file(Path(attribution_signal.__code__.co_filename)),
            "control_interval": 4} if attribution else {}),
        "cases": [{"id": i, "source": selected[i], "text_sha256": digest(by_id[i]["text"].encode())} for i in ids],
        **exclusions,
    })
    save(directory / "preset.json", {
        "model": "Qwen3.5-4B (Ollama text model layer)", "weights_sha256": WEIGHTS_SHA, "max_new_tokens": 224,
        "reasoning_mode": "off", "cohort_sha256": hash_file(directory / "cohort.json"),
        "instruction": revision["comparison_input"], "patch": revision["patch"],
        "cases": [{"id": i} for i in ids],
    })
    os.environ["LLAMA_ARG_REASONING"] = "off"

    def stage(name):
        sys.argv = [local.__file__, str(directory), name, str(weights), str(server), "--record-requests"]
        local.main()

    stage("old")
    old_path = directory / "old.json"
    old_log = directory / "old.requests.jsonl"
    preset = read(directory / "preset.json")
    old = read(old_path)
    verify_stage(old_log, expected_requests(preset, "old", guide.read_text(encoding="utf-8-sig"), corpus, ids),
                 old["records"])
    reasons = {i: old["records"][i].get("reason") if old["records"][i]["status"] == "valid" else None for i in ids}
    ranking = freeze_ranking([by_id[i] for i in ids], revision, reasons, seed, SIZE_PER_SOURCE,
                             attribution=attribution)
    ranking.update(old_sha256=hash_file(old_path), cohort_sha256=hash_file(directory / "cohort.json"),
                   selector_input_sha256=digest(encode(reasons)))
    save(directory / "ranking.json", ranking)
    save(directory / "freeze.json", {
        "manifest": old["manifest"], "old_sha256": hash_file(old_path), "old_requests_sha256": hash_file(old_log),
        "ranking_sha256": hash_file(directory / "ranking.json"), "run_new": ids,
    })
    stage("new")
    save(directory / "verified-pair.json", verify_pair(directory, guide, corpus_path))


def freeze_ranking(pool, revision, reasons, seed, budget, *, attribution):
    if not attribution:
        return rank_impact(pool, revision, reasons, seed, budget)
    result = rank_impact(pool, revision, reasons, seed, len(pool))
    active = {row["id"] for row in pool if attribution_signal(row["text"])}
    orders = result["orders"]
    scoped = {f"scope_{key}": scope_order(orders[key], active, budget)
              for key in ("patch_similarity", "impact_with_reasons")}
    return {**result, "budget": budget, "scope_cue_ids": sorted(active),
            "orders": {**{key: order[:budget] for key, order in orders.items()}, **scoped},
            "impact_trace": result["impact_trace"][:budget]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "output", "weights", "server"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--attribution", action="store_true")
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ("workspace", "output", "weights", "server")),
        attribution=args.attribution)


if __name__ == "__main__":
    main()
