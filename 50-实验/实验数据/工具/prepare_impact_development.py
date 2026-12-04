"""Replay automatic impact ranking and freeze a train-only ToxiCN review queue."""

import argparse
from hashlib import sha256
from pathlib import Path

from prepare_multimodel_cases import DuplicateIndex, norm
from replay_diagnostic_selection import digest, encode, read
from replay_regression_selection import curve, valid_labels
from sample_local_diagnostic_cases import KNOWN_DEVELOPMENT
from select_impact_candidates import project_revision, rank


DATA = Path("50-实验/实验数据")
ARCHIVE = DATA / "2026-11-09-ToxiCN-SocialTC多模型诊断"
TRAIN = Path("30-数据/ToxiCN/sources/official_s_w6t35u/train.json")
REVISION = DATA / "规则修订记录-v1/attack-evidence.json"
TRIALS = (
    ("ToxiCN-本地千问攻击证据小试-v1", "ToxiCN-回归选题-历史回放-v1", "historical"),
    ("ToxiCN-回归选题-前瞻开发-v1", "ToxiCN-回归选题-前瞻开发-v1", "prior_prospective_pool"),
)
DEVELOPMENT = DATA / "ToxiCN-自动影响选题-开发-v1"
SEED = "haiscope-impact-auto-development-v1"
RETEST_BUDGET = 9


def hash_file(path):
    return digest(path.read_bytes())


def replay(workspace, texts, train_sha, scope):
    results = {}
    for trial_name, prior_name, key in TRIALS:
        trial = workspace / DATA / trial_name
        previous = workspace / DATA / prior_name / "ranking.json"
        preset_path, freeze_path, old_path, new_path = (trial / f"{name}.json"
                                                        for name in ("preset", "freeze", "old", "new"))
        preset, prior = read(preset_path), read(previous)
        ids = [row["id"] for row in preset["cases"]]
        pool = [{"id": i, "text": texts[int(i)]} for i in ids]
        ranking = rank(pool, scope, prior["seed"], len(pool))

        frozen, old, new = (read(path) for path in (freeze_path, old_path, new_path))
        manifest = frozen["manifest"]
        if (manifest["corpus_sha256"] != train_sha or manifest["preset_sha256"] != hash_file(preset_path)
                or preset["patch"] != scope["patch"] or frozen["old_sha256"] != hash_file(old_path)
                or old["stage"] != "old" or new["stage"] != "new"
                or old["manifest"] != manifest or new["manifest"] != manifest
                or len(ids) != len(frozen["run_new"]) or set(ids) != set(frozen["run_new"])):
            raise ValueError(f"{trial_name}: archive does not match the selected revision and pool")
        if any(ranking["orders"][method] != prior["orders"][method]
               for method in ("patch_similarity", "random_seeded")):
            raise ValueError(f"{trial_name}: baseline order differs from the archive")
        orders = {**ranking["orders"], "manual_family_impact": prior["orders"]["impact"]}
        expected = {row["id"]: row["expected"] for row in frozen["score_cases"]}
        if (len(expected) != len(frozen["score_cases"]) or expected.keys() & set(frozen["uncertain"])
                or expected.keys() | set(frozen["uncertain"]) != set(ids)):
            raise ValueError(f"{trial_name}: expectations and unresolved rows must partition the pool")
        old_labels, new_labels = (valid_labels(stage["records"], ids) for stage in (old, new))
        full = {method: curve(order, expected, old_labels, new_labels, len(ids)) for method, order in orders.items()}
        results[key] = {
            "status": "retrospective_method_development", "expected_author": frozen["expected_author"],
            "pool_size": len(ids), "budget": prior["budget"], "orders": orders,
            "first_observed_regression_at": {method: next((row["budget"] for row in points if row["regressed"]), None)
                                             for method, points in full.items()},
            "curves": {method: points[:prior["budget"]] for method, points in full.items()},
            "automatic_trace": ranking["impact_trace"],
            "input_sha256": {"text_pool": digest(encode(pool)), "prior_ranking": hash_file(previous),
                             **{path.name: hash_file(path) for path in (preset_path, freeze_path, old_path, new_path)}},
        }
    return results


def new_pool(workspace, texts, snapshot):
    archive = workspace / ARCHIVE
    cases_path, exposure_path = archive / "cases.json", archive / "user-exposure.json"
    known = set(KNOWN_DEVELOPMENT)
    for case in read(cases_path):
        if case["task"] == "ToxiCN":
            index = case["source_index"]
            if case["text"] != texts[index]:
                raise ValueError(f"Archived case differs from the training split: {index}")
            known.add(index)
    prefix = "ToxiCN-train-"
    known.update(int(row["case_id"].removeprefix(prefix)) for row in read(exposure_path)["records"]
                 if row["case_id"].startswith(prefix))
    specs = {workspace / "50-实验/人工审核/ToxiCN-本地归属对照-预设-v1.json"}
    source_paths = {cases_path, exposure_path}
    if snapshot is None:
        for pattern in ("ToxiCN-*/preset.json", "ToxiCN-*/prespec.json", "ToxiCN-*/*/preset.json"):
            specs.update((workspace / DATA).glob(pattern))
        specs.discard(workspace / DEVELOPMENT / "preset.json")
    else:
        frozen = read(snapshot)["exposure_inputs_sha256"]
        frozen_paths = {(workspace / path).resolve() for path in frozen}
        if not specs | source_paths <= frozen_paths or any(not path.is_relative_to(workspace) for path in frozen_paths):
            raise ValueError("Invalid historical exposure snapshot")
        specs = frozen_paths - source_paths
    exposure_hashes = {path.relative_to(workspace).as_posix(): hash_file(path) for path in sorted(specs | source_paths)}
    if snapshot is not None and exposure_hashes != frozen:
        raise ValueError("Exposure records differ from the historical snapshot")
    for path in specs:
        known.update(int(row["id"]) for row in read(path)["cases"])
    if any(not 0 <= i < len(texts) for i in known):
        raise ValueError("Known development index is outside the training split")
    index = DuplicateIndex()
    for i in sorted(known):
        if norm(texts[i]):
            index.add(texts[i], i)
    seen, pool = set(), []
    dropped = {"known_id": 0, "empty": 0, "near_known": 0, "exact_in_pool": 0}
    for i, text in enumerate(texts):
        clean = norm(text)
        if i in known:
            dropped["known_id"] += 1
        elif not clean:
            dropped["empty"] += 1
        elif index.match(text):
            dropped["near_known"] += 1
        elif clean in seen:
            dropped["exact_in_pool"] += 1
        else:
            seen.add(clean)
            pool.append({"id": f"{i:04d}", "text": text})
    return pool, {"excluded_rows": dropped, "exposure_inputs_sha256": exposure_hashes}


def prepare(workspace, output, snapshot):
    train_path, revision_path = workspace / TRAIN, workspace / REVISION
    texts = [row["content"] for row in read(train_path)]  # Only the text column enters retrieval.
    original = read(revision_path)
    scope = project_revision(original)
    guide = workspace / original["guide"]
    if hash_file(guide) != original["guide_sha256"]:
        raise ValueError("The current guide differs from the archived revision")
    train_sha = hash_file(train_path)
    results = replay(workspace, texts, train_sha, scope)
    pool, exclusions = new_pool(workspace, texts, snapshot)
    ranking = rank(pool, scope, SEED, RETEST_BUDGET)
    ranking.update(exclusions)
    all_selected = set().union(*ranking["orders"].values())
    review_ids = sorted(all_selected, key=lambda i: sha256(f"{SEED}/review/{i}".encode()).hexdigest())
    cases = [{"id": i, "review_id": f"R{n:02d}", "text_sha256": digest(texts[int(i)].encode("utf-8"))}
             for n, i in enumerate(review_ids, 1)]
    preset = {"status": "train_only_development_unreviewed", "cases": cases,
              "guide_sha256": original["guide_sha256"], "revision_sha256": hash_file(revision_path),
              "corpus_sha256": train_sha, "text_pool_sha256": digest(encode(pool)),
              "ranking_sha256": digest(encode(ranking)),
              "tool_sha256": hash_file(Path(__file__)),
              "selector_sha256": hash_file(Path(__file__).with_name("select_impact_candidates.py"))}
    # No method, case origin, candidate rule, model predictions or expectations are shown to reviewers.
    review = ["# ToxiCN 开发核对", "",
              "逐条按下方冻结指南判断整条评论。将审核者代号与判断填入 `review-sheet.json`。"
              "每题记有毒（1）、无毒（0）或未决（null），再记原文证据、对应条款和实际用时（秒）。"
              "用时含阅读原文、查指南和填写理由。未审核的题保留初始空值。", "",
              "## 冻结指南", "", guide.read_text(encoding="utf-8-sig").strip(), "", "## 评论", ""]
    for row in cases:
        review.extend((f"### {row['review_id']}", "", *(f"> {line}" for line in texts[int(row["id"])].splitlines()), ""))
    review_bytes = "\n".join(review).encode("utf-8")
    preset["review_sha256"] = digest(review_bytes)
    sheet = {"reviewer_id": "", "packet_sha256": digest(review_bytes), "reviews": [
        {"review_id": row["review_id"], "label": None, "quote": "", "basis": "", "seconds": None}
        for row in cases]}
    output.mkdir(parents=True, exist_ok=False)
    for name, value in (("archive-replay.json", results), ("ranking.json", ranking), ("preset.json", preset),
                        ("review-sheet.json", sheet)):
        (output / name).write_bytes(encode(value))
    (output / "review.md").write_bytes(review_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Reuse and verify the exposure inventory of a saved ranking")
    args = parser.parse_args()
    try:
        prepare(args.workspace.resolve(), args.output, args.snapshot)
    except (TypeError, KeyError, ValueError, IndexError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
