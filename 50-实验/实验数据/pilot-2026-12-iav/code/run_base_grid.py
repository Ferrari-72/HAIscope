"""Run and evaluate the SocialTC base grid (one model/guide/repeat per process)."""

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import shutil
from uuid import uuid4

from hai import llm, refs
from hai.annotate import annotate
from hai.guide import parse_guide, render
from hai.prompts import SYSTEM_ANNOTATE, USER_ANNOTATE
from hai.schemas import Annotation, Item


PILOT = Path(__file__).resolve().parents[1]
VERSIONS = ("G", "G-1", "G-2", "G-3")
AGENTS = ("A", "B")
REPS = (0, 1)
SPLIT_COUNTS = {"seed": 60, "dev": 306, "test": 306}
MIN_REGION = 20


def load_items() -> list[Item]:
    path = PILOT / "data/socialtc.jsonl"
    items = [
        Item(row["id"], row["dataset"], row["text"], row["split"], tuple(row["votes"]))
        for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
    ]
    if (
        Counter(item.split for item in items) != SPLIT_COUNTS
        or len({item.id for item in items}) != len(items)
        or any(item.dataset != "socialtc" for item in items)
    ):
        raise ValueError(f"Unexpected SocialTC split or item IDs in {path}")
    return items


def guide_path(version: str) -> Path:
    directory = PILOT / "guides"
    if version != "G":
        directory /= f"W{version.removeprefix('G-')}"
    return directory / f"{version}.md"


def cell_path(version: str, agent: str, rep: int) -> Path:
    return llm.RUNS_DIR / "ann" / "socialtc" / version / agent / f"rep{rep}-base.jsonl"


def profile_path() -> Path:
    return llm.RUNS_DIR / "ann/socialtc/model_profile.json"


def process_models(dataset: str = "socialtc") -> dict[str, str]:
    return {agent: llm.model_identity(agent, dataset=dataset)["model"] for agent in AGENTS}


def active_models() -> dict[str, str]:
    path = profile_path()
    if not path.is_file():
        return process_models("toxicn")
    binding = json.loads(path.read_text(encoding="utf-8"))
    models = binding["models"]
    if set(models) != set(AGENTS) or len(set(models.values())) != len(AGENTS):
        raise ValueError(f"{path}: expected distinct A/B models")
    return models


def ledger_by_hash() -> dict[str, dict]:
    by_hash = {}
    with (llm.RUNS_DIR / "ledger.jsonl").open("rb") as ledger:
        for line in ledger:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            by_hash[row["request_hash"]] = row
    return by_hash


def original_request_hashes(model: str, item: Item, system: str, scope: list) -> set[str]:
    hashes = set()
    for attempt in (0, 1):
        request = {
            "model": model,
            "system": system,
            "user": USER_ANNOTATE.format(hint="", text=item.text),
            "json_mode": True,
            "logprobs": False,
            "max_tokens": 300,
            "cache_scope": json.dumps([*scope, attempt], ensure_ascii=False, separators=(",", ":")),
        }
        canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        hashes.add(hashlib.sha256(canonical.encode("utf-8")).hexdigest())
    return hashes


def verify_model(
    row: Annotation, expected_model: str, ledger: dict[str, dict],
    *, legacy_source: tuple[Item, str] | None = None,
) -> None:
    source = ledger.get(row.request_hash, {})
    scope = source.get("cache_scope")
    expected = ["annotate", "socialtc", row.version_id, row.item_id, row.rep, row.cell]
    if source.get("model") != expected_model:
        raise ValueError(f"{row.item_id}: request ledger does not bind this annotation to {expected_model}")
    if scope is None and legacy_source is not None:
        item, system = legacy_source
        if row.request_hash in original_request_hashes(expected_model, item, system, expected):
            return
    if scope is None:
        raise ValueError(f"{row.item_id}: request ledger is missing the annotation scope")
    scope = json.loads(scope)
    if not isinstance(scope, list) or scope[:6] != expected or scope[6:] not in ([0], [1]):
        raise ValueError(f"{row.item_id}: invalid request scope for {row.version_id}/{row.agent}/rep{row.rep}")


def write_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_cell(
    version: str, agent: str, rep: int, items: list[Item], guide_bytes: bytes,
    *, expected_model: str | None = None,
) -> dict[str, Annotation]:
    path = cell_path(version, agent, rep)
    expected = {item.id for item in items if rep == 0 or item.split == "test"}
    if not path.is_file():
        raise ValueError(f"{path.relative_to(PILOT)}: missing (expected {len(expected)} rows)")
    records = {}
    guide = parse_guide(guide_bytes.decode("utf-8"), version)
    labels = guide.labels
    for line in path.read_text(encoding="utf-8").splitlines():
        ann = Annotation(**json.loads(line))
        if (
            ann.item_id in records
            or (ann.version_id, ann.agent, ann.rep, ann.cell) != (version, agent, rep, "base")
            or type(ann.valid) is not bool
            or (ann.valid and ann.label not in labels)
            or (not ann.valid and ann.label is not None)
        ):
            raise ValueError(f"{path.relative_to(PILOT)}: invalid row for {ann.item_id}")
        records[ann.item_id] = ann
    if records.keys() != expected:
        raise ValueError(
            f"{path.relative_to(PILOT)}: {len(records)} / {len(expected)} rows "
            f"({len(expected - records.keys())} missing, {len(records.keys() - expected)} extra)"
        )
    stamp = path.with_suffix(".guide.sha256")
    digest = hashlib.sha256(guide_bytes).hexdigest()
    if not stamp.is_file() or stamp.read_text(encoding="ascii").strip() != digest:
        raise ValueError(f"{path.relative_to(PILOT)}: rerun with current {version} guide")
    expected_model = expected_model or active_models()[agent]
    ledger = ledger_by_hash()
    legacy = version == "G" and expected_model == process_models("toxicn")[agent]
    if legacy:
        original_items = {item.id: item for item in items}
        system = (
            SYSTEM_ANNOTATE.replace("{exec_config}\n", "")
            .replace("{guide}", render(guide))
            .replace("{labels}", "、".join(labels))
        )
    for ann in records.values():
        request_hash = ann.request_hash
        if (
            len(request_hash) != 64
            or any(char not in "0123456789abcdef" for char in request_hash)
            or not (llm.RUNS_DIR / "cache" / request_hash[:2] / f"{request_hash}.json").is_file()
        ):
            raise ValueError(f"{path.relative_to(PILOT)}: missing raw response for {ann.item_id}")
        verify_model(
            ann, expected_model, ledger,
            legacy_source=(original_items[ann.item_id], system) if legacy else None,
        )
    return records


def run_cell(version: str, agent: str, rep: int, items: list[Item], guide_bytes: bytes) -> None:
    if process_models()[agent] != active_models()[agent]:
        raise ValueError("Process annotation profile does not match the active SocialTC run")
    guide = parse_guide(guide_bytes.decode("utf-8"), version)
    selected = [item for item in items if rep == 0 or item.split == "test"]
    stamp = cell_path(version, agent, rep).with_suffix(".guide.sha256")
    stamp.unlink(missing_ok=True)
    asyncio.run(annotate(selected, guide, agent, rep=rep))
    write_atomic(stamp, hashlib.sha256(guide_bytes).hexdigest() + "\n")


def activate_profile(items: list[Item], *, apply: bool) -> None:
    old = process_models("toxicn")
    new = process_models()
    if old == new or len(set(new.values())) != len(AGENTS):
        raise ValueError("Run profile activation with an approved change to distinct A/B models")
    marker = profile_path()
    if marker.is_file():
        if active_models() == new:
            print(f"SocialTC profile already active: {new}")
            return
        raise ValueError(f"{marker}: an alternate SocialTC profile is already active")
    archive = llm.RUNS_DIR / "archive/socialtc-original"
    source = marker.parent
    runs = llm.RUNS_DIR.resolve()
    if not source.resolve().is_relative_to(runs) or not archive.resolve().is_relative_to(runs):
        raise ValueError("SocialTC annotation activation paths must remain within runs")
    archive_metadata = archive / "model_profile.json"
    if archive_metadata.exists():
        raise ValueError(f"{archive_metadata}: archival metadata already exists")
    changed = [agent for agent in AGENTS if old[agent] != new[agent]]
    evidence = {}
    moves = []
    guide = guide_path("G").read_bytes()
    for agent in changed:
        for rep in REPS:
            records = read_cell("G", agent, rep, items, guide, expected_model=old[agent])
            cell = cell_path("G", agent, rep)
            evidence[str(cell.relative_to(source))] = {
                "rows": len(records),
                "invalid": sum(not row.valid for row in records.values()),
                "sha256": hashlib.sha256(cell.read_bytes()).hexdigest(),
                "model": old[agent],
            }
        for version in sorted(source.iterdir()):
            before = version / agent
            if not before.is_dir():
                continue
            after = archive / "ann/socialtc" / before.relative_to(source)
            if not before.resolve().is_relative_to(runs) or not after.resolve().is_relative_to(runs):
                raise ValueError("SocialTC annotation archive paths must remain within runs")
            if after.exists():
                raise ValueError(f"{after}: archival destination already exists")
            moves.append((before, after))
    print(f"Verified original G cells to archive: {evidence}")
    print(f"Process models: {new}")
    if not apply:
        return
    binding = {"profile": llm.model_identity("A", dataset="socialtc")["profile"], "models": new}
    history = {"models": {agent: old[agent] for agent in changed}, "cells": evidence}
    completed = []
    try:
        for before, after in moves:
            after.parent.mkdir(parents=True, exist_ok=True)
            before.rename(after)
            completed.append((before, after))
        write_atomic(archive_metadata, json.dumps(history, ensure_ascii=False, indent=2) + "\n")
        write_atomic(marker, json.dumps(binding, ensure_ascii=False, indent=2) + "\n")
    except OSError:
        for before, after in reversed(completed):
            after.rename(before)
        archive_metadata.unlink(missing_ok=True)
        raise
    print(f"Archived original SocialTC {', '.join(changed)}: {archive.relative_to(PILOT)}")
    print(f"Activated SocialTC annotation models: {new}")


def restore_original(trial_logs: list[Path]) -> None:
    runs = llm.RUNS_DIR.resolve()
    archive = runs / "archive/socialtc-original"
    trial = runs / "archive/socialtc-ling-trial"
    root = profile_path().parent
    original = process_models()
    previous = active_models()
    if previous == original or original != process_models("toxicn"):
        raise ValueError("Restore requires the original SocialTC profile and an active replacement")
    changed = [agent for agent in AGENTS if previous[agent] != original[agent]]
    metadata = json.loads((archive / "model_profile.json").read_text(encoding="utf-8"))
    if metadata["models"] != {agent: original[agent] for agent in changed}:
        raise ValueError("Archive model bindings differ from the requested original models")
    preserved = archive / "ann/socialtc"
    for name, evidence in metadata["cells"].items():
        path = preserved / name
        if not path.resolve().is_relative_to(preserved.resolve()):
            raise ValueError(f"Original cell path escapes archive: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != evidence["sha256"]:
            raise ValueError(f"Original archived SHA-256 changed: {name}")
        print(f"Original {name}: {evidence['rows']} rows, sha256 {evidence['sha256']}")
    if trial.exists():
        raise ValueError(f"{trial}: trial archive already exists")

    for folder in (archive, trial, root):
        if not folder.resolve().is_relative_to(runs):
            raise ValueError("SocialTC restoration paths must remain within runs")
    trial.mkdir(parents=True)
    shutil.copy2(profile_path(), trial / profile_path().name)
    trials = [
        record for record in ledger_by_hash().values()
        if record["model"] in {previous[agent] for agent in changed}
    ]
    write_atomic(
        trial / "requests.jsonl",
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in trials),
    )
    if trial_logs:
        logs = trial / "logs"
        logs.mkdir()
        for path in trial_logs:
            shutil.copy2(path, logs / path.name)

    original_dirs = {
        folder / agent: root / folder.name / agent
        for folder in preserved.iterdir() for agent in changed if (folder / agent).is_dir()
    }
    replaced = []
    restored = []
    try:
        for folder in root.iterdir():
            for agent in changed:
                current = folder / agent
                if current.is_dir():
                    destination = trial / "ann/socialtc" / current.relative_to(root)
                    if not current.resolve().is_relative_to(runs) or not destination.resolve().is_relative_to(runs):
                        raise ValueError("Trial annotation paths must remain within runs")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    current.rename(destination)
                    replaced.append((current, destination))
        for previous_path, target in original_dirs.items():
            if not previous_path.resolve().is_relative_to(runs) or not target.resolve().is_relative_to(runs):
                raise ValueError("Original annotation paths must remain within runs")
            target.parent.mkdir(parents=True, exist_ok=True)
            stage = target.with_name(f".{target.name}-{uuid4().hex}")
            shutil.copytree(previous_path, stage)
            stage.rename(target)
            restored.append((target, stage))
        binding = {"profile": "baseline", "models": original}
        write_atomic(profile_path(), json.dumps(binding, ensure_ascii=False, indent=2) + "\n")
    except (OSError, ValueError):
        for target, stage in reversed(restored):
            target.rename(stage)
        for current, destination in reversed(replaced):
            destination.rename(current)
        raise
    print(f"Restored {', '.join(changed)} from exact original archive. Trial preserved {len(trials)} requests at "
          f"{trial.relative_to(PILOT)}")


def compare_cell(
    items: list[Item],
    references: dict[str, str],
    base: dict[str, Annotation],
    rep0: dict[str, Annotation],
    rep1: dict[str, Annotation],
) -> tuple[list[str], list[str], dict[str, int]]:
    new_errors = []
    repairs = []
    counts: Counter = Counter()
    for item in items:
        item_id = item.id
        original = base[item_id]
        current = rep0[item_id]
        truth = references[item_id]
        original_correct = original.valid and original.label == truth
        correct = current.valid and current.label == truth
        if original_correct and not correct:
            new_errors.append(item_id)
        if not original_correct and correct:
            repairs.append(item_id)
        counts[item.split] += correct
        counts["invalid0"] += not current.valid
        if item.split == "test":
            repeated = rep1[item_id]
            counts["invalid1"] += not repeated.valid
            counts["disagreements"] += current.label != repeated.label
    return sorted(new_errors), sorted(repairs), counts


def scan_grid(
    items: list[Item],
) -> dict[tuple[str, str, int], dict[str, Annotation]]:
    completed = {}
    for version in VERSIONS:
        path = guide_path(version)
        if not path.is_file():
            print(f"BLOCKED: missing {path.relative_to(PILOT)}")
            continue
        guide = path.read_bytes()
        for agent in AGENTS:
            for rep in REPS:
                key = (version, agent, rep)
                try:
                    records = read_cell(*key, items, guide)
                except (ValueError, TypeError, AttributeError) as exc:
                    print(f"BLOCKED: {exc}")
                else:
                    completed[key] = records
                    print(f"{version} {agent} rep{rep}: {len(records)} rows")
    print(f"Complete grid cells: {len(completed)}/16")
    return completed


def summarize(
    items: list[Item], completed: dict[tuple[str, str, int], dict[str, Annotation]]
) -> int:
    ready = [
        version for version in VERSIONS
        if all((version, agent, rep) in completed for agent in AGENTS for rep in REPS)
    ]
    if "G" not in ready or len(ready) == 1:
        print("BLOCKED: reporting requires a complete G and at least one complete deletion version")
        return 2

    references = {item.id: refs.get(item.id, purpose="oracle_eval") for item in items}
    dev_test = {item.id for item in items if item.split in ("dev", "test")}
    lines = [
        "# Table 1｜SocialTC 基础网格",
        "",
        " · ".join(f"{agent} = {model}" for agent, model in active_models().items()),
        "",
        "| Agent | 版本 | Test 准确率 | Dev 准确率 | 无效数（rep0 / rep1） | 新错误数 | 反向修好数 | Test 标签不一致率 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    regions = {}
    blocked = []
    for version in ready:
        region = {}
        dev_test_counts = {}
        for agent in AGENTS:
            failures, repairs, counts = compare_cell(
                items, references, completed["G", agent, 0],
                completed[version, agent, 0], completed[version, agent, 1],
            )
            region[agent] = failures
            dev_test_counts[agent] = len(dev_test.intersection(failures))
            test_n = SPLIT_COUNTS["test"]
            dev_n = SPLIT_COUNTS["dev"]
            lines.append(
                f"| {agent} | {version} | {counts['test']}/{test_n} ({counts['test']/test_n:.2%}) | "
                f"{counts['dev']}/{dev_n} ({counts['dev']/dev_n:.2%}) | "
                f"{counts['invalid0']} / {counts['invalid1']} | {len(failures)} | {len(repairs)} | "
                f"{counts['disagreements']}/{test_n} ({counts['disagreements']/test_n:.2%}) |"
            )
        if version != "G":
            regions[f"region_{version.removeprefix('G-')}"] = region
            print(f"{version}: dev+test region sizes {dev_test_counts}; threshold {MIN_REGION}")
            if max(dev_test_counts.values()) < MIN_REGION:
                blocked.append(version)
                print(f"BLOCKED: {version} below deletion threshold. Return to Task 3 Step 4.")

    write_atomic(PILOT / "results/regions.json", json.dumps(regions, ensure_ascii=False, indent=2) + "\n")
    if len(ready) != len(VERSIONS):
        print("BLOCKED: Table 1 requires all eight Agent/version rows")
        return 2
    lines.extend([
        "",
        "新错误和反向修好按 rep0 的全部切分计算。无效标注计入准确率分母。",
        "标签不一致率以全部 test 样本为分母，将无效标注的标签记为缺失值。",
    ])
    write_atomic(PILOT / "results/table1.md", "\n".join(lines) + "\n")
    return 2 if blocked else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "verify"):
        cell = commands.add_parser(command)
        cell.add_argument("--version", choices=VERSIONS, required=True)
        cell.add_argument("--agent", choices=AGENTS, required=True)
        cell.add_argument("--rep", choices=REPS, type=int, required=True)
        if command == "run":
            cell.add_argument("--concurrency", type=int, choices=(4, 8, 16, 32, 64))
    commands.add_parser("check", help="check all 16 cells without API or reference access")
    commands.add_parser("summarize", help="compute registration regions and Table 1")
    activation = commands.add_parser("activate-profile", help="verify and archive the original SocialTC annotations")
    activation.add_argument("--apply", action="store_true")
    restoration = commands.add_parser("restore-original", help="restore original changed-agent annotations and keep the trial")
    restoration.add_argument("--trial-log", action="append", type=Path, default=[])
    args = parser.parse_args()
    items = load_items()
    if args.command == "restore-original":
        try:
            restore_original(args.trial_log)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"BLOCKED: {error}")
            return 2
        return 0
    if args.command == "activate-profile":
        try:
            activate_profile(items, apply=args.apply)
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(f"BLOCKED: {error}")
            return 2
        return 0
    if args.command in ("check", "summarize"):
        completed = scan_grid(items)
        if args.command == "summarize":
            return summarize(items, completed)
        return 0 if len(completed) == 16 else 2

    version, agent, rep = args.version, args.agent, args.rep
    path = guide_path(version)
    if not path.is_file():
        print(f"BLOCKED: missing {path.relative_to(PILOT)}")
        return 2
    guide = path.read_bytes()
    try:
        if args.command == "run":
            if args.concurrency is not None:
                os.environ["HAISCOPE_BATCH_CONCURRENCY"] = str(args.concurrency)
            run_cell(version, agent, rep, items, guide)
        records = read_cell(version, agent, rep, items, guide)
    except (ValueError, TypeError, AttributeError) as exc:
        print(f"BLOCKED: {exc}")
        return 2
    print(f"{version} {agent} rep{rep}: {len(records)} rows, "
          f"{sum(not ann.valid for ann in records.values())} invalid, {cell_path(version, agent, rep)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
