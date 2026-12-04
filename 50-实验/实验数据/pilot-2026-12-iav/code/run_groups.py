"""Build, summarize, and verify Task 6 groups for the pilot worlds."""

import argparse
import asyncio
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

from hai import llm
from hai.guide import parse_guide
from hai.module1 import error_items, make_groups, summarize
from hai.schemas import Annotation, Group, Guide, Item
import run_base_grid
import run_toxicn


ROOT = Path(__file__).resolve().parents[1]
WORLDS = ("W1", "W2", "W3", "T")
AGENTS = ("A", "B")
SOURCES = {"seed": "seed", "eval": "dev"}
RESULT_PATH = ROOT / "results" / "groups.jsonl"
AUDIT_DIR = ROOT / "runs" / "groups"


def _digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def _json_lines(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def _raw_path(request_hash: str) -> Path:
    if len(request_hash) != 64 or any(char not in "0123456789abcdef" for char in request_hash):
        raise ValueError("Malformed request hash")
    return llm.RUNS_DIR / "cache" / request_hash[:2] / f"{request_hash}.json"


def load_inputs(world: str) -> tuple[list[Item], Guide, dict[str, list[Annotation]], dict[str, str]]:
    dataset = "toxicn" if world == "T" else "socialtc"
    version = "G" if world == "T" else f"G-{world[1]}"
    guide_path = ROOT / "guides" / world / f"{version}.md"
    rules_path = guide_path.with_name("rules.json")
    guide_bytes = guide_path.read_bytes()
    guide = parse_guide(guide_bytes.decode("utf-8"), version)
    rules = json.loads(rules_path.read_text(encoding="utf-8"))
    if not guide.labels or not isinstance(rules, list) or not rules:
        raise ValueError(f"Missing labels or rules for {world}")
    if any(row["category"] not in guide.labels or not isinstance(row["source_title"], str) for row in rules):
        raise ValueError(f"Unexpected rule entry for {world}")

    data_path = ROOT / "data" / f"{dataset}.jsonl"
    items = run_toxicn.load_items() if world == "T" else run_base_grid.load_items()
    anns = {}
    inputs = [guide_path, rules_path, data_path]
    for agent in AGENTS:
        if world == "T":
            path = run_toxicn.baseline_path(agent, 0)
            records = run_toxicn.completed_baseline(items, agent, 0)
            if len(records) != len(items):
                raise ValueError(f"{path.relative_to(ROOT)}: {len(records)}/{len(items)} records")
            anns[agent] = [Annotation(**row) for row in records.values()]
            for ann in anns[agent]:
                if (ann.valid and ann.label not in guide.labels) or (not ann.valid and ann.label is not None):
                    raise ValueError(f"Unexpected label for {ann.item_id} in {path.relative_to(ROOT)}")
                if not _raw_path(ann.request_hash).is_file():
                    raise ValueError(f"No raw response for {ann.item_id} in {path.relative_to(ROOT)}")
        else:
            path = run_base_grid.cell_path(version, agent, 0)
            records = run_base_grid.read_cell(version, agent, 0, items, guide_bytes)
            anns[agent] = list(records.values())
            inputs.append(path.with_suffix(".guide.sha256"))
        inputs.append(path)
    return items, guide, anns, {path.relative_to(ROOT).as_posix(): _digest(path) for path in inputs}


def prepare_groups(
    world: str, items: list[Item], anns: dict[str, list[Annotation]],
) -> tuple[list[tuple[str, Group]], dict[str, dict]]:
    errors = set(error_items(world, anns, items))
    groups = []
    counts = {}
    for source, split in SOURCES.items():
        ids = {item.id for item in items if item.split == split}
        error_ids = sorted(errors & ids)
        current = make_groups(world, error_ids, anns)
        groups.extend(
            (source, replace(group, group_id=f"{world}-{source}-{index}"))
            for index, group in enumerate(current, 1)
        )
        counts[source] = {
            "items": len(ids), "errors": len(error_ids), "groups": len(current),
            "grouped_items": sum(len(group.item_ids) for group in current),
            "invalid_annotations": {
                agent: sum(ann.item_id in ids and not ann.valid for ann in records)
                for agent, records in anns.items()
            },
        }
    return groups, counts


async def _summarize_world(
    groups: list[tuple[str, Group]], items: list[Item], guide: Guide,
) -> tuple[list[dict], list[dict]]:
    limit = asyncio.Semaphore(16)

    async def one(source: str, group: Group) -> tuple[dict, dict]:
        audit = {"group_id": group.group_id, "source": source}
        async with limit:
            summary = await summarize(group, items, guide, audit=audit)
        return {**asdict(replace(group, summary=summary)), "source": source}, audit

    pairs = await asyncio.gather(*(one(source, group) for source, group in groups))
    return [row for row, _ in pairs], [audit for _, audit in pairs]


def _publish(world: str, rows: list[dict], audit: dict) -> None:
    existing = run_toxicn.read_jsonl(RESULT_PATH) if RESULT_PATH.is_file() else []
    combined = [row for row in existing if row["world"] != world] + rows
    combined.sort(key=lambda row: WORLDS.index(row["world"]))
    run_base_grid.write_atomic(RESULT_PATH, _json_lines(combined))
    run_base_grid.write_atomic(
        AUDIT_DIR / f"{world}.json", json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
    )


def _verify(world: str) -> dict:
    audit = json.loads((AUDIT_DIR / f"{world}.json").read_text(encoding="utf-8"))
    if audit["world"] != world or not audit["complete"]:
        raise ValueError(f"Incomplete group run for {world}")
    for relative, digest in audit["inputs"].items():
        if _digest(ROOT / relative) != digest:
            raise ValueError(f"Input changed: {relative}")
    rows = [row for row in run_toxicn.read_jsonl(RESULT_PATH) if row["world"] == world]
    if sha256(_json_lines(rows).encode("utf-8")).hexdigest() != audit["groups_sha256"]:
        raise ValueError(f"Group rows do not match the completion record for {world}")
    for source, counts in audit["counts"].items():
        selected = [row for row in rows if row["source"] == source]
        if (len(selected), sum(len(row["item_ids"]) for row in selected)) != (
            counts["groups"], counts["grouped_items"],
        ):
            raise ValueError(f"Group counts disagree for {world}/{source}")
    for request in audit["summary_requests"]:
        if any(not _raw_path(digest).is_file() for digest in request["request_hashes"]):
            raise ValueError(f"Missing raw summary response for {request['group_id']}")
    return audit


def _print_counts(world: str, counts_by_source: dict[str, dict]) -> None:
    for source, counts in counts_by_source.items():
        invalid = ", ".join(f"{agent}={count}" for agent, count in counts["invalid_annotations"].items())
        print(f"{world} {source}: {counts['groups']} groups, {counts['grouped_items']} grouped items, "
              f"{counts['errors']}/{counts['items']} errors, invalid annotations {invalid}")


async def _run(world: str, *, count_only: bool, max_summary_requests: int | None) -> None:
    items, guide, anns, inputs = load_inputs(world)
    groups, counts = prepare_groups(world, items, anns)
    _print_counts(world, counts)
    print(f"{world}: {len(groups)} summary requests before retries")
    if count_only:
        return
    if max_summary_requests is not None and 2 * len(groups) > max_summary_requests:
        raise ValueError(f"Up to {2 * len(groups)} summary requests including one retry per group")
    rows, requests = await _summarize_world(groups, items, guide)
    audit = {
        "world": world, "version": guide.version_id, "complete": True, "inputs": inputs,
        "counts": counts, "baseline_rows": {agent: len(records) for agent, records in anns.items()},
        "groups_sha256": sha256(_json_lines(rows).encode("utf-8")).hexdigest(),
        "summary_requests": requests,
    }
    _publish(world, rows, audit)
    _verify(world)
    invalid = sum(not request["valid"] for request in requests)
    print(f"{world}: verified {RESULT_PATH.relative_to(ROOT)} and "
          f"{(AUDIT_DIR / f'{world}.json').relative_to(ROOT)}, {invalid}/{len(requests)} invalid summaries")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", action="append", choices=WORLDS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--count-only", action="store_true", help="count groups without model requests or result files")
    mode.add_argument("--verify", action="store_true", help="verify published results without model or reference access")
    parser.add_argument("--max-summary-requests", type=int, help="request budget including retries")
    args = parser.parse_args()

    status = 0
    for world in dict.fromkeys(args.world or WORLDS):
        try:
            if args.verify:
                audit = _verify(world)
                _print_counts(world, audit["counts"])
                requests = audit["summary_requests"]
                print(f"{world}: complete, baseline rows {audit['baseline_rows']}, "
                      f"{sum(not row['valid'] for row in requests)}/{len(requests)} invalid summaries")
            else:
                asyncio.run(_run(world, count_only=args.count_only, max_summary_requests=args.max_summary_requests))
        except (OSError, KeyError, TypeError, ValueError) as error:
            print(f"{world}: BLOCKED: {error}", file=sys.stderr)
            status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
