"""Generate and verify initial rule tables and separate oracle evaluation tables."""

import argparse
import asyncio
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sys
from uuid import uuid4

from hai.guide import parse_guide
from hai.rules import extract_rules, infer_rules
from hai.schemas import Item, RuleEntry


_PILOT = Path(__file__).resolve().parents[1]
_WORLDS = ("W1", "W2", "W3", "T")


def _write_json(path: Path, value: list[dict] | dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8", newline="\n",
        )
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def _paths(root: Path, world: str, oracle: bool) -> tuple[Path, Path, Path]:
    if world not in _WORLDS:
        raise ValueError(f"Unknown world {world!r}")
    guides = root / "guides"
    initial_version = "G" if world == "T" else f"G-{world[1]}"
    initial = guides / world / f"{initial_version}.md"
    source = guides / "G.md" if oracle and world != "T" else initial
    path = root / "results" / "oracle_rules" / f"{world}.json" if oracle else initial.with_name("rules.json")
    return initial, source, path


def _guide_snapshot(
    root: Path, world: str, oracle: bool, expected_guide_sha256: str | None,
) -> tuple[dict, bytes, Path]:
    initial, source, path = _paths(root, world, oracle)
    initial_raw = initial.read_bytes()
    initial_hash = sha256(initial_raw).hexdigest()
    if expected_guide_sha256 is not None and initial_hash != expected_guide_sha256:
        raise ValueError(f"{world} guide SHA-256 is {initial_hash}, expected {expected_guide_sha256}")
    source_raw = initial_raw if source == initial else source.read_bytes()
    return {
        "world": world,
        "purpose": "oracle_eval" if oracle else "seed",
        "world_guide_sha256": initial_hash,
        "prompt_guide_sha256": sha256(source_raw).hexdigest(),
    }, source_raw, path


def _artifacts(path: Path) -> tuple[Path, Path]:
    return path.with_name(f"{path.stem}.requests.json"), path.with_name(f"{path.stem}.meta.json")


async def build_world(
    root: Path, world: str, *, oracle: bool, concurrency: int = 16,
    expected_guide_sha256: str | None = None,
) -> tuple[list[RuleEntry], list[dict]]:
    provenance, source_raw, path = _guide_snapshot(root, world, oracle, expected_guide_sha256)
    version = "G" if oracle or world == "T" else f"G-{world[1]}"
    guide = parse_guide(source_raw.decode("utf-8"), version)
    if not guide.labels:
        raise ValueError(f"Guide for {world} has no labels")
    dataset = "toxicn" if world == "T" else "socialtc"
    items = []
    with (root / "data" / f"{dataset}.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["dataset"] != dataset:
                raise ValueError(f"Item {row['id']!r} belongs to {row['dataset']!r}, expected {dataset!r}")
            if oracle or row["split"] == "seed":
                row["votes"] = tuple(row["votes"])
                items.append(Item(**row))
    audit = []
    options = dict(
        purpose=provenance["purpose"], audit=audit, concurrency=concurrency,
        cache_scope=None if world == "T" else f"{world}:{provenance['world_guide_sha256']}",
    )
    rules = await extract_rules(guide, **options)
    rules = await infer_rules(guide, rules, items, **options)
    current, _, _ = _guide_snapshot(root, world, oracle, expected_guide_sha256)
    if current != provenance:
        raise ValueError(f"{world} guide SHA-256 changed during generation")
    requests_path, metadata_path = _artifacts(path)
    _write_json(requests_path, audit)
    _write_json(path, [asdict(rule) for rule in rules])
    _write_json(metadata_path, {
        **provenance, "source_item_count": len(items),
        "rules_sha256": sha256(path.read_bytes()).hexdigest(),
        "requests_sha256": sha256(requests_path.read_bytes()).hexdigest(),
    })
    return rules, audit


def verify_world(
    root: Path, world: str, *, oracle: bool, expected_guide_sha256: str | None = None,
) -> tuple[int, int, int, int]:
    provenance, source_raw, path = _guide_snapshot(root, world, oracle, expected_guide_sha256)
    requests_path, metadata_path = _artifacts(path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if any(metadata.get(key) != value for key, value in provenance.items()):
        raise ValueError(f"{world} rules were generated from a different guide SHA-256")
    rules_raw = path.read_bytes()
    requests_raw = requests_path.read_bytes()
    if (
        metadata.get("rules_sha256") != sha256(rules_raw).hexdigest()
        or metadata.get("requests_sha256") != sha256(requests_raw).hexdigest()
    ):
        raise ValueError(f"{world} rule or request output SHA-256 does not match the manifest")
    rules = json.loads(rules_raw)
    requests = json.loads(requests_raw)
    labels = parse_guide(source_raw.decode("utf-8"), "verify").labels
    expected = [(label, origin) for origin in ("guide", "inferred") for label in labels]
    observed = [(request["category"], request["origin"]) for request in requests]
    if observed != expected or any(request["purpose"] != provenance["purpose"] for request in requests):
        raise ValueError(f"{world} request audit does not cover the expected categories and origins")
    for request in requests:
        hashes = request["request_hashes"]
        if not 1 <= len(hashes) <= 2:
            raise ValueError(f"{world} request audit has an unexpected number of attempts")
        for request_hash in hashes:
            raw = root / "runs" / "cache" / request_hash[:2] / f"{request_hash}.json"
            if not raw.is_file():
                raise FileNotFoundError(f"Missing raw rule response: {raw}")
    return (
        len(rules), sum(rule["origin"] == "inferred" for rule in rules),
        sum(not request["valid"] for request in requests), len(requests),
    )


async def _run(args: argparse.Namespace) -> int:
    status = 0
    modes = (False, True) if args.both else (args.oracle,)
    for world in args.world or _WORLDS:
        for oracle in modes:
            mode = "oracle" if oracle else "initial"
            try:
                if not args.verify:
                    await build_world(
                        _PILOT, world, oracle=oracle, concurrency=args.concurrency,
                        expected_guide_sha256=args.guide_sha256,
                    )
                total, inferred, invalid, requests = verify_world(
                    _PILOT, world, oracle=oracle, expected_guide_sha256=args.guide_sha256,
                )
            except (FileNotFoundError, ValueError) as error:
                print(f"{world} {mode}: {error}", file=sys.stderr)
                status = 1
                break
            print(f"{world} {mode}: {total} rules, {inferred} inferred, {invalid}/{requests} invalid", flush=True)
    return status


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", action="append", choices=_WORLDS, help="world to process, repeat as needed")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--oracle", action="store_true", help="use the oracle evaluation inputs and destination")
    mode.add_argument("--both", action="store_true", help="run or verify both modes in order")
    parser.add_argument("--verify", action="store_true", help="verify artifacts and raw responses without model requests")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--guide-sha256", help="expected SHA-256 of this world's initial guide")
    args = parser.parse_args()
    if args.guide_sha256 and len(args.world or ()) != 1:
        parser.error("--guide-sha256 requires exactly one --world")
    if not 1 <= args.concurrency <= 64:
        parser.error("--concurrency must be between 1 and 64")
    return asyncio.run(_run(args))


if __name__ == "__main__":
    raise SystemExit(main())
