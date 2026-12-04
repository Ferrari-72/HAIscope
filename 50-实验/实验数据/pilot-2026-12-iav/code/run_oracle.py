"""Run the SocialTC oracle grid and publish outcomes only after complete coverage.

The manifest is a JSON object keyed by a subset of W1, W2, W3. Each entry has a
deletion_labels pair and the planned revisions, each with revision_id, role,
and a pilot-relative guide path. The D8 time gate allows W3 to omit the L group.
"""

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys

from hai import llm, refs
from hai.annotate import annotate
from hai.guide import parse_guide
from hai.outcomes import outcome
from hai.schemas import Annotation, Item, Outcome
from run_base_grid import (
    AGENTS, PILOT, active_models, guide_path, ledger_by_hash, load_items,
    process_models, read_cell, verify_model, write_atomic,
)


WORLDS = ("W1", "W2", "W3")
REPEATED = {"baseline", "R-medium"}
D8_W3_ROLES = REPEATED | {"R-narrow", "R-broad"}


def oracle_concurrency(args: argparse.Namespace) -> int | None:
    if getattr(args, "proxy_route", "default") == "xing":
        return args.concurrency or 8
    if (args.command, args.world, args.version, args.agent, args.rep, args.test_only, args.concurrency) != (
        "run", "W2", "W2-R-broad", "PROXY", 0, True, 1,
    ):
        return args.concurrency
    parent = os.getppid()
    marker = llm.RUNS_DIR / "queue" / f"oracle-proxy-W2-R-broad-concurrency2.{parent}.armed"
    if not marker.is_file():
        return args.concurrency
    try:
        with marker.with_suffix(".consumed").open("x", encoding="ascii") as claim:
            claim.write(f"{os.getpid()}\n")
    except FileExistsError:
        return args.concurrency
    marker.unlink(missing_ok=True)
    # Keep argv unchanged so the armed deadline still recognizes this worker.
    llm.trace_proxy_trial = True
    print(json.dumps({
        "event": "oracle_proxy_trial", "time": datetime.now(timezone.utc).isoformat(),
        "pid": os.getpid(), "supervisor": parent, "version": args.version,
        "model": llm.MODELS["PROXY"], "concurrency": 2,
    }), flush=True)
    return 2


@dataclass(frozen=True)
class Revision:
    id: str
    role: str
    guide: Path


@dataclass(frozen=True)
class Job:
    version: str
    guide: Path
    agent: str
    rep: int
    proxy_route: str = "default"

    @property
    def cell(self) -> str:
        return "oracle-xing" if self.proxy_route == "xing" else "oracle"

    @property
    def path(self) -> Path:
        return llm.RUNS_DIR / "ann/socialtc" / self.version / self.agent / f"rep{self.rep}-{self.cell}.jsonl"

    @property
    def stamp(self) -> Path:
        return self.path.with_suffix(".guide.sha256")


def load_manifest(
    path: Path, worlds: tuple[str, ...] | None = None
) -> dict[str, tuple[tuple[str, str], list[Revision]]]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) - set(WORLDS):
        raise ValueError("Manifest keys must be W1, W2 or W3")
    selected = worlds if worlds is not None else tuple(world for world in WORLDS if world in value)
    missing = set(selected) - set(value)
    if missing or not selected:
        raise ValueError(f"Manifest missing candidate worlds: {', '.join(sorted(missing or WORLDS))}")
    revision_owners = {}
    for world, entry in value.items():
        for row in entry["revisions"]:
            revision_id = row["revision_id"]
            key = revision_id.casefold()
            if key in revision_owners:
                raise ValueError(f"{world}: duplicate revision ID {revision_id}")
            revision_owners[key] = world
    ids = {"g", "g-1", "g-2", "g-3"}
    manifest = {}
    for world in selected:
        labels = tuple(value[world]["deletion_labels"])
        if len(labels) != 2 or len(set(labels)) != 2 or any(not isinstance(x, str) or not x for x in labels):
            raise ValueError(f"{world}: expected two distinct deletion labels")
        revisions = []
        for row in value[world]["revisions"]:
            version = row["revision_id"]
            guide = (PILOT / row["guide"]).resolve()
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", version) or version.casefold() in ids:
                raise ValueError(f"{world}: duplicate or invalid revision ID {version}")
            if not guide.is_relative_to(PILOT) or not guide.is_file():
                raise ValueError(f"{world}/{version}: missing pilot guide {row['guide']}")
            expected_sha = row.get("guide_sha256")
            if expected_sha is not None and hashlib.sha256(guide.read_bytes()).hexdigest() != expected_sha:
                raise ValueError(f"{world}/{version}: current guide differs from the manifest SHA-256")
            ids.add(version.casefold())
            revisions.append(Revision(version, row["role"], guide))
        roles = Counter(revision.role for revision in revisions)
        complete = len(revisions) == 7 and all(roles[role] == 1 for role in REPEATED)
        reduced = world == "W3" and roles == Counter(D8_W3_ROLES)
        if not (complete or reduced):
            raise ValueError(f"{world}: expected seven revisions or the four D8 roles for W3")
        manifest[world] = labels, revisions
    return manifest


def old_version(world: str) -> str:
    return f"G-{world[1:]}"


def w2_proxy_selection(world: str, revisions: list[Revision]) -> tuple[Path, dict] | None:
    route_file = PILOT / "runs/proxy_routes/W2.json"
    if world != "W2" or not route_file.is_file():
        return None
    expected = {
        "world": "W2", "route": "xing", "model": llm.XING_PROXY_MODEL, "split": "test",
        "versions": [old_version(world), *(revision.id for revision in revisions)],
    }
    if json.loads(route_file.read_bytes()) != expected:
        raise ValueError(f"{route_file}: selected PROXY route must cover the W2 baseline and every revision")
    return route_file, expected


def jobs_for(world: str, revisions: list[Revision], *, proxy_route: str = "default") -> list[Job]:
    old = old_version(world)
    jobs = [Job(old, guide_path(old), "PROXY", 0, proxy_route=proxy_route)]
    for revision in revisions:
        jobs.extend(Job(revision.id, revision.guide, agent, 0) for agent in AGENTS)
        jobs.append(Job(revision.id, revision.guide, "PROXY", 0, proxy_route=proxy_route))
        if world == "W2" and revision.role in REPEATED:
            jobs.extend(Job(revision.id, revision.guide, agent, 1) for agent in AGENTS)
    return jobs


def oracle_coverage(world: str, version: str, agent: str, rep: int, items: list[Item]) -> list[Item]:
    """Return the expected Task 12 source annotations for a single cell."""
    if rep == 1 or (
        agent == "PROXY" and (world != "W2" or version != old_version(world))
    ) or (agent == "B" and world != "W2"):
        return [item for item in items if item.split == "test"]
    return [item for item in items if item.split in {"dev", "test"}]


def read_world_job(world: str, job: Job, items: list[Item]) -> dict[str, Annotation]:
    if job.proxy_route == "xing":
        return read_job(job, _xing_items(world, job, items), expected_model=llm.XING_PROXY_MODEL)
    covered = oracle_coverage(world, job.version, job.agent, job.rep, items)
    if job.agent == "PROXY" and world != "W2":
        return read_job(job, covered, expected_model=llm.PAID_PROXY_MODEL)
    return read_job(job, covered)


def _xing_items(world: str, job: Job, items: list[Item]) -> list[Item]:
    if world != "W2" or job.agent != "PROXY" or job.rep != 0:
        raise ValueError("Xing is only available for W2 PROXY rep0")
    return [item for item in items if item.split == "test"]


def read_job(
    job: Job, items: list[Item], *, expected_model: str | None = None,
) -> dict[str, Annotation]:
    expected = {item.id for item in items if job.rep == 0 or item.split == "test"}
    if not job.path.is_file():
        raise ValueError(f"{job.path.relative_to(PILOT)}: missing ({len(expected)} rows expected)")
    guide_bytes = job.guide.read_bytes()
    if (
        not job.stamp.is_file()
        or job.stamp.read_text(encoding="ascii").strip() != hashlib.sha256(guide_bytes).hexdigest()
    ):
        raise ValueError(f"{job.path.relative_to(PILOT)}: rerun with the current guide")
    labels = parse_guide(guide_bytes.decode("utf-8"), job.version).labels
    records = {}
    if job.proxy_route == "xing" and expected_model not in (None, llm.XING_PROXY_MODEL):
        raise ValueError("Xing PROXY evidence requires the Xing model")
    expected_model = expected_model or (
        llm.XING_PROXY_MODEL if job.proxy_route == "xing" else
        active_models()[job.agent] if job.agent in AGENTS
        else llm.model_identity("PROXY", dataset="socialtc")["model"]
    )
    ledger = ledger_by_hash()
    for line in job.path.read_text(encoding="utf-8").splitlines():
        record = Annotation(**json.loads(line))
        request_hash = record.request_hash
        if (
            record.item_id in records
            or (record.version_id, record.agent, record.rep, record.cell)
            != (job.version, job.agent, job.rep, job.cell)
            or type(record.valid) is not bool
            or (record.valid and record.label not in labels)
            or (not record.valid and record.label is not None)
            or not re.fullmatch(r"[0-9a-f]{64}", request_hash)
            or not (llm.RUNS_DIR / "cache" / request_hash[:2] / f"{request_hash}.json").is_file()
        ):
            raise ValueError(f"{job.path.relative_to(PILOT)}: invalid record for {record.item_id}")
        if expected_model in (llm.PAID_PROXY_MODEL, llm.XING_PROXY_MODEL):
            source = ledger.get(request_hash, {})
            scope = json.loads(source.get("cache_scope") or "null")
            if not isinstance(scope, list) or len(scope) != 8 or scope[-1] != expected_model:
                raise ValueError(f"{record.item_id}: invalid model-bound PROXY request scope")
            legacy_scope = {**source, "cache_scope": json.dumps(scope[:-1])}
            verify_model(record, expected_model, {request_hash: legacy_scope})
        else:
            verify_model(record, expected_model, ledger)
        records[record.item_id] = record
    if records.keys() != expected:
        raise ValueError(f"{job.path.relative_to(PILOT)}: wrong item coverage ({len(records)}/{len(expected)})")
    return records


def run_job(job: Job, items: list[Item], *, model_override: str | None = None) -> None:
    if job.agent in AGENTS and process_models()[job.agent] != active_models()[job.agent]:
        raise ValueError("Process annotation profile does not match the active SocialTC run")
    guide_bytes = job.guide.read_bytes()
    guide = parse_guide(guide_bytes.decode("utf-8"), job.version)
    selected = [item for item in items if job.rep == 0 or item.split == "test"]
    if model_override is None:
        job.stamp.unlink(missing_ok=True)
    asyncio.run(annotate(selected, guide, job.agent, rep=job.rep, cell=job.cell, model_override=model_override))
    write_atomic(job.stamp, hashlib.sha256(guide_bytes).hexdigest() + "\n")


def _run_world_job(world: str, job: Job, items: list[Item]) -> None:
    if job.proxy_route == "xing":
        run_job(job, _xing_items(world, job, items), model_override=llm.XING_PROXY_MODEL)
        return
    covered = oracle_coverage(world, job.version, job.agent, job.rep, items)
    if job.agent == "PROXY" and world != "W2":
        run_job(job, covered, model_override=llm.PAID_PROXY_MODEL)
    else:
        run_job(job, covered)


def ratio(numerator: int, denominator: int) -> str:
    if not denominator:
        return "— (0/0)"
    return f"{numerator}/{denominator} ({numerator/denominator:.2%})"


def compare_revision(
    revision: Revision,
    labels: tuple[str, str],
    oracle_items: list[Item],
    references: dict[str, str],
    old: dict[str, dict[str, Annotation]],
    new: dict[str, dict[str, Annotation]],
    repeat: dict[str, dict[str, Annotation]],
    regions: dict[str, set[str]],
    *,
    excluded_feedback: set[str] | None = None,
) -> tuple[list[Outcome], str, dict[str, dict[str, int]]]:
    records = []
    counts = {agent: Counter() for agent in AGENTS}
    changed_items = same_change = 0
    for item in oracle_items:
        item_id = item.id
        ref = references[item_id]
        available = {
            agent: (old[agent][item_id], new[agent][item_id])
            for agent in AGENTS if item_id in new[agent]
        }
        include = excluded_feedback is None or item_id not in excluded_feedback
        if include and len(available) == len(AGENTS):
            changes = [before.label != after.label for before, after in available.values()]
            new_pair = [after for _, after in available.values()]
            changed_items += any(changes)
            same_change += all(changes) and all(a.valid for a in new_pair) and new_pair[0].label == new_pair[1].label
        for agent, (before, after) in available.items():
            kind = outcome(before, after, ref)
            records.append(Outcome(revision.id, agent, item_id, before.label, after.label, ref, kind))
            if not include:
                continue
            stats = counts[agent]
            stats[kind] += 1
            if item_id in regions[agent]:
                stats["region"] += 1
                stats["region_fix"] += kind == "fix"
            else:
                stats["generalization"] += after.valid and after.label in labels and after.label != ref
                stats["retention_harm"] += kind == "regress"
            if agent in repeat and item.split == "test":
                stats["repeat_test"] += 1
                stats["repeat_diff"] += after.label != repeat[agent][item_id].label
    return records, ratio(same_change, changed_items), counts


def load_feedback(path: Path, items: list[Item], worlds: tuple[str, ...]) -> dict[str, set[str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    dev_ids = {item.id for item in items if item.split == "dev"}
    by_world = {}
    for world in worlds:
        ids = manifest[world]["feedback_ids"]
        if not isinstance(ids, list) or any(not isinstance(item_id, str) or item_id not in dev_ids for item_id in ids):
            raise ValueError(f"{world}: feedback_ids must contain only IDs from the frozen dev split")
        by_world[world] = set(ids)
    return by_world


def summarize(
    manifest: dict[str, tuple[tuple[str, str], list[Revision]]],
    all_items: list[Item],
    oracle_items: list[Item],
    *,
    table: bool = True,
) -> None:
    if table and set(manifest) != set(WORLDS):
        raise ValueError("Table 2 requires W1, W2 and W3")
    regions = json.loads((PILOT / "results/regions.json").read_text(encoding="utf-8")) if table else {}
    feedback = load_feedback(PILOT / "results/feedback_used.json", oracle_items, WORLDS) if table else {}
    all_ids = {item.id for item in all_items}
    world_data = {}
    for world, (labels, revisions) in manifest.items():
        raw_regions = regions[f"region_{world[1:]}"] if table else {agent: () for agent in AGENTS}
        if set(raw_regions) != set(AGENTS):
            raise ValueError(f"{world}: incomplete registration region")
        region = {agent: set(raw_regions[agent]) for agent in AGENTS}
        if any(not ids <= all_ids for ids in region.values()):
            raise ValueError(f"{world}: unknown item ID in registration region")
        version = old_version(world)
        guide = guide_path(version).read_bytes()
        if not set(labels) <= set(parse_guide(guide.decode("utf-8"), version).labels):
            raise ValueError(f"{world}: deletion labels do not match the guide labels")
        old = {agent: read_cell(version, agent, 0, all_items, guide) for agent in AGENTS}
        route = "xing" if table and w2_proxy_selection(world, revisions) else "default"
        cells = {
            (job.version, job.agent, job.rep): read_world_job(world, job, oracle_items)
            for job in jobs_for(world, revisions, proxy_route=route) if table or job.agent in AGENTS
        }
        world_data[world] = old, cells, region

    references = {item.id: refs.get(item.id, purpose="oracle_eval") for item in oracle_items}
    lines = [
        "# Table 2｜SocialTC 全量真值",
        "",
        "| 世界 | 修订 | Agent | 区域内修复 | 错误泛化 | 区域外误伤 | 跨 Agent 稳定性 | Test 复跑不一致率 | 净变化 | 无效数 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    outcomes = {}
    for world, (labels, revisions) in manifest.items():
        old, cells, region = world_data[world]
        for revision in revisions:
            new = {agent: cells[revision.id, agent, 0] for agent in AGENTS}
            repeat = {agent: cells[revision.id, agent, 1] for agent in AGENTS if (revision.id, agent, 1) in cells}
            records, stability, counts = compare_revision(
                revision, labels, oracle_items, references, old, new, repeat, region,
                excluded_feedback=feedback.get(world),
            )
            outcomes[revision.id] = records
            if not table:
                continue
            for agent, stats in counts.items():
                repeat_rate = ratio(stats["repeat_diff"], stats["repeat_test"]) if agent in repeat else "—"
                lines.append(
                    f"| {world} | {revision.id} | {agent} | {ratio(stats['region_fix'], stats['region'])} | "
                    f"{stats['generalization']} | {stats['retention_harm']} | {stability} | {repeat_rate} | "
                    f"{stats['fix'] - stats['regress']} | {stats['invalid']} |"
                )
    lines.extend([
        "",
        "W1、W3 的 A 行用 dev+test，B 行用 test。W2 的 A、B 行均用 dev+test。各行排除本世界用于候选生成的 dev 反馈。区域内修复以该范围内的登记样本为分母。",
        "跨 Agent 稳定性用双方共有且发生改判的样本计算。W1、W3 的共同覆盖为 test，W2 为 dev+test。",
        "Test 复跑只报告 W2 的 baseline 和 R-medium。W1、W3 按 D9 取消复跑。",
        "跨 Agent 一致改判要求两者均改变标签，并输出同一个有效标签。无效标注的标签按缺失值计。",
    ])
    materialized = {
        PILOT / "results/outcomes" / f"{revision}.jsonl":
        "".join(json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in records)
        for revision, records in outcomes.items()
    }
    for path, content in materialized.items():
        if path.is_file() and path.read_bytes() != content.encode("utf-8"):
            raise ValueError(f"{path}: existing outcomes differ from the verified source cells")
    for path, content in materialized.items():
        if not path.is_file():
            write_atomic(path, content)
    if table:
        write_atomic(PILOT / "results/table2_oracle.md", "\n".join(lines) + "\n")
        print(f"Wrote Table 2 ({len(AGENTS) * len(outcomes)} rows)")
    for world, (_, revisions) in manifest.items():
        sizes = {agent: len(oracle_coverage(world, revisions[0].id, agent, 0, oracle_items)) for agent in AGENTS}
        print(f"{world}: wrote {len(revisions)} outcome files (A {sizes['A']}, B {sizes['B']} rows per file)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PILOT / "results/revision_manifest.json",
                        help="SocialTC revision manifest (default: results/revision_manifest.json)")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "verify"):
        subparser = commands.add_parser(command)
        subparser.add_argument("--world", choices=WORLDS, required=True)
        subparser.add_argument("--version", required=True)
        subparser.add_argument("--agent", choices=(*AGENTS, "PROXY"), required=True)
        subparser.add_argument("--rep", type=int, choices=(0, 1), required=True)
        subparser.add_argument("--test-only", action="store_true", help="legacy flag for W2 PROXY jobs")
        subparser.add_argument("--proxy-route", choices=("default", "xing"), default="default",
                               help="use the isolated test-only Xing route for W2 PROXY")
        if command == "run":
            subparser.add_argument("--concurrency", type=int, choices=(1, 2, 4, 8, 16, 32, 64))
    commands.add_parser("check").add_argument("--world", choices=WORLDS)
    commands.add_parser("summarize").add_argument("--world", choices=WORLDS)
    queue = commands.add_parser("queue-ab", help="emit A/B run and verification jobs for a ready world")
    queue.add_argument("--world", choices=WORLDS, required=True)
    queue.add_argument("--concurrency", type=int, choices=(4, 8, 16, 32, 64), default=16)
    proxy_queue = commands.add_parser("queue-proxy", help="emit fixed PROXY jobs for seven published revisions")
    proxy_queue.add_argument("--world", choices=WORLDS, required=True)
    proxy_queue.add_argument("--concurrency", type=int, choices=(1, 2, 4, 8, 16), default=1)
    args = parser.parse_args()
    if getattr(args, "test_only", False) and (args.world != "W2" or args.agent != "PROXY" or args.rep != 0):
        parser.error("--test-only applies only to W2 PROXY rep0")
    if getattr(args, "proxy_route", "default") == "xing" and (args.world, args.agent, args.rep) != ("W2", "PROXY", 0):
        parser.error("--proxy-route xing applies only to W2 PROXY rep0")

    worlds = (args.world,) if args.world else WORLDS
    missing = [guide_path(old_version(world)).relative_to(PILOT) for world in worlds
               if not guide_path(old_version(world)).is_file()]
    if missing:
        for path in missing:
            print(f"BLOCKED: missing {path}")
    initial_proxy = (
        args.command in ("run", "verify") and args.agent == "PROXY"
        and args.version == old_version(args.world) and args.rep == 0
    )
    if not initial_proxy and not args.manifest.is_file():
        print(f"BLOCKED: missing the SocialTC revision manifest ({args.manifest})")
        return 2
    if missing:
        return 2

    try:
        all_items = load_items()
        items = [item for item in all_items if item.split in {"dev", "test"}]
        if initial_proxy:
            job = Job(args.version, guide_path(args.version), "PROXY", 0, proxy_route=args.proxy_route)
            if args.command == "run":
                concurrency = oracle_concurrency(args) if args.proxy_route == "xing" else args.concurrency
                if concurrency is not None:
                    os.environ["HAISCOPE_BATCH_CONCURRENCY"] = str(concurrency)
                _run_world_job(args.world, job, items)
            records = read_world_job(args.world, job, items)
            print(f"{job.version} PROXY rep0: {len(records)} rows, "
                  f"{sum(not record.valid for record in records.values())} invalid")
            return 0
        manifest = load_manifest(args.manifest, worlds)
        if args.command in ("queue-ab", "queue-proxy"):
            _, revisions = manifest[args.world]
            publication = json.loads(args.manifest.read_text(encoding="utf-8"))[args.world]
            if any(not row.get("guide_sha256") for row in publication["revisions"]):
                raise ValueError("Dispatch requires all seven published guide SHA-256 values")
            if args.command == "queue-ab":
                expected = active_models()
                if process_models() != expected:
                    raise ValueError("Process annotation profile does not match the active SocialTC run")
            else:
                expected = {"PROXY": (
                    llm.model_identity("PROXY", dataset="socialtc")["model"]
                    if args.world == "W2" else llm.PAID_PROXY_MODEL
                )}
            command = [sys.executable, "-B", "-X", "utf8", "-u", "code/run_oracle.py",
                       "--manifest", str(args.manifest.resolve())]
            jobs = []
            for job in jobs_for(args.world, revisions):
                if job.agent not in expected or (job.agent == "PROXY" and job.version == old_version(args.world)):
                    continue
                flags = ["--world", args.world, "--version", job.version,
                         "--agent", job.agent, "--rep", str(job.rep)]
                coverage = oracle_coverage(args.world, job.version, job.agent, job.rep, items)
                if job.agent == "PROXY" and args.world == "W2":
                    flags.append("--test-only")
                model = expected[job.agent]
                jobs.append({
                    "job_id": f"oracle-{args.world}-{job.version}-{job.agent}-rep{job.rep}",
                    "argv": [*command, "run", *flags, "--concurrency", str(args.concurrency)],
                    "cwd": str(PILOT),
                    "model": model,
                    "concurrency": args.concurrency,
                    "ledger_path": "runs/ledger.jsonl",
                    "expected_path": str(job.path.relative_to(PILOT)),
                    "expected_rows": len(coverage),
                    "verify_argv": [*command, "verify", *flags],
                    "progress": [{"model": model, "scope_prefix": [
                        "annotate", "socialtc", job.version, None, job.rep, "oracle",
                    ]}],
                })
            print(json.dumps(jobs, indent=2))
            return 0
        if args.command == "summarize":
            summarize(manifest, all_items, items, table=args.world is None)
            return 0
        if args.command == "check":
            for world, (_, revisions) in manifest.items():
                route = "xing" if w2_proxy_selection(world, revisions) else "default"
                for job in jobs_for(world, revisions, proxy_route=route):
                    print(f"{world} {job.version} {job.agent} rep{job.rep}: {len(read_world_job(world, job, items))} rows")
            return 0
        _, revisions = manifest[args.world]
        jobs = [job for job in jobs_for(args.world, revisions, proxy_route=args.proxy_route)
                if (job.version, job.agent, job.rep) == (args.version, args.agent, args.rep)]
        if len(jobs) != 1:
            raise ValueError("Selected cell is outside the Task 12 grid")
        job = jobs[0]
        if args.command == "run":
            concurrency = oracle_concurrency(args)
            if concurrency is not None:
                os.environ["HAISCOPE_BATCH_CONCURRENCY"] = str(concurrency)
            _run_world_job(args.world, job, items)
        records = read_world_job(args.world, job, items)
        print(f"{job.version} {job.agent} rep{job.rep}: {len(records)} rows, "
              f"{sum(not r.valid for r in records.values())} invalid")
        return 0
    except llm.XingProxyUnavailableError as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, TypeError, llm.ProjectBudgetError) as error:
        print(f"BLOCKED: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
