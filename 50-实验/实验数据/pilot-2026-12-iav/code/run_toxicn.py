"""Schedule and verify the ToxiCN baseline and generate its execution checklist."""

import argparse
import asyncio
import json
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

from hai import llm, refs
from hai.annotate import annotate
from hai.guide import parse_guide
from hai.schemas import Guide, Item


ROOT = Path(__file__).resolve().parents[1]
AGENTS = ("A", "B")
REPS = (0, 1)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def load_items() -> list[Item]:
    rows = read_jsonl(ROOT / "data" / "toxicn.jsonl")
    items = [Item(row["id"], row["dataset"], row["text"], row["split"], tuple(row["votes"])) for row in rows]
    counts = Counter(item.split for item in items)
    if counts != {"seed": 60, "dev": 170, "test": 170}:
        raise ValueError(f"Unexpected ToxiCN split counts: {dict(counts)}")
    if len({item.id for item in items}) != len(items) or any(item.dataset != "toxicn" for item in items):
        raise ValueError("ToxiCN data contains duplicate IDs or a foreign dataset")
    return items


def load_guide() -> Guide:
    return parse_guide((ROOT / "guides" / "T" / "G.md").read_text(encoding="utf-8"), "G")


def baseline_items(items: list[Item], rep: int) -> list[Item]:
    return items if rep == 0 else [item for item in items if item.split == "test"]


def baseline_path(agent: str, rep: int) -> Path:
    return llm.RUNS_DIR / "ann" / "toxicn" / "G" / agent / f"rep{rep}-base.jsonl"


def completed_baseline(items: list[Item], agent: str, rep: int) -> dict[str, dict]:
    path = baseline_path(agent, rep)
    expected = {item.id for item in items}
    rows = read_jsonl(path) if path.exists() else []
    completed = {}
    for row in rows:
        item_id = row["item_id"]
        identity = (row["agent"], row["version_id"], row["rep"], row["cell"])
        if item_id not in expected or item_id in completed or identity != (agent, "G", rep, "base"):
            raise ValueError(f"Unexpected baseline record {item_id} in {path}")
        if not isinstance(row["valid"], bool) or not row["request_hash"]:
            raise ValueError(f"Missing baseline evidence for {item_id} in {path}")
        completed[item_id] = row
    return completed


def verify_unit(items: list[Item], agent: str, rep: int) -> None:
    rows = completed_baseline(items, agent, rep)
    if len(rows) != len(items):
        raise ValueError(f"ToxiCN {agent} rep{rep}: {len(rows)}/{len(items)} records")
    invalid = sum(not row["valid"] for row in rows.values())
    print(f"ToxiCN {agent} rep{rep}: {len(rows)} records, {invalid} invalid")


async def run_baseline(items: list[Item], agent: str, rep: int) -> None:
    completed = completed_baseline(items, agent, rep)
    pending = [item for item in items if item.id not in completed]
    if pending:
        await annotate(pending, load_guide(), agent, rep=rep, cell="base")
    verify_unit(items, agent, rep)


def write_queue(items: list[Item]) -> None:
    entrypoint = ["python", "-B", "code/run_toxicn.py"]
    for rep in REPS:
        for agent in AGENTS:
            flags = ["--agent", agent, "--rep", str(rep)]
            key = f"toxicn-G-{agent}-rep{rep}-base"
            job = {
                "job_id": key,
                "argv": [*entrypoint, "baseline", *flags],
                "cwd": str(ROOT),
                "agent": agent,
                "model": llm.MODELS[agent],
                "concurrency": 16,
                "expected_path": baseline_path(agent, rep).relative_to(ROOT).as_posix(),
                "expected_rows": len(baseline_items(items, rep)),
                "verify_argv": [*entrypoint, "verify-baseline", *flags],
                "ledger_path": "runs/ledger.jsonl",
            }
            path = llm.RUNS_DIR / "queue" / f"{key}.json"
            write_text(path, json.dumps(job, ensure_ascii=False, indent=2) + "\n")
            print(f"{path.relative_to(ROOT).as_posix()}: {job['expected_rows']} records")


def index_t_rows(rows: list[dict], path: Path) -> dict[tuple[str, str], dict]:
    indexed = {}
    for row in rows:
        if row["world"] != "T":
            continue
        source = row["source"]
        key = (source, row["group_id"])
        if source not in {"seed", "eval"} or key in indexed:
            raise ValueError(f"Unexpected T group {key} in {path}")
        indexed[key] = row
    return indexed


def group_number(group: dict) -> list[str | int]:
    return [int(part) if part.isdigit() else part for part in re.split(r"([0-9]+)", group["group_id"])]


def selected_groups(items: dict[str, Item], groups_path: Path, triage_path: Path) -> list[dict]:
    groups = index_t_rows(read_jsonl(groups_path), groups_path)
    triage = index_t_rows(read_jsonl(triage_path), triage_path)
    if groups.keys() != triage.keys():
        missing = sorted(groups.keys() - triage.keys())
        extra = sorted(triage.keys() - groups.keys())
        raise ValueError(f"T group/triage mismatch: missing={missing}, extra={extra}")
    selected = []
    for key, group in groups.items():
        source, group_id = key
        item_ids = group["item_ids"]
        split = "seed" if source == "seed" else "dev"
        if (not item_ids or len(set(item_ids)) != len(item_ids)
                or any(item_id not in items or items[item_id].split != split for item_id in item_ids)):
            raise ValueError(f"T group {group_id} has invalid {source} membership")
        decision = triage[key]["decision"]
        if source == "seed" and decision in {"execution", "mixed"}:
            selected.append({**group, "decision": decision})
    print(f"T cross-check: {len(groups)} groups, {len(triage)} triage rows")
    return sorted(selected, key=group_number)


async def generate_config(items: list[Item], groups_path: Path, triage_path: Path) -> None:
    by_id = {item.id: item for item in items}
    groups = selected_groups(by_id, groups_path, triage_path)
    counts = Counter(group["decision"] for group in groups)
    print(f"T seed groups eligible for checklist: {len(groups)}")
    print(f"T seed execution={counts['execution']}, mixed={counts['mixed']}, both_empty={not groups}")
    if not groups:
        return

    from hai.prompts import execution_checklist_prompt

    guide = (ROOT / "guides" / "T" / "G.md").read_text(encoding="utf-8")
    baseline = {agent: completed_baseline(items, agent, 0) for agent in AGENTS}
    for agent, records in baseline.items():
        if len(records) != len(items):
            raise ValueError(f"ToxiCN {agent} rep0: {len(records)}/{len(items)} records")

    evidence = []
    checklists = []
    for group in groups:
        examples = []
        for item_id in group["item_ids"]:
            examples.append({
                "item_id": item_id,
                "text": by_id[item_id].text,
                "reference": refs.get(item_id, "seed"),
                "annotations": {agent: baseline[agent][item_id] for agent in AGENTS},
            })
        context = json.dumps({"guide": guide, "group": group, "examples": examples}, ensure_ascii=False, indent=2)
        system, user = execution_checklist_prompt(context)
        scope = ["toxicn-exec-config", "v1.1", group["group_id"]]
        attempt_hashes = []
        for attempt_scope in (scope, [*scope, "retry"]):
            response = await llm.chat(
                llm.MODELS["STRONG"], system, user, json_mode=False,
                cache_scope=json.dumps(attempt_scope),
            )
            attempt_hashes.append(response["request_hash"])
            checklist = response["text"].strip()
            valid = 0 < len(checklist) <= 150
            if valid:
                break
        evidence.append({
            "group_id": group["group_id"], "world": "T", "source": "seed",
            "decision": group["decision"], "request_hash": response["request_hash"],
            "valid": valid, "length": len(checklist), "attempt_hashes": attempt_hashes,
        })
        checklists.append(checklist)

    evidence_path = llm.RUNS_DIR / "exec_config" / "T.jsonl"
    write_text(evidence_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in evidence))
    invalid = [row["group_id"] for row in evidence if not row["valid"]]
    if invalid:
        raise ValueError(f"Invalid checklist length in groups {invalid}; see {evidence_path}")
    path = ROOT / "deliver" / "T" / "exec_config_v1.1.txt"
    write_text(path, "\n\n".join(checklists) + "\n")
    print(f"{path.relative_to(ROOT).as_posix()}: {len(checklists)} checklists")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("queue")
    run = commands.add_parser("baseline")
    run.add_argument("--agent", required=True, choices=AGENTS)
    run.add_argument("--rep", required=True, type=int, choices=REPS)
    verify = commands.add_parser("verify-baseline")
    verify.add_argument("--agent", choices=AGENTS)
    verify.add_argument("--rep", type=int, choices=REPS)
    config = commands.add_parser("config")
    config.add_argument("--groups", type=Path, default=ROOT / "results" / "groups.jsonl")
    config.add_argument("--triage", type=Path, default=llm.RUNS_DIR / "triage" / "T.jsonl")
    config.add_argument("--check-inputs", action="store_true")
    args = parser.parse_args()

    items = load_items()
    if args.command == "queue":
        write_queue(items)
    elif args.command == "baseline":
        asyncio.run(run_baseline(baseline_items(items, args.rep), args.agent, args.rep))
    elif args.command == "verify-baseline":
        agents = AGENTS if args.agent is None else (args.agent,)
        reps = REPS if args.rep is None else (args.rep,)
        for rep in reps:
            for agent in agents:
                verify_unit(baseline_items(items, rep), agent, rep)
    elif args.check_inputs:
        groups = selected_groups({item.id: item for item in items}, args.groups, args.triage)
        counts = Counter(group["decision"] for group in groups)
        print(f"T seed execution={counts['execution']}, mixed={counts['mixed']}, both_empty={not groups}")
    else:
        asyncio.run(generate_config(items, args.groups, args.triage))


if __name__ == "__main__":
    main()
