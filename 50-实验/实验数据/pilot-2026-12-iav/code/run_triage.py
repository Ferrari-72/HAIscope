"""Run and verify Task 7 triage and recompute its tables from run evidence."""

import argparse
import asyncio
from collections import Counter, defaultdict
from copy import deepcopy
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from hai import llm, prompts, refs
from hai.annotate import annotate, parse
from hai.candidates import _check_json_strings, _checked_template, verified_deletion
from hai.guide import apply_edit, parse_guide, render
from hai.module1 import (
    _choice, _index, _triage_request, _truth_vote,
    decide, group_truth_pairs, group_truth_rules,
)
from hai.rules import neighbors
from hai.schemas import Annotation, Edit, Group, RuleEntry
import run_base_grid
import run_groups
import run_toxicn


ROOT = run_groups.ROOT
WORLDS = run_groups.WORLDS
AGENTS = run_groups.AGENTS
SOURCES = run_groups.SOURCES
CELLS = ("base", "AA", "L", "N", "R")
TYPES = ("execution", "gap", "mixed", "unresolved", "other", None)
OUTPUT = ROOT / "runs" / "triage"
RESULTS = ROOT / "results"
OPS = ("add_exclusion", "add_priority", "refine_condition", "add_example")
GEN_FIELDS = re.compile(r"\{(reason_clause|guide|examples)\}")


def _path(world):
    return OUTPUT / f"{world}.jsonl"


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _json(value):
    return json.dumps(value, ensure_ascii=False, indent=2)


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _rules(path, labels):
    rows = [RuleEntry(**row) for row in _read_json(path)]
    if not rows or any(row.category not in labels for row in rows):
        raise ValueError(f"Invalid rule table: {path}")
    return rows


def _group_inputs(world):
    check = run_groups._verify(world)
    items, guide, base, inputs = run_groups.load_inputs(world)
    if inputs != check["inputs"]:
        raise ValueError(f"{world}: baseline changed since group verification")
    by_id = {item.id: item for item in items}
    groups = []
    for row in run_toxicn.read_jsonl(run_groups.RESULT_PATH):
        if row["world"] != world:
            continue
        fields = dict(row)
        source = fields.pop("source")
        fields["item_ids"] = tuple(fields["item_ids"])
        group = Group(**fields)
        if not group.item_ids or any(by_id[item_id].split != SOURCES[source] for item_id in group.item_ids):
            raise ValueError(f"Invalid group membership for {group.group_id}")
        groups.append((source, group))
    return check, items, by_id, guide, base, groups


def _rep1(items, guide, world):
    dataset = items[0].dataset
    result = {}
    models = run_base_grid.active_models() if world != "T" else {}
    ledger = None
    for agent in AGENTS:
        path = llm.RUNS_DIR / "ann" / dataset / guide.version_id / agent / "rep1-base.jsonl"
        if not path.exists():
            result[agent] = {}
            continue
        if world != "T":
            guide_path = run_base_grid.guide_path(guide.version_id)
            stamp = path.with_suffix(".guide.sha256")
            if not stamp.exists() or stamp.read_text(encoding="ascii").strip() != _digest(guide_path):
                raise ValueError(f"Unverified rep1 guide for {world}/{agent}")
            if ledger is None:
                ledger = run_base_grid.ledger_by_hash()
        found = {}
        eligible = {item.id for item in items}
        for row in run_toxicn.read_jsonl(path):
            ann = Annotation(**row)
            if (
                (ann.item_id not in eligible or ann.item_id in found)
                or (ann.version_id, ann.agent, ann.rep, ann.cell) != (guide.version_id, agent, 1, "base")
                or type(ann.valid) is not bool
                or (ann.valid and ann.label not in guide.labels)
                or (not ann.valid and ann.label is not None)
                or not run_groups._raw_path(ann.request_hash).is_file()
            ):
                raise ValueError(f"Invalid rep1 row for {world}/{agent}/{ann.item_id}")
            if ledger is not None:
                run_base_grid.verify_model(ann, models[agent], ledger)
            found[ann.item_id] = ann
        result[agent] = found
    return result


def _deletion_inputs(world, items):
    guide_path = run_base_grid.guide_path("G")
    data = guide_path.read_bytes()
    original = parse_guide(data.decode("utf-8"), "G")
    baseline = {
        agent: list(run_base_grid.read_cell("G", agent, 0, items, data).values())
        for agent in AGENTS
    }
    path = RESULTS / "regions.json"
    regions = _read_json(path)[f"region_{world[1:]}"]
    return original, {agent: set(regions[agent]) for agent in AGENTS}, baseline


def _local_titles(guide, rules, annotation):
    related = neighbors(rules, {annotation.label}) if annotation.valid else set()
    headings = {section.title for section in guide.sections if section.level}
    return sorted({entry.source_title for entry in rules
                   if entry.category in related and entry.source_title in headings})


def _parse_medium(group, guide, payload):
    medium = payload["medium"]
    if not isinstance(medium, dict) or medium.keys() != {
        "target_title", "op", "text", "applies_when", "excludes",
    }:
        raise ValueError("Invalid medium object")
    for field, limit in {"text": 150, "applies_when": 60, "excludes": 60}.items():
        value = medium[field]
        if not isinstance(value, str) or len(value) > limit or (field != "excludes" and not value.strip()):
            raise ValueError(f"Invalid medium field {field}")
    if medium["op"] not in OPS or not isinstance(medium["target_title"], str):
        raise ValueError("Invalid edit operation or target")
    edit = Edit(edit_id=f"{group.group_id}-R", origin="medium", **medium)
    return edit, apply_edit(guide, edit, f"{guide.version_id}-{group.group_id}-R")


async def _revised_arm(group, selected, guide, references, *, r_deletion=None):
    examples = [{"text": item.text, "label": references[item.id]} for item in selected]
    guide_text = render(guide)
    fields = {"guide": guide_text, "reason_clause": "", "examples": _json(examples)}
    if r_deletion is None:
        prompt = GEN_FIELDS.sub(lambda match: fields[match[1]], prompts.GEN_PROMPT)
    else:
        exact, leakage, verified_guide = r_deletion
        _check_json_strings(examples, leakage, exact)
        prompt = _checked_template(prompts.GEN_PROMPT, fields, guide_text, leakage, exact, verified_guide)

    def parse_edit(payload):
        if r_deletion is not None:
            _check_json_strings(payload, leakage, exact)
        return _parse_medium(group, guide, payload)

    result, audit = await _triage_request(
        group, "R_edit", prompt, parse_edit, max_tokens=900,
    )
    if result is None:
        return None, audit
    edit, revised = result
    audit.update(edit=asdict(edit), version_id=revised.version_id)
    return revised, audit


async def _reason_only(group, guide, selected, base):
    examples = [{
            "text": item.text,
            "annotations": {agent: {"label": base[item.id][agent].label, "reason": base[item.id][agent].reason}
                            for agent in AGENTS},
        } for item in selected]
    context = {"guide": render(guide), "examples": _json(examples)}
    user = re.sub(r"\{(guide|examples)\}", lambda match: context[match[1]], prompts.REASON_ONLY_PROMPT)
    return await _triage_request(
        group, "reason_only", user,
        lambda payload: _choice(payload, "type", ("gap", "execution")),
    )


def _metrics(pairs):
    correct = {cell: sum(bool(row["arms"][cell]["valid"]) and row["arms"][cell]["label"] == row["reference"]
                         for row in pairs) for cell in CELLS}
    invalid = {cell: sum(not row["arms"][cell]["valid"] for row in pairs) for cell in CELLS}
    rates = {cell: correct[cell] / len(pairs) for cell in CELLS}
    return correct, invalid, rates


async def _arm_for_agent(group, guide, revised, selected, agent, base, rep1, rules):
    records = {}
    local_batches = defaultdict(list)
    missing_aa = []
    for item in selected:
        initial = base[item.id][agent]
        titles = _local_titles(guide, rules, initial)
        local_batches[tuple(titles)].append(item)
        records[item.id] = {"base": asdict(initial), "local_titles": titles}
        if item.id in rep1:
            records[item.id]["AA"] = asdict(rep1[item.id])
        else:
            missing_aa.append(item)

    def include(cell, annotations):
        for annotation in annotations:
            records[annotation.item_id][cell] = asdict(annotation)

    include("AA", await annotate(missing_aa, guide, agent, rep=1, cell="AA"))
    for titles, batch in local_batches.items():
        # Some base responses have no usable label or matching heading.
        hint = prompts.L_HINT.format(titles="".join(f"「{title}」" for title in titles)) if titles else ""
        include("L", await annotate(batch, guide, agent, cell="L", hint=hint))
    include("N", await annotate(selected, guide, agent, cell="N", hint=prompts.N_HINT))
    if revised is not None:
        include("R", await annotate(selected, revised, agent, cell="R"))
    else:
        for record in records.values():
            record["R"] = {"label": None, "valid": False, "request_hash": None}
    return records


async def _run_group(source, group, guide, by_id, base, rep1, rules, *, r_deletion=None):
    selected = [by_id[item_id] for item_id in group.item_ids]
    purpose = "seed" if source == "seed" else "group_eval"
    references = {item.id: refs.get(item.id, purpose) for item in selected}
    revised, revision = await _revised_arm(group, selected, guide, references, r_deletion=r_deletion)
    by_agent = dict(zip(AGENTS, await asyncio.gather(*(
        _arm_for_agent(group, guide, revised, selected, agent, base, rep1[agent], rules)
        for agent in AGENTS
    )), strict=True))
    pairs = []
    for item in selected:
        for agent in AGENTS:
            record = by_agent[agent][item.id]
            pairs.append({"item_id": item.id, "agent": agent, "reference": references[item.id],
                          "local_titles": record["local_titles"],
                          "arms": {cell: record[cell] for cell in CELLS}})
    correct, invalid, rates = _metrics(pairs)
    decision = decide(rates)
    reason, audit = await _reason_only(group, guide, selected, base)
    return {
        "group_id": group.group_id, "world": group.world, "source": source, "item_ids": group.item_ids,
        "reference_purpose": purpose, "pairs": pairs, "correct": correct, "invalid": invalid, "rates": rates,
        "decision": decision, "decision_valid": True, "R_edit": revision,
        "reason_only": reason, "reason_only_request": audit,
    }


async def _add_truth(row, group, oracle, original, base, by_id, deletion):
    audit = {}
    row["oracle_truth"] = await group_truth_rules(group, oracle, original, base, items=by_id, audit=audit)
    row["oracle_evidence"] = audit
    if deletion is not None:
        regions, baseline = deletion
        votes = group_truth_pairs(group, regions, baseline)
        row["deletion_votes"] = [{"item_id": item_id, "agent": agent, "vote": vote}
                                 for (item_id, agent), vote in votes.items()]
        row["deletion_truth"] = _truth_vote(list(votes.values()))


def _counts(groups, rep1):
    group_items = sum(len(group.item_ids) for _, group in groups)
    aa = sum(item_id not in rep1[agent] for _, group in groups for item_id in group.item_ids for agent in AGENTS)
    pairs = group_items * len(AGENTS)
    return {"groups": len(groups), "items": group_items, "pairs": pairs,
            "AA_missing": aa, "first_attempt_upper_bound": aa + 4 * pairs + 2 * len(groups)}


def _json_digest(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


async def _checkpoint_group(binding, phase, group_id, produce, validate):
    # Pin every input and keep incompatible attempts separately for inspection.
    path = OUTPUT / "checkpoints" / binding["world"] / _json_digest(binding) / phase / f"{group_id}.json"
    if path.exists():
        checkpoint = _read_json(path)
        row = checkpoint["row"]
        if checkpoint["binding"] != binding or checkpoint["row_sha256"] != _json_digest(row):
            raise ValueError(f"Invalid triage checkpoint: {path}")
        validate(row)
        print(f"{group_id}: reused {phase} checkpoint", flush=True)
        return row
    row = await produce()
    validate(row)
    checkpoint = {"binding": binding, "row_sha256": _json_digest(row), "row": row}
    run_base_grid.write_atomic(path, _json(checkpoint) + "\n")
    print(f"{group_id}: saved {phase} checkpoint", flush=True)
    return row


async def _run(world, *, count_only=False):
    models = run_base_grid.active_models() if world != "T" else {}
    if models and not count_only and run_base_grid.process_models() != models:
        raise ValueError("Process annotation profile does not match the active SocialTC run")
    check, items, by_id, guide, baseline, groups = _group_inputs(world)
    r_deletion = None
    if groups and world != "T":
        exact, leakage, _, verified_guide = verified_deletion(ROOT, world)
        if render(guide) != verified_guide:
            raise ValueError(f"{world}: triage guide differs from the verified deletion")
        r_deletion = exact, leakage, verified_guide
    rep1 = _rep1(items, guide, world) if groups else {agent: {} for agent in AGENTS}
    counts = _counts(groups, rep1)
    print(f"{world}: {counts}, with at most {2 * counts['first_attempt_upper_bound']} requests including parse retries")
    if count_only:
        return
    original, deletion = guide, None
    rules_path = ROOT / "guides" / world / "rules.json"
    oracle_path = RESULTS / "oracle_rules" / f"{world}.json"
    extras = {}
    if groups and world != "T":
        original, regions, original_base = _deletion_inputs(world, items)
        deletion = regions, original_base
        paths = [RESULTS / "regions.json", run_base_grid.guide_path("G")]
        for agent in AGENTS:
            original_path = run_base_grid.cell_path("G", agent, 0)
            paths.extend((original_path, original_path.with_suffix(".guide.sha256")))
            if rep1[agent]:
                repeat_path = run_base_grid.cell_path(guide.version_id, agent, 1)
                paths.extend((repeat_path, repeat_path.with_suffix(".guide.sha256")))
        extras = {path.relative_to(ROOT).as_posix(): _digest(path) for path in paths}
    if models and run_base_grid.profile_path().is_file():
        profile = run_base_grid.profile_path()
        extras[profile.relative_to(ROOT).as_posix()] = _digest(profile)
    if models and groups:
        for path in (refs.REFS_PATH, Path(prompts.__file__)):
            extras[path.relative_to(ROOT).as_posix()] = _digest(path)
    binding = {
        "world": world, "groups_sha256": check["groups_sha256"], "inputs": {**check["inputs"], **extras},
        "models": models, "strong": llm.MODELS["STRONG"], "schema": 1,
    }
    rules = _rules(rules_path, guide.labels) if groups else []
    base = _index(baseline)
    pending = []
    for source, group in groups:
        produce = partial(_run_group, source, group, guide, by_id, base, rep1, rules, r_deletion=r_deletion)
        if models:
            validate = partial(_verify_checkpoint_decision, world, source, group, guide.labels, models)
            pending.append(await _checkpoint_group(binding, "decision", group.group_id, produce, validate))
        else:
            pending.append(await produce())

    # Oracle data is part of evaluation only. Decisions have all been calculated above.
    oracle = _rules(oracle_path, original.labels) if groups else []
    if groups:
        extras[oracle_path.relative_to(ROOT).as_posix()] = _digest(oracle_path)
    complete = []
    for row, (_, group) in zip(pending, groups, strict=True):
        if models:
            async def evaluate():
                evaluated = dict(row)
                await _add_truth(evaluated, group, oracle, original, baseline, by_id, deletion)
                return {field: evaluated[field] for field in _TRUTH_FIELDS}

            def validate(evidence):
                if evidence.keys() != set(_TRUTH_FIELDS):
                    raise ValueError(f"Invalid truth checkpoint for {group.group_id}")
                _verify_truth({**row, **evidence}, world)

            truth_binding = {**binding, "oracle_sha256": extras[oracle_path.relative_to(ROOT).as_posix()],
                             "decision_sha256": _json_digest(row)}
            evidence = await _checkpoint_group(truth_binding, "truth", group.group_id, evaluate, validate)
            complete.append({**row, **evidence})
        else:
            await _add_truth(row, group, oracle, original, baseline, by_id, deletion)
            complete.append(row)
    if models and (
        run_base_grid.active_models() != models or run_groups._verify(world)["groups_sha256"] != check["groups_sha256"]
        or any(_digest(ROOT / relative) != digest for relative, digest in {**check["inputs"], **extras}.items())
    ):
        raise ValueError(f"{world}: triage inputs changed during the run")
    run_base_grid.write_atomic(_path(world), "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in complete))
    audit = {
        "world": world, "complete": True, "groups_sha256": check["groups_sha256"],
        "inputs": {**check["inputs"], **extras}, "counts": counts,
        "run_sha256": _digest(_path(world)),
    }
    if models:
        audit["annotation_models"] = models
    run_base_grid.write_atomic(_path(world).with_suffix(".complete.json"), _json(audit) + "\n")
    _verify(world)


def _evidence_hashes(row):
    for pair in row["pairs"]:
        for record in pair["arms"].values():
            if record["request_hash"] is not None:
                yield record["request_hash"]
    yield from row["R_edit"]["request_hashes"]
    yield from row["reason_only_request"]["request_hashes"]


def _oracle_hashes(row):
    for record in row["oracle_evidence"]["pairs"]:
        yield from record["request_hashes"]


def _verify_w_arms(row, labels, models, ledger):
    initial = f"G-{row['world'][1:]}"
    revision = row["R_edit"]
    for pair in row["pairs"]:
        agent = pair["agent"]
        item_id = pair["item_id"]
        for arm in CELLS:
            record = pair["arms"][arm]
            if arm == "R" and not revision["valid"]:
                if record != {"label": None, "valid": False, "request_hash": None}:
                    raise ValueError(f"{item_id}/{agent}: unexpected R annotation without an edit")
                continue
            version = f"{initial}-{row['group_id']}-R" if arm == "R" else initial
            cell = record["cell"]
            if arm == "AA" and cell not in ("base", "AA"):
                raise ValueError(f"{item_id}/{agent}: unexpected AA cell")
            expected_cell = cell if arm == "AA" else arm
            rep = int(arm == "AA")
            annotation = Annotation(**record)
            if (annotation.item_id, annotation.agent, annotation.version_id, annotation.rep, cell) != (
                item_id, agent, version, rep, expected_cell,
            ):
                raise ValueError(f"{item_id}/{agent}: unexpected annotation identity for {arm}")
            run_base_grid.verify_model(annotation, models[agent], ledger)
            raw = _read_json(run_groups._raw_path(annotation.request_hash))
            choice = (raw.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            if parse(text, labels) != (annotation.label, annotation.rule, annotation.reason, annotation.valid):
                raise ValueError(f"{item_id}/{agent}: {arm} annotation differs from its raw response")


_TRUTH_FIELDS = ("oracle_truth", "oracle_evidence", "deletion_truth", "deletion_votes")


def _verify_decision(row):
    key = row["source"], row["group_id"]
    pairs = [(pair["item_id"], pair["agent"]) for pair in row["pairs"]]
    if pairs != [(item_id, agent) for item_id in row["item_ids"] for agent in AGENTS]:
        raise ValueError(f"Unexpected pair coverage for {key}")
    correct, invalid, rates = _metrics(row["pairs"])
    if (correct, invalid, rates) != (row["correct"], row["invalid"], row["rates"]):
        raise ValueError(f"Unexpected arm rates for {key}")
    if row["decision"] != decide(rates) or row["decision_valid"] is not True:
        raise ValueError(f"Unexpected decision for {key}")
    if any(not run_groups._raw_path(digest).is_file() for digest in _evidence_hashes(row)):
        raise ValueError(f"Missing raw response for {key}")


def _verify_checkpoint_decision(world, source, group, labels, models, row):
    if (row["world"], row["source"], row["group_id"], tuple(row["item_ids"])) != (
        world, source, group.group_id, group.item_ids,
    ) or set(row).intersection(_TRUTH_FIELDS):
        raise ValueError(f"Invalid decision checkpoint for {group.group_id}")
    _verify_decision(row)
    _verify_w_arms(row, labels, models, run_base_grid.ledger_by_hash())


def _verify_truth(row, world):
    pairs = {(pair["item_id"], pair["agent"]) for pair in row["pairs"]}
    truth_fields = {"oracle_truth": row["oracle_evidence"]["pairs"]}
    if world != "T":
        truth_fields["deletion_truth"] = row["deletion_votes"]
    for field, evidence in truth_fields.items():
        if (pairs != {(pair["item_id"], pair["agent"]) for pair in evidence}
                or len(pairs) != len(evidence)
                or _truth_vote([pair["vote"] for pair in evidence]) != row[field]):
            raise ValueError(f"Unexpected {field} for {row['group_id']}")
    if any(not run_groups._raw_path(digest).is_file() for digest in _oracle_hashes(row)):
        raise ValueError(f"Missing raw oracle response for {row['group_id']}")


def _verify(world, *, path=None, audit_path=None):
    path = _path(world) if path is None else path
    audit = _read_json(path.with_suffix(".complete.json") if audit_path is None else audit_path)
    check = run_groups._verify(world)
    if (not audit["complete"] or audit["world"] != world or audit["groups_sha256"] != check["groups_sha256"]
            or _digest(path) != audit["run_sha256"]):
        raise ValueError(f"{world}: group evidence or triage rows changed")
    for relative, digest in audit["inputs"].items():
        if _digest(ROOT / relative) != digest:
            raise ValueError(f"Input changed: {relative}")
    rows = run_toxicn.read_jsonl(path)
    models = run_base_grid.active_models() if world != "T" else {}
    if models:
        if audit.get("annotation_models") != models:
            raise ValueError(f"{world}: triage annotation models differ from the active SocialTC run")
        guide_path = run_base_grid.guide_path(f"G-{world[1:]}")
        labels = parse_guide(guide_path.read_text(encoding="utf-8"), f"G-{world[1:]}").labels
        ledger = run_base_grid.ledger_by_hash() if rows else {}
    expected = {
        (row["source"], row["group_id"]): row["item_ids"]
        for row in run_toxicn.read_jsonl(run_groups.RESULT_PATH) if row["world"] == world
    }
    observed = {}
    for row in rows:
        key = row["source"], row["group_id"]
        if row["world"] != world or key in observed:
            raise ValueError(f"Unexpected triage row {key}")
        observed[key] = row["item_ids"]
        _verify_decision(row)
        if models:
            _verify_w_arms(row, labels, models, ledger)
        _verify_truth(row, world)
    if observed != expected or len(rows) != audit["counts"]["groups"]:
        raise ValueError(f"{world}: triage and groups differ")
    sources = {source: sum(row["source"] == source for row in rows) for source in SOURCES}
    print(f"{world}: complete, {len(rows)} rows, {sources}, {path.relative_to(ROOT).as_posix()}")
    if world == "T":
        for source in SOURCES:
            decisions = Counter(_name(row["decision"]) for row in rows if row["source"] == source)
            print(f"{world} {source} decisions: {dict(decisions)}")
    return rows


async def _rerun_R(row, group, guide, by_id):
    selected = [by_id[item_id] for item_id in group.item_ids]
    purpose = "seed" if row["source"] == "seed" else "group_eval"
    references = {item.id: refs.get(item.id, purpose) for item in selected}
    if purpose != row["reference_purpose"] or any(
        pair["reference"] != references[pair["item_id"]] for pair in row["pairs"]
    ):
        raise ValueError(f"Reference changed for {group.group_id}")
    revised, revision = await _revised_arm(group, selected, guide, references)
    records = {}
    if revised is not None:
        results = await asyncio.gather(*(annotate(selected, revised, agent, cell="R") for agent in AGENTS))
        records = {(ann.item_id, ann.agent): asdict(ann) for batch in results for ann in batch}
    updated = deepcopy(row)
    updated["R_edit"] = revision
    for pair in updated["pairs"]:
        pair["arms"]["R"] = (
            records[pair["item_id"], pair["agent"]] if revised is not None
            else {"label": None, "valid": False, "request_hash": None}
        )
    correct, invalid, rates = _metrics(updated["pairs"])
    updated.update(correct=correct, invalid=invalid, rates=rates, decision=decide(rates), decision_valid=True)
    return updated


def _backup_once(path, backup):
    original = path.read_bytes()
    try:
        with backup.open("xb") as output:
            output.write(original)
    except FileExistsError:
        pass
    if original != backup.read_bytes():
        raise ValueError(f"Backup differs from its original: {backup}")


async def _rerun_t_d2():
    world = "T"
    path = _path(world)
    checkpoint = path.with_suffix(".complete.json")
    old_path = path.with_suffix(".jsonl.pre-d2")
    old_checkpoint = checkpoint.with_suffix(".json.pre-d2")
    staged_path = path.with_suffix(".d2-stage.jsonl")
    staged_checkpoint = staged_path.with_suffix(".complete.json")
    audit = _read_json(checkpoint)
    if "d2_source_sha256" in audit:
        _verify(world)
        return

    # If publication was interrupted between the two atomic writes, resume from
    # the already verified candidate and its untouched source backup.
    publishing = staged_checkpoint.exists() and _digest(path) == _read_json(staged_checkpoint)["run_sha256"]
    if publishing:
        _verify(world, path=old_path, audit_path=old_checkpoint)
        _verify(world, path=staged_path, audit_path=staged_checkpoint)
        run_base_grid.write_atomic(checkpoint, staged_checkpoint.read_text(encoding="utf-8"))
        _verify(world)
        return

    original = _verify(world)
    _backup_once(path, old_path)
    _backup_once(checkpoint, old_checkpoint)
    _, _, by_id, guide, _, groups = _group_inputs(world)
    by_key = {(source, group.group_id): group for source, group in groups}
    source_sha = audit["run_sha256"]
    requested = []
    for row in original:
        key = row["source"], row["group_id"]
        group = by_key[key]
        if row["R_edit"]["valid"]:
            requested.append(row)
            continue
        progress = OUTPUT / "d2" / source_sha / f"{group.group_id}.json"
        if progress.exists():
            updated = _read_json(progress)
        else:
            updated = await _rerun_R(row, group, guide, by_id)
            run_base_grid.write_atomic(progress, _json(updated) + "\n")
        requested.append(updated)

    rows = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in requested)
    run_base_grid.write_atomic(staged_path, rows)
    staged = {**audit, "d2_source_sha256": source_sha, "run_sha256": _digest(staged_path)}
    run_base_grid.write_atomic(staged_checkpoint, _json(staged) + "\n")
    _verify(world, path=staged_path, audit_path=staged_checkpoint)
    if _digest(path) != source_sha or checkpoint.read_bytes() != old_checkpoint.read_bytes():
        raise ValueError("T evidence changed during D2 rerun")
    run_base_grid.write_atomic(path, rows)
    run_base_grid.write_atomic(checkpoint, _json(staged) + "\n")
    _verify(world)


def _name(label):
    return label if label is not None else "invalid"


def _ratio(number, total):
    return f"{number}/{total} ({number / total:.1%})" if total else "0/0（无样本）"


def _sample_truths(row, truth):
    evidence = row["oracle_evidence"]["pairs"] if truth == "oracle_truth" else row["deletion_votes"]
    votes = defaultdict(list)
    for entry in evidence:
        votes[entry["item_id"]].append(entry["vote"])
    return [_truth_vote(votes[item_id]) for item_id in row["item_ids"]]


def _matrix(rows, method, truth, *, samples):
    table = Counter()
    for row in rows:
        truths = _sample_truths(row, truth) if samples else (row[truth],)
        table.update((category, row[method]) for category in truths)
    names = [_name(label) for label in TYPES]
    agreed = sum(table[label, label] for label in TYPES if label is not None)
    output = [
        f"准确率 {_ratio(agreed, table.total())}。行是真值，列是分流结果。",
        "",
        "| 真值 | " + " | ".join(names) + " |",
        "| --- | " + " | ".join("---:" for _ in TYPES) + " |",
    ]
    for truth_type in TYPES:
        output.append("| " + " | ".join([_name(truth_type), *(str(table[truth_type, label]) for label in TYPES)]) + " |")
    return output


def _render_report(rows):
    socialtc = [row for row in rows if row["world"] != "T"]
    toxicn = [row for row in rows if row["world"] == "T"]
    scopes = [
        ("W1–W3（SocialTC）", socialtc, ("deletion_truth", "oracle_truth")),
        ("T（ToxiCN）", toxicn, ("oracle_truth",)),
    ]
    lines = ["# Table 5｜四格干预分流", "", f"共完成 {len(rows)} 个组的分流记录。"]
    truth_names = {"deletion_truth": "删除区域", "oracle_truth": "oracle 规则表"}
    method_names = {"decision": "五格分流", "reason_only": "只看理由"}
    for scope, scoped, truths in scopes:
        lines.extend([
            "", f"## {scope}", "",
            "| 组 | 来源 | base | AA | L | N | R | 五格分流 | 只看理由 | 删除区域真值 | oracle 规则表真值 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |",
        ])
        for row in scoped:
            total = len(row["pairs"])
            columns = [row["group_id"], row["source"]]
            columns.extend(f"{row['correct'][cell]}/{total}" for cell in CELLS)
            columns.extend((_name(row["decision"]), _name(row["reason_only"]),
                            _name(row["deletion_truth"]) if "deletion_truth" in row else "—",
                            _name(row["oracle_truth"])))
            lines.append("| " + " | ".join(columns) + " |")
        invalid = {cell: sum(row["invalid"][cell] for row in scoped) for cell in CELLS}
        missing_titles = sum(not pair["local_titles"] for row in scoped for pair in row["pairs"])
        invalid_decision = sum(row["decision"] is None for row in scoped)
        invalid_reasons = sum(row["reason_only"] is None for row in scoped)
        invalid_oracle = sum(not pair["valid"] for row in scoped for pair in row["oracle_evidence"]["pairs"])
        totals = "、".join(f"{cell} {invalid[cell]}" for cell in CELLS)
        lines.extend([
            "", f"无效标注数为 {totals}。无章节可提示的 L 标注 {missing_titles} 对。",
            f"无效五格判定 {invalid_decision} 组。无效理由判定 {invalid_reasons} 组。无效 oracle 判断 {invalid_oracle} 对。",
        ])
        if len(truths) == 2:
            agree = sum(row["oracle_truth"] is not None and row["oracle_truth"] == row["deletion_truth"] for row in scoped)
            lines.extend(["", f"两种真值的一致率为 {_ratio(agree, len(scoped))}。"])
            for row in scoped:
                if row["deletion_truth"] != row["oracle_truth"]:
                    lines.append(f"- {row['group_id']} 的删除区域真值为 {row['deletion_truth']}，"
                                 f"oracle 规则表真值为 {_name(row['oracle_truth'])}。")
        for truth in truths:
            for method in method_names:
                for units, samples in (("组", False), ("样本", True)):
                    lines.extend(["", f"### {method_names[method]}相对{truth_names[truth]}真值（按{units}）", ""])
                    lines.extend(_matrix(scoped, method, truth, samples=samples))
    lines.extend(["", "按样本统计时，将组级分流结果应用于组内样本。样本真值由该样本的两个 Agent 对投票。"])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("count", "run", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--world", required=True, choices=WORLDS)
    commands.add_parser("rerun-t-d2", help="rerun the T R arm while preserving the other evidence")
    commands.add_parser("report")
    args = parser.parse_args()
    try:
        if args.command == "verify":
            _verify(args.world)
        elif args.command == "rerun-t-d2":
            asyncio.run(_rerun_t_d2())
        elif args.command == "report":
            rows = [row for world in WORLDS for row in _verify(world)]
            path = RESULTS / "table5_triage.md"
            run_base_grid.write_atomic(path, _render_report(rows))
            print(path.relative_to(ROOT).as_posix())
        else:
            asyncio.run(_run(args.world, count_only=args.command == "count"))
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
