"""Preflight one SocialTC world and optionally run Task 11 with --run."""

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
import sys

from hai import llm, prompts, refs
from hai.candidates import WIDTHS, _check_rules, collect_examples, generate_revisions, publish_world_json, select_examples, verified_deletion
from hai.guide import parse_guide, render
from hai.schemas import Edit
from hai.scope import build_local_scope, evaluate_scope
from run_base_grid import AGENTS, PILOT, guide_path, load_items, write_atomic
import run_groups
import run_triage


WORLDS = ("W1", "W2", "W3")
GEN_RULE_EXCLUSIONS = {
    "W1": {
        "guide-9": ("民间经验（归入情景性经验知识-攻略教程）", "民间经验（划为情景性经验类的攻略教程）"),
        "guide-14": ("政策解读（归入情景性经验知识-观点洞察）", "政策解读（划为情景性经验类的观点洞察）"),
    },
    "W3": {"guide-11": ("无实质内容的客套话", "没有实际交流内容的寒暄")},
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, value):
    write_atomic(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _manifest():
    path = PILOT / "results/revision_manifest.json"
    return _read_json(path) if path.is_file() else {}


def _audit_path(world):
    return PILOT / "runs/candidates" / f"{world}.json"


def _deletion(world):
    deleted, leakage, labels, _ = verified_deletion(PILOT, world)
    return deleted, leakage, labels


def _generation_rules(world, rules):
    """Apply the approved exclusions only to a copy for GEN requests."""
    substitutions = GEN_RULE_EXCLUSIONS.get(world)
    if not substitutions:
        return rules, []
    rows = json.loads(rules)
    edits = []
    for row in rows:
        rule_id = row.get("rule_id")
        if rule_id not in substitutions:
            continue
        before, after = substitutions[rule_id]
        exclusions = row.get("exclusions", [])
        if before in exclusions:
            if exclusions.count(before) != 1 or any(edit["rule_id"] == rule_id for edit in edits):
                raise ValueError(f"{world}: duplicated GEN rule exclusion in {rule_id}")
            exclusions[exclusions.index(before)] = after
            edits.append({"rule_id": rule_id, "field": "exclusions", "before": before, "after": after})
    return (json.dumps(rows, ensure_ascii=False, indent=2) + "\n" if edits else rules), edits


def _seed_triage(world, inputs):
    path = run_triage._path(world)
    if path.exists() or path.with_suffix(".complete.json").exists():
        return run_triage._verify(world)
    groups = run_groups._verify(world)
    if groups["inputs"] != inputs:
        raise ValueError(f"{world}: baseline changed since group verification")
    seed = groups["counts"]["seed"]
    if seed["groups"] != 0 or seed["grouped_items"] != 0:
        raise ValueError(f"{world}: verified seed groups require completed triage")
    return []


def preflight(world):
    exact_text, leakage, labels = _deletion(world)
    audit_path = _audit_path(world)
    if world in _manifest() or (audit_path.is_file() and _read_json(audit_path).get("publication")):
        version = f"G-{world[1:]}"
        guide = parse_guide(guide_path(version).read_bytes().decode("utf-8"), version)
        return load_items(), guide, leakage, labels, None, None, exact_text
    rule_path = PILOT / "guides" / world / "rules.json"
    try:
        rules, _ = _generation_rules(world, rule_path.read_bytes().decode("utf-8"))
        _check_rules(rules, leakage, exact_text)
    except ValueError as error:
        raise ValueError(f"{world}: {rule_path.name}: {error}") from error
    items, guide, annotations, inputs = run_groups.load_inputs(world)
    triage_rows = _seed_triage(world, inputs)
    old_by_agent = {agent: {ann.item_id: ann.label for ann in annotations[agent] if ann.valid}
                    for agent in AGENTS}
    old_labels = {item.id: tuple(old_by_agent[agent].get(item.id) for agent in AGENTS)
                  for item in items if item.split == "dev"}
    selection = select_examples(items, triage_rows, old_labels)
    if not getattr(prompts, "SIM_USER_REASON_PROMPT", None):
        raise ValueError("Missing the Task 9/11 SIM_USER_REASON_PROMPT in hai/prompts.py")
    if not refs.REFS_PATH.is_file():
        raise ValueError("Missing the Task 2 reference file")
    return items, guide, leakage, labels, selection, rules, exact_text


def _verify_publication(world, labels, original_sha, evaluation_sha, audit, manifest):
    entry = audit["publication"]
    if manifest is not None and manifest != entry:
        raise ValueError(f"{world}: revision manifest changed since generation")
    if audit["world"] != world or entry["deletion_labels"] != list(labels):
        raise ValueError(f"{world}: generation evidence does not match current deletion")
    if audit["original_sha256"] != original_sha or audit["evaluation_sha256"] != evaluation_sha:
        raise ValueError(f"{world}: original guide or evaluation items changed since generation")
    arms = ("R",) if world == "W3" else ("R", "L")
    roles = [f"{arm}-{width}" for arm in arms for width in WIDTHS] + ["baseline"]
    for arm in (*arms, "baseline"):
        evidence = audit["generation"][f"task11:{world}:gen:{arm}"]
        if not evidence["valid"] or not evidence["request_hashes"]:
            raise ValueError(f"{world}: missing valid generation evidence for {arm}")
    if [row["role"] for row in entry["revisions"]] != roles:
        raise ValueError(f"{world}: expected candidate roles {roles}")
    for row in entry["revisions"]:
        revision_id = f"{world}-{row['role']}"
        relative = f"guides/{world}/{revision_id}.md"
        if (row["revision_id"], row["guide"], Edit(**row["edit"]).edit_id) != (revision_id, relative, revision_id):
            raise ValueError(f"{world}: invalid revision evidence for {revision_id}")
        if sha256((PILOT / relative).read_bytes()).hexdigest() != row["guide_sha256"]:
            raise ValueError(f"{world}: guide changed since generation for {revision_id}")
    return entry


async def run_world(world, items, guide, deleted, labels, selection, rules, exact_text=None, *, generate_only=False,
                    scope_runtime="cpu", scope_parallel=4, scope_context=4096):
    audit_path = _audit_path(world)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with llm._ledger_lock(audit_path.with_suffix(".lock")):
        await _run_locked(world, items, guide, deleted, labels, selection, rules, exact_text, audit_path,
                          generate_only=generate_only, scope_runtime=scope_runtime,
                          scope_parallel=scope_parallel, scope_context=scope_context)


def _archive_binary_scope(world, results, entry, audit, audit_path):
    """Move only this world's pre-D10 Scope evidence; raw responses stay in the common cache."""
    files = [f"{row['revision_id']}.jsonl" for row in entry["revisions"]]
    originals = [results / "scope" / name for name in files]
    archive = results / "scope_binary"
    archived_audit = archive / f"{world}.audit.json"
    existing = [path for path in originals if path.is_file()]
    if audit["scope"] or existing:
        if archived_audit.is_file() and _read_json(archived_audit) != audit:
            raise ValueError(f"{world}: existing binary Scope audit differs")
        _write_json(archived_audit, audit)
        for path in existing:
            target = archive / path.name
            if target.is_file() and target.read_bytes() != path.read_bytes():
                raise ValueError(f"{world}: existing binary Scope archive differs for {path.name}")
            path.replace(target)
    audit.update(complete=False, scope={}, scope_sha256={})
    audit.pop("error", None)
    _write_json(audit_path, audit)


async def _run_locked(world, items, guide, deleted, labels, selection, rules, exact_text, audit_path, *, generate_only,
                      scope_runtime, scope_parallel, scope_context):
    results = PILOT / "results"
    manifest = _manifest().get(world)
    audit = _read_json(audit_path) if audit_path.is_file() else {}
    evaluation = [item for item in items if item.split in {"dev", "test"}]
    original_sha = sha256(render(guide).encode("utf-8")).hexdigest()
    evaluation_sha = sha256(json.dumps([(item.id, item.split, item.text) for item in evaluation],
                                      ensure_ascii=False).encode("utf-8")).hexdigest()
    if audit.get("publication"):
        entry = _verify_publication(world, labels, original_sha, evaluation_sha, audit, manifest)
    else:
        if manifest is not None or selection is None:
            raise ValueError(f"{world}: missing complete generation evidence")
        audit = {"world": world, "complete": False, "generation": {}, "scope": {}, "scope_sha256": {},
                 "original_sha256": original_sha, "evaluation_sha256": evaluation_sha}
        try:
            verified_guide = None
            if exact_text is not None:
                deleted_exact, leakage, _, verified_guide = verified_deletion(PILOT, world)
                if (exact_text, deleted, render(guide)) != (deleted_exact, leakage, verified_guide):
                    raise ValueError(f"{world}: candidate guide or deletion differs from the verified input")
            if exact_text is not None and world in GEN_RULE_EXCLUSIONS:
                rule_path = PILOT / "guides" / world / "rules.json"
                source = rule_path.read_bytes()
                prepared, edits = _generation_rules(world, source.decode("utf-8"))
                if rules != prepared:
                    raise ValueError(f"{world}: GEN rules changed after preflight")
                audit["gen_rules"] = {"source": rule_path.relative_to(PILOT).as_posix(),
                                      "source_sha256": sha256(source).hexdigest(),
                                      "prepared_sha256": sha256(prepared.encode("utf-8")).hexdigest(),
                                      "substitutions": edits}
            feedback = collect_examples(world, selection, items, guide.labels, results / "feedback_used.json")
            scope = {"include_label_only": False} if world == "W3" else {}
            revisions = await generate_revisions(world, guide, feedback, deleted, rules, audit["generation"],
                                                 exact_text=exact_text, verified_guide=verified_guide, **scope)
        except Exception as error:
            audit["error"] = str(error)
            _write_json(audit_path, audit)
            raise
        manifest_rows = []
        for edit, revision in revisions:
            path = PILOT / "guides" / world / f"{edit.edit_id}.md"
            write_atomic(path, render(revision))
            manifest_rows.append({
                "revision_id": edit.edit_id,
                "role": edit.edit_id.removeprefix(f"{world}-"),
                "guide": path.relative_to(PILOT).as_posix(),
                "guide_sha256": sha256(path.read_bytes()).hexdigest(),
                "edit": asdict(edit),
            })
        entry = {"deletion_labels": list(labels), "revisions": manifest_rows}
        audit["publication"] = entry
        _write_json(audit_path, audit)

    if manifest is None:
        publish_world_json(results / "revision_manifest.json", world, entry)
        print(f"{world}: published {len(entry['revisions'])} revisions for Task 12", flush=True)
    if generate_only:
        return

    client = build_local_scope(scope_runtime, scope_parallel, scope_context)
    if "scope_identity" not in audit:
        _archive_binary_scope(world, results, entry, audit, audit_path)
        audit["scope_identity"] = client.identity
        _write_json(audit_path, audit)
    elif audit["scope_identity"] != client.identity:
        raise ValueError(f"{world}: D10 model, runtime or prompt changed since Scope began")

    test_items = [item for item in evaluation if item.split == "test"]
    test_ids = [item.id for item in test_items]
    audit.pop("error", None)
    invalid = {}
    try:
        for revision in entry["revisions"]:
            revision_id = revision["revision_id"]
            scope_path = results / "scope" / f"{revision_id}.jsonl"
            attempted = revision_id in audit["scope"]
            if attempted:
                evidence = audit["scope"][revision_id]
            else:
                rows, evidence = await evaluate_scope(Edit(**revision["edit"]), test_items, render(guide), client)
                audit["scope"][revision_id] = evidence
            if [row["item_id"] for row in evidence] != test_ids:
                raise ValueError(f"{world}: scope evidence changed for {revision_id}")
            count = sum(row["method"] != "d10_logprobs" or row["valid"] is not True for row in evidence)
            if count:
                invalid[revision_id] = count
                audit["complete"] = False
                audit["scope_sha256"].pop(revision_id, None)
            elif attempted:
                if sha256(scope_path.read_bytes()).hexdigest() != audit["scope_sha256"][revision_id]:
                    raise ValueError(f"{world}: scope evidence changed for {revision_id}")
                continue
            else:
                write_atomic(scope_path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
                audit["scope_sha256"][revision_id] = sha256(scope_path.read_bytes()).hexdigest()
            _write_json(audit_path, audit)
        if invalid:
            failed = ", ".join(f"{revision_id} ({count})" for revision_id, count in invalid.items())
            raise ValueError(f"{world}: invalid D10 logprobs after retry: {failed}")
        audit["complete"] = True
    except Exception as error:
        audit["complete"] = False
        audit["error"] = str(error)
        raise
    finally:
        _write_json(audit_path, audit)

    counts = Counter((row["method"], row["valid"]) for records in audit["scope"].values() for row in records)
    print(f"{world}: scope rows by method and validity: {dict(counts)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--world", choices=WORLDS)
    parser.add_argument("--run", action="store_true", help="execute one world after successful preflight")
    parser.add_argument("--generate-only", action="store_true",
                        help="publish verified revisions and exit before local D10 Scope")
    parser.add_argument("--scope-runtime", choices=("cpu", "vulkan"), default="cpu")
    parser.add_argument("--scope-parallel", type=int, choices=(2, 4), default=4)
    parser.add_argument("--scope-context", type=int, default=4096, help="total context of the running llama-server")
    args = parser.parse_args(argv)
    if args.run and not args.world:
        parser.error("--run requires --world")
    if args.generate_only and not args.run:
        parser.error("--generate-only requires --run")
    failed = False
    for world in ((args.world,) if args.world else WORLDS):
        try:
            inputs = preflight(world)
            items, _, _, _, selection, _, _ = inputs
            size = sum(item.split == "test" for item in items)
            if selection is None:
                print(f"{world}: scope resume; {size} items per revision")
            else:
                print(f"{world}: preflight passed; {len(selection.seed_ids)} seed, "
                      f"{len(selection.fill_ids)} fill, {len(selection.baseline_ids)} baseline, "
                      f"{size} scope items per revision")
            if args.run:
                asyncio.run(run_world(world, *inputs, generate_only=args.generate_only, scope_runtime=args.scope_runtime,
                                      scope_parallel=args.scope_parallel, scope_context=args.scope_context))
        except (OSError, ValueError, KeyError, TypeError) as error:
            failed = True
            print(f"BLOCKED: {error}", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
