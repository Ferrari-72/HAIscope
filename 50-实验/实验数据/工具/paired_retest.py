"""Freeze one ranked queue and run matched original/candidate model requests."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
import annotate_local_batch as batch
from assess_retest import validate_criteria
from compile_guide_revision import require_text
from score_paired_retest import references as validated_references


VERSIONS = ("old", "new")
SCHEMA_VERSION = 1
CANDIDATE_CONFIG_FILE = "candidate-config.json"
CRITERIA_FILE = "criteria.json"


def artifact_hashes(root):
    paths = sorted(root.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Retest artifacts must not be symbolic links")
    return {path.relative_to(root).as_posix(): batch.digest(path.read_bytes()) for path in paths
            if path.is_file() and path != root / "manifest.json"}


def select_cases(raw, pool_raw, method):
    _, cases, config = batch.read_inputs({"guide": raw["old_guide"], "cases": raw["cases"], "config": raw["config"]})
    by_id = {case["id"]: case for case in cases}
    pool = batch.decode(pool_raw)
    pool_ids = set()
    if not isinstance(pool, list) or not pool:
        raise ValueError("Rank pool must be a nonempty array")
    for row in pool:
        if (not isinstance(row, dict) or row.keys() != {"id", "text"}
                or not batch.has_text(row["id"]) or row["id"] in pool_ids
                or row["id"] not in by_id or row["text"] != by_id[row["id"]]["text"]):
            raise ValueError("The rank pool and source cases differ in ID or text")
        pool_ids.add(row["id"])
    ranking = batch.decode(raw["ranking"])
    if not isinstance(ranking, dict) or not isinstance(ranking.get("orders"), dict) or method not in ranking["orders"]:
        raise ValueError(f"Unknown or absent ranked queue: {method}")
    hashes = ranking.get("input_sha256", {})
    if not isinstance(hashes, dict) or ("pool" in hashes and hashes["pool"] != batch.digest(pool_raw)):
        raise ValueError("Pool bytes differ from the ranking; supply the original pool file")
    order = ranking["orders"][method]
    if (not isinstance(order, list) or not order
            or any(not batch.has_text(case_id) or case_id not in pool_ids for case_id in order)
            or len(set(order)) != len(order)):
        raise ValueError("Ranked queue must contain distinct case IDs from the pool")
    if "pool_size" in ranking and (type(ranking["pool_size"]) is not int or ranking["pool_size"] != len(pool)):
        raise ValueError("Pool size differs from the ranking")
    if "excluded_feedback_case_ids" in ranking:
        excluded = ranking["excluded_feedback_case_ids"]
        if (not isinstance(excluded, list) or any(not batch.has_text(case_id) or case_id not in pool_ids for case_id in excluded)
                or len(excluded) != len(set(excluded)) or ranking.get("eligible_pool_size") != len(pool_ids) - len(excluded)
                or set(order).intersection(excluded)):
            raise ValueError("Ranked queue does not honor the recorded feedback exclusions")
    if "budget" in ranking and (type(ranking["budget"]) is not int or ranking["budget"] != len(order)):
        raise ValueError("Ranked queue length differs from the frozen budget")
    return [by_id[case_id] for case_id in order], config["agents"]


def frozen_inputs(root):
    raw = {
        "old_guide": (root / "old/guide.md").read_bytes(),
        "new_guide": (root / "new/guide.md").read_bytes(),
        "cases": (root / "source-cases.json").read_bytes(),
        "config": (root / "config.json").read_bytes(),
        "ranking": (root / "ranking.json").read_bytes(),
    }
    candidate = root / CANDIDATE_CONFIG_FILE
    if candidate.exists():
        raw["candidate_config"] = candidate.read_bytes()
    criteria = root / CRITERIA_FILE
    if criteria.exists():
        raw["criteria"] = criteria.read_bytes()
    return raw


def phase_configs(raw):
    baseline = raw["config"]
    if "candidate_config" not in raw:
        return {"old": baseline, "new": baseline}
    if raw["old_guide"] != raw["new_guide"]:
        raise ValueError("Execution-only retest requires the same guide for both phases")
    candidate = raw["candidate_config"]
    verify_execution_configs(baseline, candidate)
    return {"old": baseline, "new": candidate}


def verify_execution_configs(baseline, candidate):
    before, after = batch.read_config(baseline), batch.read_config(candidate)
    before_instruction = before.pop("execution_instruction", None)
    after_instruction = after.pop("execution_instruction", None)
    if before != after or before_instruction == after_instruction:
        raise ValueError("Execution-only retest must only change execution_instruction")


def describe_frozen(root, method):
    raw = frozen_inputs(root)
    configs = phase_configs(raw)
    pool_raw = (root / "pool.json").read_bytes()
    selected, agents = select_cases(raw, pool_raw, method)
    selected_raw = batch.encode(selected)
    for version in VERSIONS:
        bundle = root / version
        phase_raw = {key: (bundle / filename).read_bytes() for key, filename in batch.INPUT_FILES.items()}
        if phase_raw["cases"] != selected_raw or phase_raw["config"] != configs[version]:
            raise ValueError(f"{version} bundle does not use the selected cases and model config")
        _, _, _, requests, manifest = batch.plan(phase_raw)
        if (bundle / "manifest.json").read_bytes() != batch.encode(manifest):
            raise ValueError(f"{version} bundle manifest differs from its inputs")
        if any((bundle / row["request_path"]).read_bytes() != body for row, body in requests):
            raise ValueError(f"{version} frozen request artifact differs from its inputs")
    return {
        "schema_version": SCHEMA_VERSION,
        "method": method,
        "case_ids": [row["id"] for row in selected],
        "agents": agents,
        "input_sha256": {key: batch.digest(value) for key, value in {**raw, "pool": pool_raw}.items()},
        "artifacts": artifact_hashes(root),
    }


def freeze_pair(old_guide, new_guide, cases, config, ranking, method, output, *,
                pool=None, candidate_config=None, criteria=None):
    """Freeze both guides and exactly the ranked cases. Pass pool for noncanonical JSON bytes."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    raw = {name: Path(path).read_bytes() for name, path in (
        ("old_guide", old_guide), ("new_guide", new_guide), ("cases", cases), ("config", config), ("ranking", ranking),
    )}
    if candidate_config is not None:
        raw["candidate_config"] = Path(candidate_config).read_bytes()
    if criteria is not None:
        raw["criteria"] = Path(criteria).read_bytes()
        validate_criteria(batch.decode(raw["criteria"]))
    phase_configs(raw)
    if pool is None:
        _, full_cases, _ = batch.read_inputs(
            {"guide": raw["old_guide"], "cases": raw["cases"], "config": raw["config"]})
        pool_raw = batch.encode([{key: row[key] for key in ("id", "text")} for row in full_cases])
    else:
        pool_raw = Path(pool).read_bytes()
    selected, _ = select_cases(raw, pool_raw, method)
    with TemporaryDirectory(prefix="haiscope-retest-", dir=output.parent) as directory:
        work = Path(directory)
        stage = work / "frozen"
        stage.mkdir()
        for name, data in (("source-cases.json", raw["cases"]), ("config.json", raw["config"]),
                           ("ranking.json", raw["ranking"]), ("pool.json", pool_raw)):
            (stage / name).write_bytes(data)
        if candidate_config is not None:
            (stage / CANDIDATE_CONFIG_FILE).write_bytes(raw["candidate_config"])
        if criteria is not None:
            (stage / CRITERIA_FILE).write_bytes(raw["criteria"])
        selected_path = work / "selected.json"
        selected_path.write_bytes(batch.encode(selected))
        for version in VERSIONS:
            guide = work / f"{version}.md"
            guide.write_bytes(raw[f"{version}_guide"])
            config_name = CANDIDATE_CONFIG_FILE if version == "new" and candidate_config is not None else "config.json"
            batch.freeze(guide, selected_path, stage / config_name, stage / version)
        manifest = describe_frozen(stage, method)
        (stage / "manifest.json").write_bytes(batch.encode(manifest))
        commit_artifact(stage, output)
    return manifest


def read_phase_results(root, expected_pairs):
    annotations = batch.decode((root / "annotations.json").read_bytes())
    statuses = batch.decode((root / "requests.json").read_bytes())
    evidence = batch.decode((root / "evidence_audit.json").read_bytes())
    if any(len(rows) != len(expected_pairs) for rows in (annotations, statuses, evidence)):
        raise ValueError("Retest response count differs from the requested pairs")
    results = []
    for (case_id, agent), row, status, audit in zip(expected_pairs, annotations, statuses, evidence, strict=True):
        if any(record["case_id"] != case_id or record["agent"] != agent for record in (row, status, audit)):
            raise ValueError("Retest response order differs from the requested pairs")
        if row["request_id"] != status["request_id"] or row["request_id"] != audit["request_id"]:
            raise ValueError("Retest response and request status differ")
        response = {**{key: row[key] for key in ("label", "reason", "quote", "request_id")},
                    "status": status["status"]}
        for name, record in (("issues", status), ("guide_evidence_issues", audit)):
            if record["issues"]:
                response[name] = record["issues"]
        results.append(response)
    return results


def verified_frozen(frozen):
    frozen_raw = (frozen / "manifest.json").read_bytes()
    frozen_manifest = batch.decode(frozen_raw)
    if (not isinstance(frozen_manifest, dict) or not batch.has_text(frozen_manifest.get("method"))
            or describe_frozen(frozen, frozen_manifest["method"]) != frozen_manifest):
        raise ValueError("Frozen retest manifest or artifacts have changed")
    return frozen_manifest, frozen_raw


def prepare_references(frozen, source):
    require_text(source, "Reference source")
    frozen = Path(frozen)
    manifest, raw = verified_frozen(frozen)
    cases = (frozen / "old/cases.json").read_bytes()
    config = (frozen / "config.json").read_bytes()
    if (batch.digest(cases) != manifest["artifacts"]["old/cases.json"]
            or batch.digest(config) != manifest["input_sha256"]["config"]):
        raise ValueError("Frozen cases or label configuration changed while preparing references")
    return {"frozen_manifest_sha256": batch.digest(raw), "reference_source": source,
            "labels": batch.read_config(config)["allowed_labels"],
            "case_sources": batch.decode(cases),
            "cases": [{"id": case_id, "stratum": None, "expected": None} for case_id in manifest["case_ids"]]}


def run_pair(frozen, endpoints, output, *, timeout=120, opener=None, references=None):
    """Run each frozen request once, then emit label/response pairs without references."""
    frozen, output = Path(frozen), Path(output)
    frozen_manifest, frozen_raw = verified_frozen(frozen)
    references_raw = None
    if references is not None:
        references = Path(references)
        references_raw = references.read_bytes()
        _, verified_hash, _, _ = validated_references(references, batch.digest(frozen_raw), frozen_manifest["case_ids"])
        if verified_hash != batch.digest(references_raw):
            raise ValueError("References changed before they could be bound to the retest")
    endpoint_raw = Path(endpoints).read_bytes()
    batch.read_endpoints(endpoint_raw, frozen_manifest["agents"])
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a finite positive number")
    output.mkdir()
    if references_raw is not None:
        (output / "references.json").write_bytes(references_raw)
    pinned_endpoints = output / "endpoints.json"
    pinned_endpoints.write_bytes(endpoint_raw)
    expected = [(case_id, agent) for case_id in frozen_manifest["case_ids"] for agent in frozen_manifest["agents"]]
    results = {}
    for version in VERSIONS:
        batch.run_batch(frozen / version, pinned_endpoints, output / version, timeout=timeout, opener=opener)
        results[version] = read_phase_results(output / version, expected)
    pairs = [{"id": case_id, "agent": agent, "old": old, "new": new}
             for (case_id, agent), old, new in zip(expected, results["old"], results["new"], strict=True)]
    pairs_raw = batch.encode(pairs)
    (output / "pairs.json").write_bytes(pairs_raw)
    manifest = {key: frozen_manifest[key] for key in ("schema_version", "method", "case_ids", "agents", "input_sha256")}
    manifest.update(frozen_manifest_sha256=batch.digest(frozen_raw), pairs_sha256=batch.digest(pairs_raw),
                    endpoints_sha256=batch.digest(endpoint_raw), artifacts=artifact_hashes(output))
    if references_raw is not None:
        manifest["references_sha256"] = batch.digest(references_raw)
    (output / "manifest.json").write_bytes(batch.encode(manifest))
    return manifest
