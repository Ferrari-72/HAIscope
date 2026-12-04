"""Compile an append-only candidate and audit saved local experiment inputs."""

import argparse
from difflib import unified_diff
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read


def workspace_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Source is outside the workspace: {relative}")
    return path


def require_text(text, field):
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"{field} must contain text")


def referenced_span(root, source):
    path = workspace_path(root, source["path"])
    raw = path.read_bytes()
    require_text(source["excerpt"], "evidence excerpt")
    if source["excerpt"] not in path.read_text(encoding="utf-8-sig"):
        raise ValueError(f"Evidence excerpt differs: {source['path']}")
    return {**source, "sha256": digest(raw)}


def audit_pair(root, run_path, revision, base_hash, candidate_hash):
    directory = workspace_path(root, run_path)
    names = ("preset.json", "freeze.json", "old.json", "new.json")
    paths = {name: directory / name for name in names}
    hashes = {name: digest(path.read_bytes()) for name, path in paths.items()}
    preset, freeze, old, new = (read(paths[name]) for name in names)
    manifest = freeze["manifest"]
    expected = {
        "preset_sha256": hashes["preset.json"],
        "guide_sha256": base_hash,
        "runner_sha256": digest(workspace_path(root, revision["runner"]).read_bytes()),
        "corpus_sha256": digest(workspace_path(root, revision["corpus"]).read_bytes()),
        "max_new_tokens": preset["max_new_tokens"],
        "weights_sha256": preset["weights_sha256"],
        "model": preset["model"],
    }
    if (preset["patch"] != revision["patch"] or old["stage"] != "old" or new["stage"] != "new"
            or old["manifest"] != manifest or new["manifest"] != manifest
            or any(manifest[key] != value for key, value in expected.items())
            or freeze["old_sha256"] != hashes["old.json"]):
        raise ValueError(f"{run_path}: saved baseline, revision, or settings differ from the freeze")
    ids = freeze["run_new"]
    if (not ids or len(set(ids)) != len(ids)
            or not set(ids) <= {case["id"] for case in preset["cases"]}
            or not set(ids) <= old["records"].keys() or list(new["records"]) != ids):
        raise ValueError(f"{run_path}: revised result order differs from the freeze")
    if paths["freeze.json"].stat().st_mtime_ns >= paths["new.json"].stat().st_mtime_ns:
        raise ValueError(f"{run_path}: recorded freeze does not precede revised outputs")
    if preset["instruction"] != revision["comparison_input"]:
        raise ValueError(f"{run_path}: common output instruction differs")
    paired_path = directory / "paired.json"
    if paired_path.is_file():
        paired = read(paired_path)
        if paired["freeze_sha256"] != hashes["freeze.json"] or paired["new_sha256"] != hashes["new.json"]:
            raise ValueError(f"{run_path}: outputs or freeze differ from the paired result")
        hashes["paired.json"] = digest(paired_path.read_bytes())
    return {
        "run": run_path, "status": "reconstructed_from_frozen_runner_and_inputs",
        "case_count": len(ids), "input_sha256": hashes,
        "old_system_prompt_sha256": candidate_hash["base"],
        "new_system_prompt_sha256": candidate_hash["candidate"],
        "instruction_sha256": digest(preset["instruction"].encode("utf-8")),
    }


def compile_revision(root, spec_path):
    spec = read(spec_path)
    guide = workspace_path(root, spec["guide"])
    base_raw = guide.read_bytes()
    base = guide.read_text(encoding="utf-8-sig")
    base_hash = digest(base_raw)
    if base_hash != spec["guide_sha256"]:
        raise ValueError("Frozen guide digest does not match the proposal")
    if not spec["clauses"]:
        raise ValueError("At least one old clause is required")
    for clause in spec["clauses"]:
        require_text(clause, "old clause")
        if clause not in base:
            raise ValueError(f"Missing source clause: {clause}")
    for field in ("behavior", "trigger", "exceptions", "preserve", "status"):
        require_text(spec[field], field)
    patch = spec["patch"]
    require_text(patch, "additional rule")
    if patch != patch.strip() or "\n" in patch or "\r" in patch:
        raise ValueError("A minimal append must be one nonempty line without outer whitespace")
    candidate = base + "\n" + patch
    prompt_hash = {"base": digest(base.encode("utf-8")), "candidate": digest(candidate.encode("utf-8"))}
    evidence = [referenced_span(root, item) for item in spec["evidence"]]
    if not evidence:
        raise ValueError("At least one cited development record is required")
    audits = [audit_pair(root, run, spec, base_hash, prompt_hash) for run in spec.get("local_runs", [])]
    report = {
        "revision_id": spec["id"], "status": spec["status"],
        "formal_effect_validation": "not_established_by_compilation",
        "behavior": spec["behavior"], "trigger": spec["trigger"], "exceptions": spec["exceptions"],
        "preserve": spec["preserve"], "clauses": spec["clauses"], "evidence": evidence,
        "original_guide": spec["guide"], "guide_file_sha256": base_hash, "system_prompt_sha256": prompt_hash,
        "proposal_sha256": digest(spec_path.read_bytes()), "local_pair_audits": audits,
        "compiler_sha256": digest(Path(__file__).read_bytes()),
    }
    diff_lines = unified_diff(base.splitlines(keepends=True), candidate.splitlines(keepends=True),
                              fromfile="frozen-guide", tofile="candidate-guide")
    diff = "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in diff_lines)
    return candidate, diff, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "proposal", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        candidate, diff, report = compile_revision(args.workspace.resolve(), args.proposal)
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "candidate-guide.md").write_bytes(candidate.encode("utf-8"))
        (args.output / "guide.diff").write_bytes(diff.encode("utf-8"))
        (args.output / "manifest.json").write_bytes(encode(report))
    except (ValueError, TypeError, IndexError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
