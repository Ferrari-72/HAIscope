"""Compile a candidate guide by applying literal edits to a frozen full guide.

The proposal JSON contains revision_id, guide, guide_sha256, edits (anchor
and replacement), and evidence (path and sha256). Source paths are relative to
the workspace. Anchors match the original UTF-8 text, including line endings.
"""

import argparse
from difflib import unified_diff
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
from replay_diagnostic_selection import digest, encode


def verified_source(workspace, path, sha256, label):
    if not isinstance(path, str) or not path.strip() or Path(path).anchor:
        raise ValueError(f"{label} path must be workspace-relative")
    source = (workspace / path).resolve()
    if not source.is_relative_to(workspace):
        raise ValueError(f"{label} path is outside the workspace: {path}")
    raw = source.read_bytes()
    if digest(raw) != sha256:
        raise ValueError(f"{label} digest does not match the proposal: {path}")
    return raw


def apply_edits(original, edits):
    if not isinstance(edits, list) or not edits:
        raise ValueError("At least one edit is required")
    spans = []
    for index, edit in enumerate(edits, start=1):
        if not isinstance(edit, dict):
            raise ValueError(f"Edit {index} must be an object")
        anchor = edit.get("anchor")
        replacement = edit.get("replacement")
        if not isinstance(anchor, str) or not anchor:
            raise ValueError(f"Edit {index} requires a nonempty literal anchor")
        if not isinstance(replacement, str):
            raise ValueError(f"Edit {index} requires a string replacement")
        start = original.find(anchor)
        if start == -1:
            raise ValueError(f"Edit {index} anchor is missing from the guide")
        if original.find(anchor, start + 1) != -1:
            raise ValueError(f"Edit {index} anchor is ambiguous in the guide")
        spans.append((start, start + len(anchor), replacement))

    parts = []
    cursor = 0
    for start, end, replacement in sorted(spans):
        if start < cursor:
            raise ValueError("Edit anchors overlap in the guide")
        parts.extend((original[cursor:start], replacement))
        cursor = end
    parts.append(original[cursor:])
    candidate = "".join(parts)
    if candidate == original:
        raise ValueError("The candidate guide is unchanged")
    if not candidate.removeprefix("\ufeff").strip():
        raise ValueError("The candidate guide must contain text")
    return candidate


def compile_candidate(workspace, proposal_path, output):
    """Publish the complete candidate directory and return its manifest."""
    workspace = Path(workspace).resolve()
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")
    proposal_raw = Path(proposal_path).read_bytes()
    proposal = json.loads(proposal_raw)
    if not isinstance(proposal, dict):
        raise ValueError("The proposal must be an object")
    revision_id = proposal.get("revision_id")
    if not isinstance(revision_id, str) or not revision_id.strip():
        raise ValueError("A revision_id is required")

    guide_path = proposal.get("guide")
    guide_sha256 = proposal.get("guide_sha256")
    original = verified_source(workspace, guide_path, guide_sha256, "Guide").decode("utf-8")
    evidence = proposal.get("evidence")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("At least one evidence record is required")
    checked_evidence = []
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Each evidence record must be an object")
        path, sha256 = item.get("path"), item.get("sha256")
        verified_source(workspace, path, sha256, "Evidence")
        checked_evidence.append({"path": path, "sha256": sha256})

    candidate = apply_edits(original, proposal.get("edits"))
    candidate_raw = candidate.encode("utf-8")
    diff_lines = unified_diff(
        StringIO(original).readlines(), StringIO(candidate).readlines(),
        fromfile="a/guide.md", tofile="b/guide.md",
    )
    diff = "".join(
        line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
        for line in diff_lines
    )
    manifest = {
        "revision_id": revision_id,
        "status": "candidate_only",
        "guide": guide_path,
        "guide_sha256": guide_sha256,
        "proposal_sha256": digest(proposal_raw),
        "evidence": checked_evidence,
        "candidate_guide_sha256": digest(candidate_raw),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="haiscope-", dir=output.parent) as directory:
        staged = Path(directory) / "candidate"
        staged.mkdir()
        (staged / "candidate-guide.md").write_bytes(candidate_raw)
        (staged / "guide.diff").write_bytes(diff.encode("utf-8"))
        (staged / "manifest.json").write_bytes(encode(manifest))
        if output.exists() or output.is_symlink():
            raise FileExistsError(f"Output already exists: {output}")
        commit_artifact(staged, output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        compile_candidate(args.workspace, args.proposal, args.output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
