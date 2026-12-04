"""Start a review session from a guide and raw cases using local annotation agents."""

import math
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
from annotate_local_batch import INPUT_FILES, encode, freeze, read_endpoints, read_inputs, run_batch
from local_trial_request_log import digest
from triage_annotation_evidence import build_triage


def start_session(guide, cases, config, endpoints, output, *, timeout=120, opener=None):
    """Create a new session directory and publish its manifest after triage succeeds."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Timeout must be a finite positive number")

    raw = {name: path.read_bytes() for name, path in (("guide", guide), ("cases", cases), ("config", config))}
    _, _, settings = read_inputs(raw)
    endpoint_raw = endpoints.read_bytes()
    read_endpoints(endpoint_raw, settings["agents"])

    # Claim the directory once, before making any requests, so a partial run remains inspectable.
    output.mkdir()
    frozen = output / "frozen"
    batch = output / "batch"
    with TemporaryDirectory(prefix="haiscope-inputs-", dir=output) as directory:
        # Freeze and run the exact bytes checked above even if a source file changes.
        snapshot = Path(directory)
        for name, filename in INPUT_FILES.items():
            (snapshot / filename).write_bytes(raw[name])
        endpoint_snapshot = snapshot / "endpoints.json"
        endpoint_snapshot.write_bytes(endpoint_raw)
        freeze(*(snapshot / filename for filename in INPUT_FILES.values()), frozen)
        run_batch(frozen, endpoint_snapshot, batch, timeout=timeout, opener=opener)

    triage = build_triage(frozen / "guide.md", frozen / "cases.json", batch)
    (output / "triage.json").write_bytes(encode(triage))
    delivery = output / "delivery"
    delivery.mkdir()
    (delivery / "guide.md").write_bytes((frozen / "guide.md").read_bytes())
    for name in ("findings.json", "feedback.json"):
        (output / name).write_bytes(encode([]))

    artifacts = {path.relative_to(output).as_posix(): digest(path.read_bytes())
                 for path in sorted(output.rglob("*")) if path.is_file()}
    manifest = {"schema_version": 1, "status": "awaiting_review", "artifacts": artifacts}
    with TemporaryDirectory(prefix="haiscope-manifest-", dir=output) as directory:
        staged = Path(directory) / "manifest.json"
        staged.write_bytes(encode(manifest))
        commit_artifact(staged, output / "manifest.json")
    return manifest
