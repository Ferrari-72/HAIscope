"""Prepare diagnose input from saved annotations and one sourced finding per case.

Each input JSON file contains an array. The annotations use a single verbatim
quote or null. Label disagreements and quality warnings are recorded in the
audit, while findings supply the three diagnostic signals.
"""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from artifact_output import commit_artifact
from compile_guide_revision import require_text, workspace_path
from replay_diagnostic_selection import digest, encode
from revision_diagnosis import ROUTING_FIELDS, correction_route, diagnose


SIGNALS = ("unsupported_claim", "competing_rules", "reference_conflict")


def read_rows(raw, name):
    rows = json.loads(raw)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} must be an array of objects")
    return rows


def has_text(value):
    return isinstance(value, str) and bool(value.strip())


def audit_annotation(row, text):
    issues = []
    label, reason, quote = (row[field] for field in ("label", "reason", "quote"))
    if label is None or label == "":
        issues.append("missing_label")
    elif type(label) is not int and not has_text(label):
        issues.append("invalid_label")
    if not has_text(reason):
        issues.append("invalid_reason" if reason is not None and not isinstance(reason, str) else "missing_reason")
    if not has_text(quote):
        issues.append("invalid_quote" if quote is not None and not isinstance(quote, str) else "missing_quote")
    elif quote not in text:
        issues.append("non_verbatim_quote")
    return {**row, "issues": issues}


def cross_agent_disagreement(annotations):
    comparable = [row for row in annotations if not {"missing_label", "invalid_label"}.intersection(row["issues"])]
    if len({row["agent"] for row in comparable}) < 2:
        return None
    return len({row["label"] for row in comparable}) > 1


def prepare(workspace, guide_path, cases_path, annotations_path, findings_path):
    sources = {name: path.read_bytes() for name, path in (
        ("guide", guide_path), ("cases", cases_path), ("annotations", annotations_path), ("findings", findings_path),
    )}
    guide = sources["guide"].decode("utf-8-sig")
    cases = {}
    for row in read_rows(sources["cases"], "Cases"):
        case_id = row["id"]
        require_text(case_id, "Case ID")
        if case_id in cases:
            raise ValueError(f"{case_id}: duplicate case ID")
        require_text(row["task"], f"{case_id}: task")
        require_text(row["text"], f"{case_id}: case text")
        cases[case_id] = {"id": case_id, "task": row["task"], "text": row["text"], "annotations": []}

    annotations = {}
    for row in read_rows(sources["annotations"], "Annotations"):
        request_id, case_id = row["request_id"], row["case_id"]
        require_text(request_id, "Request ID")
        require_text(case_id, f"{request_id}: case ID")
        require_text(row["agent"], f"{request_id}: agent")
        if request_id in annotations:
            raise ValueError(f"{request_id}: duplicate request ID")
        if case_id not in cases:
            raise ValueError(f"{request_id}: unknown case ID {case_id}")
        case = cases[case_id]
        annotation = audit_annotation(row, case["text"])
        annotations[request_id] = annotation
        case["annotations"].append(annotation)

    observations, findings, seen = [], [], set()
    for row in read_rows(sources["findings"], "Findings"):
        request_id = row["request_id"]
        require_text(request_id, "Finding request ID")
        if request_id not in annotations:
            raise ValueError(f"{request_id}: unknown request ID")
        annotation = annotations[request_id]
        case_id, reason = annotation["case_id"], annotation["reason"]
        if case_id in seen:
            raise ValueError(f"{case_id}: prepare accepts one finding per case")
        seen.add(case_id)
        require_text(row["reviewer"], f"{request_id}: reviewer")
        span, clauses = row["reason_span"], row["guide_clauses"]
        require_text(span, f"{request_id}: reason span")
        if not has_text(reason) or span not in reason:
            raise ValueError(f"{request_id}: reason span differs from the annotation")
        if not isinstance(clauses, list) or not clauses or any(not has_text(c) or c not in guide for c in clauses):
            raise ValueError(f"{request_id}: guide clauses do not match the frozen guide")

        record = row["record"]
        require_text(record["path"], f"{request_id}: review path")
        require_text(record["excerpt"], f"{request_id}: review excerpt")
        review_raw = workspace_path(workspace, record["path"]).read_bytes()
        if record["excerpt"] not in review_raw.decode("utf-8-sig"):
            raise ValueError(f"{request_id}: review excerpt differs from the source")
        signals = {key: row[key] for key in SIGNALS}
        routing = {key: row[key] for key in ROUTING_FIELDS if key in row}
        try:
            diagnose(**signals)
            if routing:
                correction_route(**signals, **routing)
        except ValueError as exc:
            raise ValueError(f"{request_id}: {exc}") from exc
        observations.append({"id": case_id, "task": cases[case_id]["task"], "reviewer": row["reviewer"],
                             "evidence": record["excerpt"], "guide_clauses": clauses, **signals, **routing})
        findings.append({**row, "case_id": case_id, "record": {**record, "sha256": digest(review_raw)}})

    observation_bytes = encode(observations)
    audit = {
        "input_sha256": {name: digest(raw) for name, raw in sources.items()},
        "observations_sha256": digest(observation_bytes),
        "cases": [{**row, "cross_agent_label_disagreement": cross_agent_disagreement(row["annotations"])}
                  for row in cases.values()],
        "findings": findings,
    }
    return observation_bytes, audit


def write_observations(workspace, guide, cases, annotations, findings, output):
    observations, audit = prepare(workspace, guide, cases, annotations, findings)
    with TemporaryDirectory(prefix="haiscope-", dir=output.parent) as directory:
        stage = Path(directory) / "result"
        stage.mkdir()
        (stage / "observations.json").write_bytes(observations)
        (stage / "audit.json").write_bytes(encode(audit))
        commit_artifact(stage, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "guide", "cases", "annotations", "findings", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError(f"Output already exists: {output}")
        write_observations(args.workspace.resolve(), args.guide, args.cases, args.annotations, args.findings, output)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"HAIscope: {exc}\n")


if __name__ == "__main__":
    main()
