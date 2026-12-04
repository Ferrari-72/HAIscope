"""Prepare one local question and record a separately supplied human answer."""

import argparse
import json
from pathlib import Path

from compile_guide_revision import require_text, workspace_path
from replay_diagnostic_selection import digest, encode
from replay_policy_feedback import DEFER_RULE, reference_label, replay, source_hashes


def build_question(workspace, protocol, feedback, guide, cases):
    from haiscope import plan_feedback

    planned = plan_feedback(workspace.resolve(), protocol, feedback, guide)
    protocol_raw, cases_raw = protocol.read_bytes(), cases.read_bytes()
    if digest(protocol_raw) != planned["input_sha256"]["protocol"]:
        raise ValueError("Policy protocol changed while preparing the boundary question")
    case_id = planned["next_question"]
    question = None
    if case_id is not None:
        if planned["gate_by_case"][case_id] != "applicable":
            raise ValueError(f"{case_id}: boundary prerequisites are unresolved")
        source_cases = json.loads(cases_raw)
        if not isinstance(source_cases, list):
            raise ValueError("Cases must be an array of source records")
        texts = {}
        for row in source_cases:
            require_text(row["id"], "Source case ID")
            require_text(row["text"], f"{row['id']}: source text")
            if row["id"] in texts:
                raise ValueError(f"{row['id']}: duplicate source case ID")
            texts[row["id"]] = row["text"]
        if case_id not in texts:
            raise ValueError(f"{case_id}: selected boundary case is missing its source text")
        document = json.loads(protocol_raw)
        case = next(row for row in document["cases"] if row["id"] == case_id)
        question = {"id": case_id, "text": texts[case_id], "guide_clauses": document["guide_clauses"],
                    "prerequisites": {key: case[key] for key in ("qualifications", "third_competitor", "function")},
                    "options": [{"kind": option["kind"], **({"label": option["label"]} if "label" in option else {})}
                                for option in planned["next_question_options"]]}
        if "conditions" in document:
            question["condition_description"] = document["conditions"][case["function"]]
    packet = {"scope": "local_human_feedback_question", "status": "question_ready" if question else "no_question",
              "plan_status": planned["status"], "question": question,
              "input_sha256": {**planned["input_sha256"], "cases": digest(cases_raw)}}
    return {**packet, "packet_sha256": digest(encode(packet))}


def write_result(output, result):
    with output.open("xb") as stream:
        stream.write(encode(result))
    return result


def prepare_question(workspace, protocol, feedback, guide, cases, output):
    return write_result(output, build_question(workspace, protocol, feedback, guide, cases))


def human_entry(current, answer):
    question = current["question"]
    submitted = json.loads(answer.read_bytes())
    if submitted["packet_sha256"] != current["packet_sha256"]:
        raise ValueError("The answer refers to a different feedback packet")
    reviewer, kind, label = submitted["reviewer_id"], submitted["kind"], submitted.get("label")
    require_text(reviewer, "Reviewer ID")
    if not any(option["kind"] == kind and option.get("label") == label for option in question["options"]):
        raise ValueError("The selected option was not offered in the boundary question")
    accepted = submitted.get("accepted_both_categories")
    if kind in ("choose", DEFER_RULE) and accepted is not True:
        raise ValueError("Confirm the dual-qualification premise before choosing or deferring the rule")
    if accepted is not None and type(accepted) is not bool:
        raise ValueError("Dual-qualification confirmation must be true, false or null")
    record = {key: submitted["record"][key] for key in ("path", "excerpt")}
    require_text(record["path"], "Human review file")
    require_text(record["excerpt"], "Human review excerpt")
    entry = {"case_id": question["id"], "kind": kind, "reviewer_id": reviewer,
             "packet_sha256": current["packet_sha256"], "record": record,
             "text_sha256": digest(question["text"].encode("utf-8"))}
    for key in ("label", "accepted_both_categories", "seconds"):
        if key in submitted:
            entry[key] = submitted[key]
    return entry


def reference_entry(workspace, current, answer):
    question = current["question"]
    location = workspace_path(workspace, answer)
    raw = location.read_bytes()
    text_hash = digest(question["text"].encode("utf-8"))
    label = reference_label(raw, question["id"], text_hash)
    if not any(option["kind"] == "choose" and option["label"] == label for option in question["options"]):
        raise ValueError("The reference label was not offered in the boundary question")
    return {"case_id": question["id"], "kind": "choose", "label": label, "accepted_both_categories": True,
            "packet_sha256": current["packet_sha256"], "source_kind": "existing_reference",
            "record": {"path": location.relative_to(workspace).as_posix(), "sha256": digest(raw),
                       "text_sha256": text_hash}}


def append_feedback(workspace, protocol, feedback, guide, cases, packet, answer, output, *, from_reference=False):
    workspace = workspace.resolve()
    current = build_question(workspace, protocol, feedback, guide, cases)
    if json.loads(packet.read_bytes()) != current:
        raise ValueError("The feedback packet differs from the current question or inputs")
    if current["question"] is None:
        raise ValueError("There is no boundary question to answer")
    entry = reference_entry(workspace, current, answer) if from_reference else human_entry(current, answer)
    protocol_raw, feedback_raw, guide_raw = (path.read_bytes() for path in (protocol, feedback, guide))
    hashes = current["input_sha256"]
    if any(digest(raw) != hashes[name] for name, raw in (("protocol", protocol_raw), ("feedback", feedback_raw),
                                                        ("guide", guide_raw), ("cases", cases.read_bytes()))):
        raise ValueError("Boundary inputs changed while recording the answer")
    updated = [*json.loads(feedback_raw), entry]
    sources = source_hashes(updated, workspace)
    if any(sources[path] != expected for path, expected in hashes["human_sources"].items()):
        raise ValueError("Historic human feedback evidence changed while recording the answer")
    replay(json.loads(protocol_raw), updated)
    return write_result(output, updated)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    prepare = subcommands.add_parser("prepare", help="Generate the next eligible local question")
    append = subcommands.add_parser("append", help="Validate and append a supplied answer")
    shared = ("workspace", "protocol", "feedback", "guide", "cases")
    for command, extra in ((prepare, ("output",)), (append, ("packet", "answer", "output"))):
        for name in (*shared, *extra):
            command.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        common = tuple(getattr(args, name) for name in shared)
        if args.command == "prepare":
            prepare_question(*common, args.output)
        else:
            append_feedback(*common, args.packet, args.answer, args.output)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
