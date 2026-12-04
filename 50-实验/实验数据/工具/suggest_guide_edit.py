"""Turn confirmed decisions from a two-category protocol into a candidate edit."""

import json

from compile_guide_edits import apply_edits
from compile_guide_revision import require_text, workspace_path
from replay_diagnostic_selection import digest
from replay_policy_feedback import conditions_for


def impact_scope(audit, protocol, hashes, accepted, rules):
    if audit["protocol_sha256"] != hashes["protocol"] or audit["input_sha256"]["guide"] != hashes["guide"]:
        raise ValueError("Qualification audit does not match the protocol and guide")
    cases = {row["id"]: row for row in protocol["cases"]}
    categories = protocol["categories"]
    task = protocol.get("triage_source", {}).get("task")
    conditions = conditions_for(protocol)
    signals = {lane: {} for lane in ("trigger", "boundary", "preserve")}
    for row in audit["cases"]:
        case_id, consensus = row["id"], row["consensus"]
        fields = ("qualifications", "third_competitor", "function")
        if case_id not in cases or consensus != {key: cases[case_id][key] for key in fields}:
            raise ValueError("Qualification audit contains a different case assessment")
        if task is not None and cases[case_id].get("task") != task:
            continue
        qualifies = consensus["qualifications"]
        competitor, function = consensus["third_competitor"], consensus["function"]
        in_scope = all(qualifies[label] == "yes" for label in categories) and competitor == "no" and function in accepted
        other_function = function in conditions and function not in accepted
        for vote in row["reviewers"].values():
            if competitor == "yes" and vote["third_competitor"]["quotes"]:
                signals["boundary"].setdefault(case_id, []).extend(vote["third_competitor"]["quotes"])
            if in_scope:
                evidence = [quote for label in categories for quote in vote["qualifications"][label]["quotes"]]
                signals["trigger"].setdefault(case_id, []).extend(evidence + vote["function"]["quotes"])
            elif competitor == "yes" or "no" in qualifies.values() or other_function:
                evidence = [quote for label in categories if qualifies[label] == "no"
                            for quote in vote["qualifications"][label]["quotes"]]
                evidence += vote["third_competitor"]["quotes"] if competitor == "yes" else []
                evidence += vote["function"]["quotes"] if other_function else []
                if evidence:
                    signals["preserve"].setdefault(case_id, []).extend(evidence)

    def query(lane, fallback):
        return "\n".join(dict.fromkeys(quote for quotes in signals[lane].values() for quote in quotes)) or fallback

    patch = "\n".join(rules)
    return {"behavior": "\n".join(categories), "trigger": query("trigger", patch),
            "exceptions": query("boundary", "第三类竞争"),
            "preserve": query("preserve", "\n".join(protocol["guide_clauses"])),
            "patch": patch, "clauses": protocol["guide_clauses"],
            "retrieval_evidence": {lane: list(by_case) for lane, by_case in signals.items()}}


def suggest(workspace, protocol_path, feedback_path, guide_path, revision_id, *, scope_audit=None):
    from haiscope import load_policy_inputs

    require_text(revision_id, "Revision ID")
    workspace = workspace.resolve()
    protocol_path, feedback_path, guide_path = [workspace_path(workspace, path)
                                               for path in (protocol_path, feedback_path, guide_path)]
    protocol_raw, guide_raw = protocol_path.read_bytes(), guide_path.read_bytes()
    protocol = json.loads(protocol_raw)
    state, hashes = load_policy_inputs(workspace, protocol_path, feedback_path, guide_path)
    if hashes["protocol"] != digest(protocol_raw) or hashes["guide"] != digest(guide_raw):
        raise ValueError("Suggestion inputs changed during preparation")
    if state["outcome"] == "reconsider_candidates":
        raise ValueError("Reconsider the candidate policies before suggesting a guide edit")

    cases = {row["id"]: row for row in protocol["cases"]}
    accepted = {}
    for row in state["feedback_trace"]:
        if row["kind"] != "choose":
            continue
        case_id = row["case_id"]
        predictions = state["prediction_table"][case_id]
        if {predictions[name] for name in state["remaining_candidates"]} == {row["label"]}:
            accepted[cases[case_id]["function"]] = row["label"]
    if not accepted:
        raise ValueError("No confirmed choice has agreement among the remaining candidate policies")

    original = guide_raw.decode("utf-8")
    guide_lines = original.removeprefix("\ufeff").splitlines()
    anchor = next((clause for clause in protocol["guide_clauses"]
                   if clause in guide_lines and original.count(clause) == 1), None)
    if anchor is None:
        raise ValueError("A suggested edit requires a quoted clause on a unique guide line")
    categories = protocol["categories"]
    for label in categories:
        require_text(label, "Category")
        if label.splitlines() != [label]:
            raise ValueError("Category names must fit on one line")
    separator = "\r\n" if "\r\n" in original else "\n"
    task = protocol.get("triage_source", {}).get("task")
    if task is not None:
        require_text(task, "Task")
        if task.splitlines() != [task]:
            raise ValueError("Task name must fit on one line")
    prefix = f"在「{task}」任务中，" if task is not None else ""
    rules = [f"- {prefix}同时符合「{categories[0]}」和「{categories[1]}」、无第三类竞争，且{phrase}时，标为「{accepted[key]}」。"
             for key, phrase in conditions_for(protocol).items() if key in accepted]
    edit = {"anchor": anchor, "replacement": anchor + separator * 2 + separator.join(rules) + separator}
    apply_edits(original, [edit])
    evidence = {path.relative_to(workspace).as_posix(): hashes[key]
                for key, path in (("protocol", protocol_path), ("feedback", feedback_path))}
    for source, sha256 in hashes["human_sources"].items():
        evidence[workspace_path(workspace, source).relative_to(workspace).as_posix()] = sha256
    scope = {}
    if scope_audit is not None:
        path = workspace_path(workspace, scope_audit)
        raw = path.read_bytes()
        scope["impact_scope"] = impact_scope(json.loads(raw), protocol, hashes, accepted, rules)
        evidence[path.relative_to(workspace).as_posix()] = digest(raw)
    return {"revision_id": revision_id, "guide": guide_path.relative_to(workspace).as_posix(),
            "guide_sha256": hashes["guide"], "edits": [edit],
            "evidence": [{"path": path, "sha256": sha256} for path, sha256 in evidence.items()], **scope}
