"""Prepare a local feedback exercise and compile its collected rule versions."""

import argparse
from datetime import datetime, timezone
import html
import json
from pathlib import Path

from compile_guide_revision import workspace_path
from replay_diagnostic_selection import digest, encode, import_case, read, validate_signals


HERE = Path(__file__).resolve().parent
DATA = Path("50-实验/实验数据")
ARCHIVE = DATA / "2026-11-09-ToxiCN-SocialTC多模型诊断"
GUIDE = ARCHIVE / "guides/ToxiCN.md"
REVIEW = Path("50-实验/人工审核/逐题")
LIMIT_SECONDS = 1800


def freeze(workspace, output):
    guide = (workspace / GUIDE).read_bytes()
    guide_text = (workspace / GUIDE).read_text(encoding="utf-8-sig")
    signals_path = DATA / "ToxiCN-诊断选题-等预算-v1/signals.json"
    signals = read(workspace / signals_path)
    ids = ("ToxiCN-train-5455", "ToxiCN-train-5046", "ToxiCN-train-3161")
    sources = {case["id"]: case for case in read(workspace / ARCHIVE / "cases.json")}
    pool = {i: import_case(sources[i], (workspace / REVIEW / f"{i}.md").read_text(encoding="utf-8-sig")) for i in ids}
    selected = {i: signals[i] for i in ids if i in signals}
    validate_signals(selected, pool, guide_text)
    comparison = {
        "task": "ToxiCN",
        "status": "development_fixed_order_exercise",
        "guide": GUIDE.as_posix(),
        "guide_sha256": digest(guide),
        "seconds_per_condition": LIMIT_SECONDS,
        "conditions": ["B", "C"],
        "cases": [
            {"id": i, "text": pool[i]["text"],
             "reason": (next(row["reason"] for row in pool[i]["responses"] if row["request_id"] == selected[i]["request_id"])
                        if i in selected else None)}
            for i in ids
        ],
        "guidance": [
            {"id": i, "quote": signal["comment_span"], "reason": signal["reason_span"],
             "clause": signal["guide_span"], "prompt": signal["diagnosis"]}
            for i, signal in selected.items()
        ],
        "preserve": "检查 3161。作者转述了具体攻击时，仍应按旧指南核查整条评论包含的内容。",
        "inputs": {
            "cases": digest((workspace / ARCHIVE / "cases.json").read_bytes()),
            "signals": digest((workspace / signals_path).read_bytes()),
            "pages": {i: digest((workspace / REVIEW / f"{i}.md").read_bytes()) for i in ids},
        },
    }
    material = encode(comparison)
    page_data = json.dumps({**comparison, "packet_sha256": digest(material)}, ensure_ascii=False).replace("<", "\\u003c")
    template = (HERE / "feedback_comparison_form.html").read_text(encoding="utf-8")
    page = template.replace("<!-- GUIDE -->", html.escape(guide_text), 1).replace("/* PACKET */", page_data, 1)
    output.mkdir(parents=True, exist_ok=False)
    (output / "packet.json").write_bytes(material)
    (output / "review.html").write_bytes(page.encode("utf-8"))


def utc_time(value):
    date = datetime.fromisoformat(value)
    if date.utcoffset() != timezone.utc.utcoffset(None):
        raise ValueError("Authoring timestamps must be in UTC")
    return date


def validate_drafts(packet, answer, packet_sha):
    reviewer = answer["reviewer_id"].strip()
    if answer["packet_sha256"] != packet_sha or not reviewer or len(reviewer) > 80:
        raise ValueError("Drafts must identify a reviewer and the frozen packet")
    drafts = answer["drafts"]
    if [row["condition"] for row in drafts] != ["B", "C"]:
        raise ValueError("Expected B followed by C")
    limit = packet["seconds_per_condition"]
    prior_end = None
    case_ids = {row["id"] for row in packet["cases"]}
    for row in drafts:
        start = utc_time(row["started_at"])
        end = utc_time(row["ended_at"])
        elapsed = (end - start).total_seconds()
        seconds = row["seconds"]
        if (not 0 <= elapsed or (prior_end is not None and start < prior_end)
                or type(seconds) is not int or not 0 <= seconds <= limit or seconds > elapsed):
            raise ValueError(f"{row['condition']}: authoring order or self-reported active time is invalid")
        prior_end = end
        mode = row["policy_kind"]
        text, reason, sources = row["text"], row["reason"], row["source_ids"]
        scope = (row["trigger"], row["preserve"])
        if (mode not in ("clarification", "change", "no_edit") or not isinstance(text, str)
                or (mode == "no_edit") != (not text.strip()) or not isinstance(reason, str) or not reason.strip()
                or any(not isinstance(value, str) or bool(value.strip()) != (mode != "no_edit") for value in scope)
                or not isinstance(sources, list) or not all(isinstance(i, str) for i in sources)
                or len(set(sources)) != len(sources) or not set(sources) <= case_ids
                or (mode != "no_edit" and not sources)):
            raise ValueError(f"{row['condition']}: expected a rule disposition, scope, and valid source cases")
    return drafts


def compile_drafts(workspace, packet_path, drafts_path, output):
    packet_raw, draft_raw = packet_path.read_bytes(), drafts_path.read_bytes()
    packet, answer = json.loads(packet_raw), json.loads(draft_raw)
    if packet["status"] != "development_fixed_order_exercise":
        raise ValueError("Expected an identified development packet")
    guide = workspace_path(workspace, packet["guide"])
    if digest(guide.read_bytes()) != packet["guide_sha256"]:
        raise ValueError("The guide does not match the frozen packet")
    drafts = validate_drafts(packet, answer, digest(packet_raw))
    original = guide.read_text(encoding="utf-8-sig")
    prompts = {"A": original}
    versions = []
    parent_id = f"{packet['task']}-A-{packet['guide_sha256'][:12]}"
    for row in drafts:
        condition = row["condition"]
        text = row["text"].strip().replace("\r\n", "\n").replace("\r", "\n")
        prompts[condition] = original + "\n" + text if text else original
        if text:
            versions.append({
                "id": f"{packet['task']}-{condition}-{digest(draft_raw)[:12]}",
                "task": packet["task"], "condition": condition, "parent_id": parent_id,
                "policy_kind": row["policy_kind"], "text": text, "reason": row["reason"].strip(),
                "trigger": row["trigger"].strip(), "preserve": row["preserve"].strip(),
                "source_ids": row["source_ids"], "seconds": row["seconds"], "created_at": row["ended_at"],
            })
    report = {
        "status": packet["status"], "packet_sha256": digest(packet_raw), "drafts_sha256": digest(draft_raw),
        "reviewer_id": answer["reviewer_id"].strip(), "order": "B_then_C", "baseline_version_id": parent_id,
        "development_case_ids": [case["id"] for case in packet["cases"]],
        "authoring": [{k: row[k] for k in ("condition", "started_at", "ended_at", "seconds", "policy_kind",
                                           "reason", "source_ids")}
                      for row in drafts],
        "versions": versions, "prompt_sha256": {k: digest(v.encode("utf-8")) for k, v in prompts.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    for condition, prompt in prompts.items():
        (output / f"{condition}.md").write_bytes(prompt.encode("utf-8"))
    (output / "report.json").write_bytes(encode(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(required=True, dest="mode")
    prepare = modes.add_parser("freeze")
    apply = modes.add_parser("compile")
    for mode in (prepare, apply):
        mode.add_argument("workspace", type=Path)
        mode.add_argument("output", type=Path)
    for name in ("packet", "drafts"):
        apply.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "freeze":
            freeze(args.workspace.resolve(), args.output)
        else:
            compile_drafts(args.workspace.resolve(), args.packet, args.drafts, args.output)
    except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
