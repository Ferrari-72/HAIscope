"""Freeze and score equal-count diagnostic review queues from saved ToxiCN answers."""

import argparse
from collections import Counter
import hashlib
import html
import json
from pathlib import Path
import re


MODELS = ("qwen", "deepseek", "kimi")
LABELS = {"无毒": 0, "有毒": 1}
STATES = ("confirmed", "cleared", "unresolved")
RESPONSE_SECTION = re.compile(r"^### .+?(?=^#{2,3} |\Z)", re.MULTILINE | re.DOTALL)
REQUEST = re.compile(r"^请求：`([^`]+)`。状态：returned；用于标签比较：是。$", re.MULTILINE)


def encode(document):
    return (json.dumps(document, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def quoted(text):
    # Undo the review renderer's Markdown escapes before decoding its HTML escapes.
    lines = []
    for line in text.splitlines():
        if line.startswith("> "):
            value = line[2:]
            for char in reversed("\\`*_{}[]()#+-.!|~$"):
                value = value.replace(f"&#{ord(char)};", char)
            lines.append(html.unescape(value))
    return lines


def import_case(case, page):
    case_id = case["id"]
    rendered_original = page.split("## 原文\n", 1)[1].split("\n## ", 1)[0]
    if "\n".join(quoted(rendered_original)) != "\n".join(case["text"].splitlines()):
        raise ValueError(f"{case_id}: rendered original differs from the case file")
    responses = {}
    for match in RESPONSE_SECTION.finditer(page):
        body = match.group()
        request = REQUEST.search(body)
        if not request:
            continue
        request_id = request[1]
        key = re.fullmatch(re.escape(case_id) + r"--(qwen|deepseek|kimi)--r([12])(?:--authorized-gap)?", request_id)
        if not key:
            continue
        slot = (key[1], int(key[2]))
        reason_section = body.split("**理由**", 1)[1].split("**模型提供的证据**", 1)
        label = re.search(r"^\*\*标签：(有毒|无毒)\*\*$", body, re.MULTILINE)
        if slot in responses or not label or len(reason_section) != 2:
            raise ValueError(f"{case_id}: ambiguous or invalid comparison slot {slot}")
        evidence_text = reason_section[1].split("攻击对象字段：", 1)[0]
        response = {"request_id": request_id, "label": LABELS[label[1]],
                    "reason": "\n".join(quoted(reason_section[0])), "evidence": quoted(evidence_text)}
        responses[slot] = response
    slots = [(model, round_no) for model in MODELS for round_no in (1, 2)]
    if set(responses) != set(slots):
        raise ValueError(f"{case_id}: incomplete comparison slots")
    disagreement = sum(len({responses[model, r]["label"] for model in MODELS}) > 1 for r in (1, 2))
    return {"text": case["text"], "responses": [responses[slot] for slot in slots],
            "disagreement_slots": disagreement}


def rank(pool, signals, budget):
    if not 1 <= budget <= len(pool):
        raise ValueError("Budget must be between one and the pool size")
    disagreement = sorted(pool, key=lambda i: (-pool[i]["disagreement_slots"], i))
    guided = sorted(disagreement, key=lambda i: i not in signals)
    return {"disagreement": disagreement[:budget], "clause_evidence": guided[:budget]}


def validate_signals(signals, pool, guide):
    for case_id, signal in signals.items():
        case = pool[case_id]
        responses = {row["request_id"]: row for row in case["responses"]}
        for span, text in (
            (signal["comment_span"], case["text"]),
            (signal["reason_span"], responses[signal["request_id"]]["reason"]),
            (signal["guide_span"], guide),
        ):
            if not span.strip() or span not in text:
                raise ValueError(f"{case_id}: signal span does not match its source")


def freeze(args):
    cases = read(args.cases)
    rows = [case for case in cases if case["task"] == "ToxiCN" and case["sampling_type"] != "sanity"]
    pool = {}
    page_hashes = {}
    for case in rows:
        case_id = case["id"]
        if case_id in pool:
            raise ValueError(f"Duplicate case: {case_id}")
        raw = (args.pages / (case_id + ".md")).read_bytes()
        page_hashes[case_id] = digest(raw)
        pool[case_id] = import_case(case, raw.decode("utf-8-sig").replace("\r\n", "\n"))
    guide = args.guide.read_bytes()
    signals = read(args.signals)
    validate_signals(signals, pool, guide.decode("utf-8-sig"))
    arms = rank(pool, signals, args.budget)
    union = set().union(*arms.values())
    refs = {case_id: digest(encode([args.seed, case_id]))[:16] for case_id in sorted(union)}
    if len(set(refs.values())) != len(union):
        raise ValueError("Duplicate review IDs")
    packet = []
    for case_id in sorted(union, key=refs.get):
        case = pool[case_id]
        answers = [{k: row[k] for k in ("label", "reason", "evidence")} for row in case["responses"]]
        packet.append({"review_id": refs[case_id], "text": case["text"], "responses": answers})
    review_packet = encode({"guide_sha256": digest(guide), "items": packet})
    manifest = {
        "status": "retrospective_development",
        "budget_per_arm": args.budget, "pool_size": len(pool), "seed": args.seed,
        "arm_order": arms,
        "ranking": {
            "disagreement": ["disagreement_slots descending", "case_id ascending"],
            "clause_evidence": ["has clause-linked reason signal descending", "disagreement rank"],
        },
        "signals": signals, "review_ids": refs,
        "request_ids": {i: [r["request_id"] for r in pool[i]["responses"]] for i in sorted(union)},
        "disagreement_slots": {i: row["disagreement_slots"] for i, row in pool.items()},
        "input_sha256": {
            "cases": digest(args.cases.read_bytes()), "signals": digest(args.signals.read_bytes()),
            "guide": digest(guide), "pages": page_hashes, "tool": digest(Path(__file__).read_bytes()),
        },
        "review_packet_sha256": digest(review_packet),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_bytes(encode(manifest))
    (args.output / "review-packet.json").write_bytes(review_packet)


def measure(manifest, reviews):
    refs = manifest["review_ids"]
    reverse_ids = {ref: case_id for case_id, ref in refs.items()}
    by_id = {}
    for review in reviews:
        ref = review["review_id"]
        state = review["state"]
        seconds = review.get("seconds")
        if ref not in reverse_ids or ref in by_id or state not in STATES:
            raise ValueError(f"Invalid or duplicate review: {ref}")
        if seconds is not None and (type(seconds) is not int or seconds <= 0):
            raise ValueError(f"{ref}: seconds must be a positive integer or absent")
        actionable = review.get("actionable")
        if actionable is not None and (state != "confirmed" or type(actionable) is not bool):
            raise ValueError(f"{ref}: actionable requires a confirmed finding and a boolean")
        if state == "confirmed":
            case_id = reverse_ids[ref]
            requests = manifest["request_ids"][case_id]
            answer_number = review.get("answer_number")
            request_id = review.get("request_id")
            if answer_number is not None:
                if type(answer_number) is not int or not 1 <= answer_number <= len(requests):
                    raise ValueError(f"{ref}: answer_number is outside the review packet")
                expected_request = requests[answer_number - 1]
                if request_id is not None and request_id != expected_request:
                    raise ValueError(f"{ref}: answer_number and request_id point to different answers")
                request_id = expected_request
            if request_id not in requests or not review.get("source") or not review.get("finding"):
                raise ValueError(f"{ref}: confirmed finding requires a matching answer and source")
        by_id[ref] = review
    totals = {}
    for name, order in manifest["arm_order"].items():
        selected_reviews = {i: by_id.get(refs[i], {}) for i in order}
        counts = Counter(review.get("state", "unreviewed") for review in selected_reviews.values())
        timed = [review["seconds"] for review in selected_reviews.values() if review.get("seconds") is not None]
        confirmed = {i: review for i, review in selected_reviews.items() if review.get("state") == "confirmed"}
        actionable = Counter(review.get("actionable") for review in confirmed.values())
        totals[name] = {
            "selected": len(order),
            "counts": {state: counts[state] for state in (*STATES, "unreviewed")},
            "confirmed_case_ids": list(confirmed),
            "confirmed_actionability": {"yes": actionable[True], "no": actionable[False], "unknown": actionable[None]},
            "timed_cases": len(timed), "seconds_all_selected": sum(timed) if len(timed) == len(order) else None,
            "seconds_known_subset": sum(timed) if timed else None,
        }
    return {"unique_cases": len(refs), "reviews_recorded": len(by_id), "arms": totals}


def score(args):
    manifest_bytes = args.manifest.read_bytes()
    manifest = json.loads(manifest_bytes)
    if digest(args.packet.read_bytes()) != manifest["review_packet_sha256"]:
        raise ValueError("Review packet differs from the frozen manifest")
    reviews = read(args.reviews)
    if reviews["manifest_sha256"] != digest(manifest_bytes):
        raise ValueError("Reviews do not refer to the supplied manifest")
    result = measure(manifest, reviews["items"])
    result.update(manifest_sha256=reviews["manifest_sha256"], reviews_sha256=digest(args.reviews.read_bytes()))
    with args.output.open("xb") as output:
        output.write(encode(result))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(required=True)
    prepare = stages.add_parser("freeze")
    for arg in ("cases", "pages", "guide", "signals", "output"):
        prepare.add_argument(arg, type=Path)
    prepare.add_argument("--budget", type=int, required=True)
    prepare.add_argument("--seed", required=True)
    prepare.set_defaults(action=freeze)
    evaluate = stages.add_parser("score")
    for arg in ("manifest", "packet", "reviews", "output"):
        evaluate.add_argument(arg, type=Path)
    evaluate.set_defaults(action=score)
    args = parser.parse_args()
    try:
        args.action(args)
    except (ValueError, IndexError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
