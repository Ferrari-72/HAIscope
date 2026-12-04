"""Build a self-contained local review form for one frozen diagnostic packet."""

import argparse
import html
import json
from pathlib import Path

from replay_diagnostic_selection import digest


def build(manifest_path, packet_path, guide_path):
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest)
    packet_bytes = packet_path.read_bytes()
    guide = guide_path.read_bytes()
    if digest(packet_bytes) != manifest["review_packet_sha256"]:
        raise ValueError("Review packet differs from the frozen manifest")
    packet = json.loads(packet_bytes)
    if digest(guide) != packet["guide_sha256"] or packet["guide_sha256"] != manifest["input_sha256"]["guide"]:
        raise ValueError("Guide differs from the frozen review packet")
    reverse_ids = {ref: case_id for case_id, ref in manifest["review_ids"].items()}
    items = packet["items"]
    if not items or len(items) != len(reverse_ids) or {row["review_id"] for row in items} != reverse_ids.keys():
        raise ValueError("Packet IDs differ from the frozen manifest")
    safe_items = []
    for row in items:
        ref = row["review_id"]
        responses = row["responses"]
        if not responses or len(responses) != len(manifest["request_ids"][reverse_ids[ref]]):
            raise ValueError(f"{ref}: answer count differs from the frozen manifest")
        safe_items.append({"review_id": ref, "text": row["text"], "responses": [
            {"label": response["label"], "reason": response["reason"], "evidence": response["evidence"]}
            for response in responses
        ]})
    form_data = {
        "manifest_sha256": digest(raw_manifest),
        "historical": manifest["status"] == "retrospective_development",
        "items": safe_items,
    }
    payload = json.dumps(form_data, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("diagnostic_review_form.html").read_text(encoding="utf-8")
    return template.replace("/* REVIEW_DATA */", payload, 1).replace(
        "<!-- GUIDE -->", html.escape(guide.decode("utf-8-sig")), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "packet", "guide", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        page = build(args.manifest, args.packet, args.guide)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(page)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
