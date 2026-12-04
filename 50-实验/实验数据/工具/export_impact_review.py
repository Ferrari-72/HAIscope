"""Export the frozen blind review packet as a local timed review page."""

import argparse
import json
from pathlib import Path

from prepare_impact_development import REVISION
from compile_guide_revision import workspace_path
from replay_diagnostic_selection import digest, read
from score_impact_development import load_cohort


def page(workspace, trial):
    _, cases, _, hashes = load_cohort(workspace, trial)
    guide = workspace / read(workspace / REVISION)["guide"]
    data = {"packet_sha256": hashes["packet"], "guide": guide.read_text(encoding="utf-8-sig"),
            "cases": [{"review_id": ref, "text": text} for ref, (_, text) in cases.items()]}
    return render(data)


def masked_page(workspace, packet_path):
    raw = packet_path.read_bytes()
    packet = json.loads(raw)
    guide = workspace_path(workspace, packet["guide_file"]).read_bytes()
    if digest(guide) != packet["guide_sha256"]:
        raise ValueError("The old guide differs from the masked packet")
    cases = packet["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("The masked packet needs distinct case IDs")
    return render({"packet_sha256": digest(raw), "guide": guide.decode("utf-8-sig"),
                   "cases": [{"review_id": case["id"], "text": case["text"]} for case in cases]})


def render(data):
    body = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("impact_review_form.html").read_text(encoding="utf-8")
    return template.replace("/* PACKET */", body, 1).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--masked-packet", action="store_true", help="read a masked packet file instead of a trial directory")
    args = parser.parse_args()
    try:
        exporter = masked_page if args.masked_packet else page
        rendered = exporter(args.workspace.resolve(), args.trial)
        with args.output.open("xb") as handle:
            handle.write(rendered)
    except (KeyError, IndexError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
