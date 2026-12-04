"""Attach unverified model proposals to the unresolved parts of a feedback replay."""

import argparse
from pathlib import Path

from local_trial_request_log import verify_stage
from prepare_impact_development import TRAIN
from probe_toxic_premises import INSTRUCTION, parse_premises
from replay_diagnostic_selection import digest, encode, read
from replay_premise_feedback import replay
from reproduce_haiscope import DATA


FIELDS = {"speaker": "role", "specific_attack_reproduced": "reproduced",
          "independent_offense": "independent"}


def queue(workspace):
    data = workspace / DATA
    paths = {name: data / filename for name, filename in (
        ("protocol", "toxic-premise-feedback-protocol-v1.json"),
        ("answers", "toxic-premise-feedback-answers-v1.json"),
        ("replay", "toxic-premise-feedback-replay-v1.json"),
        ("probe", "ToxiCN-premise-probe-v1/result.json"),
        ("freeze", "ToxiCN-premise-probe-v1/freeze.json"),
    )}
    protocol, answers, saved, probe, freeze = (read(path) for path in paths.values())
    hashes = {name: digest(path.read_bytes()) for name, path in paths.items()}
    if hashes["freeze"] != probe["freeze_sha256"] or digest((workspace / TRAIN).read_bytes()) != freeze["source_sha256"]:
        raise ValueError("The automatic premise run differs from its freeze")
    baseline = replay(protocol["hypotheses"], protocol["cases"], answers.get, budget=saved["asked"])
    expected = {**baseline, "input_sha256": {paths[k].name: hashes[k] for k in ("protocol", "answers")}}
    if expected != saved:
        raise ValueError("The recorded feedback differs from replay")
    proposals, requests = {}, []
    for case_id in freeze["ids"]:
        spans = freeze["case_spans"][case_id]
        record = probe["records"][case_id]
        parsed = parse_premises(record["visible"], spans)
        if parsed != record["premises"]:
            raise ValueError(f"{case_id}: model premises differ from the saved parse")
        proposals[case_id] = parsed
        requests.append((case_id, {"messages": [{"role": "system", "content": INSTRUCTION},
                         {"role": "user", "content": "\n".join(f"[{n}] {span}"
                                                    for n, span in enumerate(spans, 1))}],
                         "temperature": 0, "seed": 42, "max_tokens": 224, "cache_prompt": False}))
    if verify_stage(paths["probe"].with_name("requests.jsonl"), requests, probe["records"]) != probe["request_audit"]:
        raise ValueError("The proof of exact requests differs")
    enriched = {i: {**a, "proposals": proposals.get(i.rsplit("-", 1)[-1], {})} for i, a in answers.items()}
    if replay(protocol["hypotheses"], protocol["cases"], enriched.get, budget=saved["asked"]) != baseline:
        raise ValueError("Unreviewed model proposals affected rule selection")
    unresolved = []
    for row in baseline["trace"]:
        if not row["unmet"]:
            continue
        auto = enriched[row["id"]]["proposals"]
        unresolved.append({
            "id": row["id"], "confirmed_facts": row["facts"],
            "published_label": row["label"],
            "missing_premises": [
                {"field": field, "required_for_test": row["required"][field],
                 "model_proposal": auto.get(FIELDS[field], {"value": "unknown", "quote": None})}
                for field in row["unmet"]
            ],
        })
    return {"scope": "development_review_queue_only", "remaining_candidates": baseline["remaining"],
            "unresolved": unresolved, "input_sha256": hashes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    raw = encode(queue(args.workspace.resolve()))
    if args.output.exists():
        if args.output.read_bytes() != raw:
            raise ValueError("Saved review queue differs from replay")
    else:
        with args.output.open("xb") as file:
            file.write(raw)


if __name__ == "__main__":
    main()
