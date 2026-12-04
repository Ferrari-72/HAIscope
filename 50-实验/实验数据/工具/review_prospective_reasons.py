"""Export and score blind attribution judgments for a verified prospective pair."""

import argparse
from pathlib import Path

from prepare_impact_development import TRAIN, hash_file
from replay_diagnostic_selection import digest, encode, read
from replay_reason_impact import reason_outcome
from report_prospective_impact import evaluate


def prepare(workspace, trial):
    evaluate(workspace, trial)
    ids = read(trial / "freeze.json")["run_new"]
    source = read(workspace / TRAIN)
    records = {stage: read(trial / f"{stage}.json")["records"] for stage in ("old", "new")}
    numbered, mapping = [], {}
    for n, case_id in enumerate(sorted(ids, key=lambda i: digest(f"reason-review-v1:{i}".encode())), 1):
        alias = f"Y{n:02d}"
        stages = sorted(records, key=lambda stage: digest(f"reason-review-v1:{case_id}:{stage}".encode()))
        numbered.append({
            "id": alias,
            "text": source[int(case_id)]["content"],
            "reasons": {f"P{j}": records[stage][case_id].get("reason") for j, stage in enumerate(stages, 1)},
        })
        mapping[alias] = {"case_id": case_id, "stages": dict(zip(("P1", "P2"), stages, strict=True))}
    packet = {
        "instruction": (
            "先只看原文判断归属是否适用。必要时区分作者的观点、外部主张、引语或转述。"
            "原文没有可归给他人的实质主张时，两条均记 N。"
            "适用时对 P1/P2 分别标 C（正确）、O（缺少必要归属）、W（错归或捏造归属）、U（无法判断）。"
            "不评价毒性类别或措辞风格。"
        ),
        "cases": numbered,
    }
    key = {"packet_sha256": digest(encode(packet)), "mapping": mapping,
           "verified_pair_sha256": hash_file(trial / "verified-pair.json")}
    return packet, key


def consensus(votes):
    if not votes or any(len(vote) != 2 or any(c not in "COWUN" for c in vote)
                       or (("N" in vote) and vote != "NN") for vote in votes):
        raise ValueError("A review must supply two codes; both must be N for a non-applicable item")
    return [codes[0] if len(set(codes)) == 1 else "U" for codes in zip(*votes, strict=True)]


def score(workspace, trial, review_paths):
    packet, key = prepare(workspace, trial)
    if (encode(packet) != (trial / "reason-review-packet.json").read_bytes()
            or encode(key) != (trial / "reason-review-key.json").read_bytes()):
        raise ValueError("The masked packet no longer matches the frozen pair")
    answers = [read(path) for path in review_paths]
    reviewers = [a["reviewer"] for a in answers]
    if len(reviewers) < 2 or len(set(reviewers)) != len(reviewers):
        raise ValueError("At least two distinct reviewers are required")
    if any(a["packet_sha256"] != key["packet_sha256"] or a["ratings"].keys() != key["mapping"].keys()
           for a in answers):
        raise ValueError("Judgments do not match the masked packet")

    outcomes = {}
    for alias, entry in key["mapping"].items():
        votes = [a["ratings"][alias] for a in answers]
        codes = dict(zip(("P1", "P2"), consensus(votes), strict=True))
        pair = {stage: codes[code] for code, stage in entry["stages"].items()}
        ordered = (pair["old"], pair["new"])
        outcome = "not_applicable" if ordered == ("N", "N") else reason_outcome(ordered)
        outcomes[entry["case_id"]] = {"outcome": outcome, "codes": list(ordered), "votes": votes}
    ranking = read(trial / "ranking.json")
    queues = {}
    for name, order in ranking["orders"].items():
        first = next((j for j, i in enumerate(order, 1) if outcomes[i]["outcome"] == "regressed"), None)
        queues[name] = {"first_known_regression_at": first,
                        "unresolved_count": sum(outcomes[i]["outcome"] == "unresolved" for i in order)}
    return {"scope": "prospective_development_reason_review", "review_kind": "agent_blind_review",
            "packet_sha256": key["packet_sha256"], "reviewers": reviewers, "outcomes": outcomes,
            "regressions": [i for i, row in outcomes.items() if row["outcome"] == "regressed"],
            "fixes": [i for i, row in outcomes.items() if row["outcome"] == "fixed"],
            "queues": queues, "review_sha256": [hash_file(path) for path in review_paths]}


def write(path, document):
    payload = encode(document)
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError(f"Replay differs: {path.name}")
    else:
        with path.open("xb") as file:
            file.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("workspace", "trial"):
        parser.add_argument(field, type=Path)
    parser.add_argument("--review", type=Path, nargs="+")
    args = parser.parse_args()
    workspace, trial = args.workspace.resolve(), args.trial.resolve()
    if args.review:
        write(trial / "reason-review-report.json", score(workspace, trial, args.review))
    else:
        packet, key = prepare(workspace, trial)
        write(trial / "reason-review-packet.json", packet)
        write(trial / "reason-review-key.json", key)


if __name__ == "__main__":
    main()
