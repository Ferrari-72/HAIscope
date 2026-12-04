"""Replay saved guide-revision decisions across two development tasks."""

import argparse
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_policy_feedback import index, source_hashes
from replay_saved_policy_choices import reveal_choices
from reproduce_haiscope import DATA, SOCIAL_GUIDE, TRAIN
from score_attribution_pairs import score


def decide(*, remaining, regressions):
    if regressions:
        return "hold_for_regression_review"
    if remaining == 0:
        return "reconsider_candidates"
    if remaining is not None and remaining > 1:
        return "policy_boundary_unresolved"
    return "verification_required"


def policy_replay(workspace):
    directory = workspace / DATA / "SocialTC-边界反馈回放-v1"
    inputs = {"protocol": directory / "protocol.json", "answers": directory / "historical-feedback.json",
              "guide": workspace / SOCIAL_GUIDE}
    archived = read(directory / "saved-choice-replay-v1.json")
    protocol = read(inputs["protocol"])
    guide = inputs["guide"].read_text(encoding="utf-8-sig")
    if not protocol["guide_clauses"] or any(not clause.strip() or clause not in guide for clause in protocol["guide_clauses"]):
        raise ValueError("Policy clauses differ from the supplied guide")
    answers = {row["case_id"]: row for row in read(inputs["answers"])}
    if len(answers) != len(read(inputs["answers"])):
        raise ValueError("Duplicate IDs in the feedback bank")
    trace = reveal_choices(protocol, answers.get, max_questions=archived["max_questions"],
                           holdout_ids=archived["held_out_case_ids"])
    revealed = [row["revealed_answer"] for row in trace["questions"] if row["revealed_answer"] is not None]
    trace["input_sha256"] = {name: digest(path.read_bytes()) for name, path in inputs.items()}
    trace["input_sha256"]["revealed_sources"] = source_hashes(revealed, workspace)
    if trace != archived:
        raise ValueError("Replayed feedback differs from the saved trace")
    candidates = trace["remaining_candidates"]
    return {"task": "SocialTC", "diagnosis": "policy_boundary_candidate",
            "decision": decide(remaining=len(candidates), regressions=[]),
            "feedback": trace}


def regression_replay(workspace):
    directory = workspace / DATA / "ToxiCN-本地千问攻击证据小试-v1"
    paths = {name: directory / (name + ".json") for name in ("freeze", "old", "new", "preset")}
    freeze, old, new = (read(paths[name]) for name in ("freeze", "old", "new"))
    if (old["stage"], new["stage"]) != ("old", "new") or old["manifest"] != new["manifest"] or old["manifest"] != freeze["manifest"]:
        raise ValueError("The baseline and revision are not from the same frozen experiment")
    if digest(paths["old"].read_bytes()) != freeze["old_sha256"]:
        raise ValueError("The old run differs from the freeze")
    cohort = index(freeze["score_cases"], "frozen evaluation cases")
    full_ids = set(freeze["run_new"])
    unclear = set(freeze["uncertain"])
    if (cohort.keys() & unclear or cohort.keys() | unclear != full_ids
            or full_ids != old["records"].keys() or full_ids != new["records"].keys()):
        raise ValueError("The saved pair and frozen cases differ")

    def labels(run):
        return {i: run["records"][i]["label"] if run["records"][i]["status"] == "valid" else None for i in cohort}

    a, b = labels(old), labels(new)
    metrics = score(cohort.values(), a, b)
    regressions = [i for i, row in cohort.items()
                   if a[i] == row["expected"] and b[i] is not None and b[i] != a[i]]
    official = workspace / TRAIN
    corpus = read(official)
    reference = [{"id": i, "old": a[i], "new": b[i], "frozen_expected": cohort[i]["expected"],
                  "published_label": corpus[int(i)]["toxic"]} for i in regressions]
    return {"task": "ToxiCN", "diagnosis": "execution_intervention",
            "decision": decide(remaining=None, regressions=regressions),
            "frozen_expectation_source": freeze["expected_author"], "uncertain_ids": freeze["uncertain"],
            "score_by_stratum": metrics, "regressions": reference,
            "input_sha256": {name: digest(path.read_bytes()) for name, path in {**paths, "corpus": official}.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    result = {"scope": "archived_development_replay", "independent_holdout": False,
              "runs": [policy_replay(workspace), regression_replay(workspace)]}
    with args.output.open("xb") as file:
        file.write(encode(result))


if __name__ == "__main__":
    main()
