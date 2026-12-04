"""Replay diagnosis routing from verified development observations."""

import argparse
from pathlib import Path

from compile_guide_revision import workspace_path
from replay_diagnostic_selection import digest, encode, read
from replay_premise_feedback import replay as replay_premises
from reproduce_haiscope import ARCHIVE, DATA
from replay_revision_workflow import policy_replay


ROUTING_FIELDS = ("guide_resolution", "execution_mismatch")


def correction_route(*, unsupported_claim, competing_rules, reference_conflict,
                     guide_resolution="unresolved", execution_mismatch=None):
    if guide_resolution not in ("explicit", "missing", "unresolved"):
        raise ValueError("guide_resolution must be explicit, missing or unresolved")
    if execution_mismatch is not None and type(execution_mismatch) is not bool:
        raise ValueError("execution_mismatch must be true, false or null")
    if reference_conflict is True:
        return "review_reference"
    if guide_resolution == "unresolved" or (guide_resolution == "explicit" and competing_rules is True):
        return "review_guide_resolution"
    if guide_resolution == "missing":
        return "seek_policy_decision"
    if execution_mismatch is True or unsupported_claim is True:
        return "propose_execution_revision"
    return "review_execution_evidence"


def diagnose(*, unsupported_claim, competing_rules, reference_conflict):
    observations = (
        (unsupported_claim, "execution_error_candidate"),
        (competing_rules, "policy_boundary_candidate"),
        (reference_conflict, "reference_needs_review"),
    )
    if any(value is not None and type(value) is not bool for value, _ in observations):
        raise ValueError("Each observation is true, false or unresolved")
    return [kind for value, kind in observations if value] or ["insufficient_evidence"]


def toxic_premise_observations(workspace):
    data = workspace / DATA
    contrast = data / "toxic-reporting-contrast-freeze-v1.json"
    protocol = data / "toxic-premise-feedback-protocol-v1.json"
    answers = data / "toxic-premise-feedback-answers-v1.json"
    saved = data / "toxic-premise-feedback-replay-v1.json"
    reference = workspace / ARCHIVE / "references-local-only.json"
    specification, bank = read(protocol), read(answers)
    if specification["source_sha256"] != digest(contrast.read_bytes()):
        raise ValueError("The contrast premises differ from the freeze")
    labels = {row["id"]: row["toxic"] for row in read(reference) if row["task"] == "ToxiCN"}
    result = replay_premises(specification["hypotheses"], specification["cases"], bank.get, budget=2)
    result["input_sha256"] = {path.name: digest(path.read_bytes()) for path in (protocol, answers)}
    if encode(result) != saved.read_bytes():
        raise ValueError("ToxiCN premise replay differs from the archived trace")

    entries, hashes = [], {}
    for row in result["trace"]:
        i = row["id"]
        answer = bank[i]
        if i not in labels or labels[i] != answer["label"] or digest(reference.read_bytes()) != answer["label_source_sha256"]:
            raise ValueError(f"{i}: published label provenance differs")
        human_speaker_source = i.endswith("-5455")
        path = workspace_path(workspace, answer["facts_source"]) if human_speaker_source else contrast
        if digest(path.read_bytes()) != answer["facts_source_sha256"]:
            raise ValueError(f"{i}: premise source differs")
        if human_speaker_source and (
            "5455 选 A（归属读反）" not in path.read_text(encoding="utf-8-sig")
            or answer["facts"] != {"speaker": "questioned_interlocutor"}
        ):
            raise ValueError(f"{i}: archived human confirmation does not support the encoded fact")
        signals = {"unsupported_claim": True if human_speaker_source else None,
                   "competing_rules": None, "reference_conflict": None}
        diagnoses = diagnose(**signals)
        if row["unmet"]:
            diagnoses = [d for d in diagnoses if d != "insufficient_evidence"] + ["reference_needs_review"]
        entries.append({
            "task": "ToxiCN", "cases": [i],
            "diagnoses": diagnoses,
            "confirmed_execution_fact": answer["facts"] if human_speaker_source else None,
            "premise_provenance": "recorded_human_feedback" if human_speaker_source else "development_source_review",
            "reference_status": "label_cannot_resolve_missing_premises" if row["unmet"] else "published_label",
            "policy_feedback": row["outcome"], "unmet_policy_premises": row["unmet"],
        })
        hashes[path.relative_to(workspace).as_posix()] = digest(path.read_bytes())
    hashes.update({path.relative_to(workspace).as_posix(): digest(path.read_bytes())
                   for path in (protocol, answers, saved, reference)})
    return entries, hashes


def replay(workspace, *, include_toxic_premises=False):
    data = workspace / DATA
    paths = {
        "social_execution": data / "SocialTC-local-4b-scope-v2/feedback-experience-after-v1.json",
        "social_assisted": data / "SocialTC-QA-guide-boundary-v2/evidence-probe-report.json",
        "toxic_attribution": data / "ToxiCN-impact-prospective-shared-v1/reason-impact-full-pool-v1.json",
        "toxic_reference": data / "ToxiCN-impact-prospective-shared-v1/cross-agent-blind-review-v1.json",
    }
    manual, assisted, attribution, references = (read(path) for path in paths.values())
    social = policy_replay(workspace)["feedback"]
    anchor = next(row for row in manual["rows"] if row["id"] == "0944")

    def entry(task, ids, description, *, unsupported_claim=None, competing_rules=None, reference_conflict=None):
        observations = {"unsupported_claim": unsupported_claim, "competing_rules": competing_rules,
                        "reference_conflict": reference_conflict}
        return {"task": task, "cases": ids, "observation": description,
                "signals": observations, "diagnoses": diagnose(**observations)}

    boundary = social["applied_feedback_count"] > 0 and len(social["remaining_candidates"]) > 1
    toxic_reason = set.intersection(*(set(row["regressed_ids"]) for row in attribution["models"].values()))
    toxic_unresolved = references["unresolved_ids"]
    entries = [
        entry("SocialTC", ["0944"], "The recorded reasoning audit found a source-role inference that the text does not support.",
              unsupported_claim=anchor["diagnosis"] == "execution_error_candidate"),
        entry("SocialTC", [row["case_id"] for row in social["questions"]],
              "Saved choices narrowed the candidate set; multiple rules remain compatible with the revealed answers.",
              competing_rules=boundary),
        entry("SocialTC", [row["id"] for row in manual["rows"] if row["diagnosis"] == "reference_unresolved"],
              "The saved annotator votes did not adjudicate these cases.",
              reference_conflict=any(row["diagnosis"] == "reference_unresolved" for row in manual["rows"])),
        entry("ToxiCN", sorted(toxic_reason & set(toxic_unresolved)),
              "Both tested Agents have a reason regression on a case whose blind label judgments did not agree. "
              "A reason failure and uncertainty about the correct label can coexist.",
              unsupported_claim=bool(toxic_reason),
              reference_conflict=bool(toxic_reason & set(toxic_unresolved))),
    ]
    result = {
        "scope": "diagnosis_routing_from_curated_development_observations",
        "observations": entries,
        "direct_support": {"social_candidate_ids": social["remaining_candidates"],
                           "social_assisted_fix_ids": assisted["fixed_ids"],
                           "toxic_shared_reason_regression_ids": sorted(toxic_reason)},
        "input_sha256": {**{name: digest(path.read_bytes()) for name, path in paths.items()},
                         "replayed_policy_feedback": digest(encode(social))},
    }
    if include_toxic_premises:
        added, hashes = toxic_premise_observations(workspace)
        result["observations"].extend(added)
        result["input_sha256"].update(hashes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--include-toxic-premises", action="store_true")
    args = parser.parse_args()
    result = encode(replay(args.workspace.resolve(), include_toxic_premises=args.include_toxic_premises))
    if args.output.exists():
        if args.output.read_bytes() != result:
            raise ValueError("Saved routing report differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(result)


if __name__ == "__main__":
    main()
