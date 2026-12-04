"""Compare frozen impact queues under equal retest counts and recorded human time."""

import argparse
import re
from pathlib import Path

from prepare_impact_development import REVISION, TRAIN
from replay_diagnostic_selection import digest, encode, read
from replay_diagnostic_time import prefix_at_budget
from replay_regression_selection import curve


DEFAULT_BUDGETS = (180, 360, 600)


def binary(label):
    return type(label) is int and label in (0, 1)


def validate_reviews(answer, review_cases, packet_sha256):
    reviewer = answer["reviewer_id"]
    if (not isinstance(reviewer, str) or not reviewer.strip() or len(reviewer.strip()) > 80
            or answer["packet_sha256"] != packet_sha256):
        raise ValueError("Supply an identified review of the frozen packet")
    reviews, seen = {}, set()
    for row in answer["reviews"]:
        ref = row["review_id"]
        if ref in seen or ref not in review_cases:
            raise ValueError(f"Unknown or repeated review ID: {ref}")
        seen.add(ref)
        case_id, text = review_cases[ref]
        label, seconds, quote, basis = (row[key] for key in ("label", "seconds", "quote", "basis"))
        if (not isinstance(quote, str) or not isinstance(basis, str)
                or (label is not None and not binary(label))
                or (seconds is not None and (type(seconds) is not int or seconds <= 0))):
            raise ValueError(f"{ref}: invalid label, review time or evidence")
        if label is None and seconds is None and not quote.strip() and not basis.strip():
            continue  # Untouched template rows have not been reviewed.
        if (not basis.strip() or (label is not None and not quote.strip())
                or (quote.strip() and quote not in text)):
            raise ValueError(f"{ref}: provide the judgment basis and cite any quote verbatim")
        reviews[case_id] = row
    if not reviews:
        raise ValueError("The answer file contains no judgments")
    return reviews


def paired_runs(document, cohort_sha256, prompts, known_ids):
    if document["cohort_sha256"] != cohort_sha256:
        raise ValueError("Predictions refer to a different cohort")
    seen = set()
    for run in document["runs"]:
        agent, slot, conditions = (run[key] for key in ("agent", "slot", "conditions"))
        if (not isinstance(agent, str) or not agent.strip() or type(slot) is not int or slot < 1
                or (agent, slot) in seen or set(conditions) != set(prompts)):
            raise ValueError("Each agent and positive repeat slot must identify a unique old/new pair")
        seen.add((agent, slot))
        settings = conditions["old"]["settings_sha256"]
        if (not isinstance(settings, str) or not re.fullmatch(r"[0-9a-f]{64}", settings)
                or settings != conditions["new"]["settings_sha256"]):
            raise ValueError(f"{agent}/{slot}: old and new must declare the same runtime settings digest")
        labels = {}
        for stage, version in conditions.items():
            if version["prompt_sha256"] != prompts[stage]:
                raise ValueError(f"{agent}/{slot}/{stage}: system prompt differs from the revision")
            supplied = version["labels"]
            if not supplied.keys() <= known_ids or any(value is not None and not binary(value)
                                                       for value in supplied.values()):
                raise ValueError(f"{agent}/{slot}/{stage}: invalid prediction ID or label")
            labels[stage] = {case_id: supplied.get(case_id) for case_id in known_ids}
        yield agent, slot, settings, labels


def time_result(order, reviews, expected, old, new, budget, preparation):
    flagged = {}
    for case_id, row in reviews.items():
        truth = row["label"]
        if truth is None or old[case_id] is None or new[case_id] is None:
            state = "unresolved"
        elif old[case_id] == truth and new[case_id] != truth:
            state = "confirmed"
        else:
            state = "cleared"
        flagged[case_id] = {"state": state, "actionable": state == "confirmed", "seconds": row["seconds"]}
    timed = prefix_at_budget(order, flagged, budget, preparation)
    complete = timed.get("completed_prefix_case_ids", [])
    counts = (curve(complete, expected, old, new, len(complete))[-1] if complete else
              {key: [] for key in ("fixed", "regressed", "missing_pair", "unresolved_expectation")})
    return {"status": timed["status"], "reviews_completed": timed["completed"],
            "observed_prefix_ids": complete, "observed_review_seconds": timed.get("observed_prefix_review_seconds"),
            "next_case_id": timed.get("next_case"),
            "observed_prefix": {key: ids for key, ids in counts.items() if key != "budget"}}


def evaluate(ranking, reviews, predictions, cohort_sha256, prompts, budgets, preparation):
    arms = ranking["orders"]
    size = ranking["budget"]
    if not arms or type(size) is not int or size < 1 or any(
            len(order) != size or len(set(order)) != size for order in arms.values()):
        raise ValueError("All queues must have the same nonzero retest budget with unique case IDs")
    known_ids = set().union(*arms.values())
    if not reviews.keys() <= known_ids or not budgets or any(type(t) is not int or t <= 0 for t in budgets):
        raise ValueError("Unknown review IDs or invalid human time budgets")
    if set(preparation) != set(arms) or any(t is not None and (type(t) is not int or t < 0)
                                            for t in preparation.values()):
        raise ValueError("Preparation must declare measured nonnegative human seconds or null for each method")
    expected = {case_id: row["label"] for case_id, row in reviews.items() if row["label"] is not None}
    budgets = sorted(set(budgets))
    runs = []
    for agent, slot, settings, labels in paired_runs(predictions, cohort_sha256, prompts, known_ids):
        old, new = labels["old"], labels["new"]
        runs.append({
            "agent": agent, "slot": slot, "settings_sha256": settings,
            "version_label_counts": {stage: {str(label): sum(value == label for value in stage_labels.values())
                                             for label in (0, 1, None)} for stage, stage_labels in labels.items()},
            "retest_count_curves": {method: curve(order, expected, old, new, size) for method, order in arms.items()},
            "human_time": [{"seconds": budget,
                            "review_only": {m: time_result(o, reviews, expected, old, new, budget, 0)
                                            for m, o in arms.items()},
                            "including_preparation": {m: time_result(o, reviews, expected, old, new, budget, preparation[m])
                                                      for m, o in arms.items()}} for budget in budgets],
        })
    if not runs:
        raise ValueError("Provide at least one agent's old/new prediction pair")
    return {"mode": "development_replay_using_recorded_per_case_seconds", "retest_budget": size,
            "unique_judgments": len(reviews), "resolved_judgments": len(expected),
            "timed_judgments": sum(row["seconds"] is not None for row in reviews.values()),
            "unreviewed_case_ids": sorted(known_ids - reviews.keys()),
            "reviewed_but_unresolved_case_ids": sorted(reviews.keys() - expected.keys()),
            "preparation_human_seconds": preparation, "runs": runs}


def load_cohort(workspace, trial):
    paths = {"preset": trial / "preset.json", "ranking": trial / "ranking.json", "packet": trial / "review.md",
             "corpus": workspace / TRAIN, "revision": workspace / REVISION}
    hashes = {name: digest(path.read_bytes()) for name, path in paths.items()}
    preset, ranking, revision = (read(paths[name]) for name in ("preset", "ranking", "revision"))
    if any(preset[key] != hashes[name] for key, name in (
            ("ranking_sha256", "ranking"), ("review_sha256", "packet"),
            ("corpus_sha256", "corpus"), ("revision_sha256", "revision"))):
        raise ValueError("Cohort inputs differ from the freeze")
    guide = workspace / revision["guide"]
    hashes["guide"] = digest(guide.read_bytes())
    if hashes["guide"] != preset["guide_sha256"] or hashes["guide"] != revision["guide_sha256"]:
        raise ValueError("Old guide differs from the frozen guide")
    original = guide.read_text(encoding="utf-8-sig")
    prompts = {"old": digest(original.encode("utf-8")),
               "new": digest((original + "\n" + revision["patch"]).encode("utf-8"))}
    corpus = read(paths["corpus"])
    cases = {}
    for row in preset["cases"]:
        case_id, ref = row["id"], row["review_id"]
        text = corpus[int(case_id)]["content"]
        if ref in cases or digest(text.encode("utf-8")) != row["text_sha256"]:
            raise ValueError(f"{ref}: duplicate or changed review case")
        cases[ref] = (case_id, text)
    ids = {case_id for case_id, _ in cases.values()}
    if len(ids) != len(cases) or ids != set().union(*ranking["orders"].values()):
        raise ValueError("The review cases must match the union of the frozen queues")
    return ranking, cases, prompts, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "trial", "answers", "predictions", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seconds", type=int, nargs="+", default=DEFAULT_BUDGETS)
    parser.add_argument("--preparation", type=Path)
    args = parser.parse_args()
    try:
        ranking, cases, prompts, hashes = load_cohort(args.workspace.resolve(), args.trial)
        answers, predictions = read(args.answers), read(args.predictions)
        reviews = validate_reviews(answers, cases, hashes["packet"])
        prep = read(args.preparation) if args.preparation else dict.fromkeys(ranking["orders"])
        result = evaluate(ranking, reviews, predictions, hashes["preset"], prompts, args.seconds, prep)
        result["reviewer_id"] = answers["reviewer_id"].strip()
        result["input_sha256"] = {**hashes, "answers": digest(args.answers.read_bytes()),
                                  "predictions": digest(args.predictions.read_bytes()),
                                  "preparation": digest(args.preparation.read_bytes()) if args.preparation else None,
                                  "scorer": digest(Path(__file__).read_bytes())}
        with args.output.open("xb") as output:
            output.write(encode(result))
    except (TypeError, KeyError, ValueError, IndexError, OSError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
