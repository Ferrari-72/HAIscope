from collections import Counter
from math import fsum, log2


def _updated_posterior(post, decisions, label, n_labels, eps_m):
    mismatch = eps_m / (n_labels - 1) if n_labels > 1 else 0.0
    weights = {}
    for candidate, mass in post.items():
        if candidate == "none":
            likelihood = 1 / n_labels
        elif decisions[candidate] == label:
            likelihood = 1 - eps_m
        else:
            likelihood = mismatch
        weights[candidate] = mass * likelihood

    evidence = fsum(weights.values())
    if evidence:
        return evidence, {candidate: weight / evidence for candidate, weight in weights.items()}
    return evidence, weights


def _entropy(post):
    return -fsum(mass * log2(mass) for mass in post.values() if mass > 0)


def eig(post: dict[str, float], decisions: dict[str, str], n_labels: int, eps_m: float) -> float:
    labels = {decisions[candidate] for candidate, mass in post.items() if candidate != "none" and mass > 0}
    if not labels or (len(labels) == 1 and not post.get("none")):
        return 0.0

    expected_entropies = []
    for label in labels:
        probability, updated = _updated_posterior(post, decisions, label, n_labels, eps_m)
        expected_entropies.append(probability * _entropy(updated))

    # Every label absent from the active predictions has the same likelihood vector.
    absent = n_labels - len(labels)
    if absent:
        probability, updated = _updated_posterior(post, decisions, None, n_labels, eps_m)
        expected_entropies.append(absent * probability * _entropy(updated))

    return max(0.0, _entropy(post) - fsum(expected_entropies))


def _largest_branch(post, decisions):
    counts = Counter(decisions[candidate] for candidate, mass in post.items() if candidate != "none" and mass > 0)
    # The uniform none candidate survives every branch equally.
    return max(counts.values(), default=0)


def run_session(
    cands: dict[str, dict[str, str]],
    boundary: list[str],
    *,
    method: str,
    eps_true: float,
    eps_m: float,
    n_labels: int,
    rng,
    max_q: int = 10,
    stop_p: float = 0.9,
    answer_fn,
) -> dict:
    if method not in {"random", "hard", "eig"}:
        raise ValueError(f"Unknown question-selection method: {method!r}")
    if method == "hard":
        eps_m = 0.0

    candidates = sorted(cands.keys() | {"none"})
    post = dict.fromkeys(candidates, 1 / len(candidates))
    remaining = sorted(set(boundary))
    asked = []
    answers = []

    while True:
        if max(post.values()) >= stop_p:
            stopped_by = "posterior"
            break
        if len(asked) >= max_q:
            stopped_by = "max_q"
            break
        if not remaining:
            stopped_by = "no_boundary"
            break

        if method == "random":
            item_id = rng.choice(remaining)
            decisions = {candidate: cands[candidate][item_id] for candidate in cands if candidate != "none"}
        else:
            table = {
                item_id: {candidate: cands[candidate][item_id] for candidate in cands if candidate != "none"}
                for item_id in remaining
            }
            if method == "hard":
                item_id = min(remaining, key=lambda item: _largest_branch(post, table[item]))
            else:
                item_id = max(remaining, key=lambda item: eig(post, table[item], n_labels, eps_m))
            decisions = table[item_id]

        response = answer_fn(item_id, eps_true, rng)
        _, post = _updated_posterior(post, decisions, response.label, n_labels, eps_m)
        remaining.remove(item_id)
        asked.append(item_id)
        answers.append(response)

    return {
        "asked": asked,
        "answers": answers,
        "posterior": post,
        "chosen": max(post, key=post.__getitem__),
        "n_q": len(asked),
        "stopped_by": stopped_by,
    }
