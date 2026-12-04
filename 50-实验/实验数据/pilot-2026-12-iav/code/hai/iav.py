from collections.abc import Iterable
from random import Random

from .stats import hyper_lower, hyper_upper


_TIE_SEED = 20261202


def scores(
    item_ids: Iterable[str], *, scope: dict, proxy_flip: dict, cat_hit: dict,
    sim: dict, old_disagree: dict, proxy_disagree: dict,
) -> dict[str, dict[str, float]]:
    """Score each item and return each method in descending rank order."""
    ids = sorted(item_ids)
    values = {
        "iav": {
            item: scope[item] + proxy_flip[item] + cat_hit[item] + 0.5 * sim[item]
            for item in ids
        },
        "iav_noinfo": {item: old_disagree[item] + proxy_disagree[item] for item in ids},
        "text": {item: sim[item] for item in ids},
        "disagree": {item: old_disagree[item] for item in ids},
        "flip": {item: proxy_flip[item] for item in ids},
    }
    return {
        method: {item: score[item] for item in select_topk(score, len(score))}
        for method, score in values.items()
    }


def select_topk(score: dict[str, float], k: int) -> list[str]:
    """Return the leading k IDs after a reproducible shuffle within ties."""
    if not 0 <= k <= len(score):
        raise ValueError("k must be between zero and the number of scored items")
    ids = sorted(score)
    Random(_TIE_SEED).shuffle(ids)
    return sorted(ids, key=score.__getitem__, reverse=True)[:k]


def random_k(ids: Iterable[str], k: int, seed: int) -> list[str]:
    """Draw k IDs uniformly without replacement from the supplied pool."""
    return Random(seed).sample(sorted(ids), k)


def prefix_audit(
    ids: Iterable[str], iav_score: dict[str, float], strata: dict[str, str],
    k: int, seed: int,
) -> tuple[list[str], dict[str, list[str]]]:
    """Take an IAV prefix and sample the remainder from the supplied strata."""
    pool = sorted(ids)
    if not 0 <= k <= len(pool):
        raise ValueError("k must be between zero and the pool size")
    prefix = select_topk({item: iav_score[item] for item in pool}, k // 2)
    prefix_ids = set(prefix)
    pools = {}
    for item in pool:
        if item not in prefix_ids:
            pools.setdefault(strata[item], []).append(item)

    budget = k - len(prefix)
    if budget < len(pools):
        raise ValueError("the audit budget must allow a draw from each nonempty stratum")
    if not pools:
        return prefix, {}

    # Express quota differences as integers with the same denominator.
    remainder_size = len(pool) - len(prefix)
    sizes = {h: len(pools[h]) for h in sorted(pools)}
    counts = {h: max(1, budget * size // remainder_size) for h, size in sizes.items()}

    def deficit(h: str) -> int:
        return budget * sizes[h] - counts[h] * remainder_size

    while sum(counts.values()) > budget:
        h = min((h for h in sizes if counts[h] > 1), key=deficit)
        counts[h] -= 1
    while sum(counts.values()) < budget:
        h = max((h for h in sizes if counts[h] < sizes[h]), key=deficit)
        counts[h] += 1

    rng = Random(seed)
    return prefix, {h: rng.sample(pools[h], counts[h]) for h in sizes}


def estimate(
    prefix_events: int, audit: dict[str, tuple[int, int, int]], alpha: float = 0.05,
) -> dict[str, float | int]:
    """Estimate total events and combine exact bounds across sampled strata."""
    point = float(prefix_events)
    upper = lower = prefix_events
    if audit:
        stratum_alpha = alpha / len(audit)
        for N, n, m in audit.values():
            if not 0 < n:
                raise ValueError("an audited stratum must contain a sample")
            upper += hyper_upper(N, n, m, stratum_alpha)
            lower += hyper_lower(N, n, m, stratum_alpha)
            point += N * m / n
    return {"point": point, "upper": upper, "lower": lower}
