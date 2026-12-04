from fractions import Fraction
from math import comb
from scipy.stats import hypergeom


def _tail_reaches_alpha(N: int, n: int, K: int, x: int, alpha: float, *, upper: bool) -> bool:
    """Compare a hypergeometric tail to alpha exactly at float boundaries."""
    probability = hypergeom.cdf(x, N, K, n) if upper else hypergeom.sf(x - 1, N, K, n)
    if abs(probability - alpha) > 1e-12:
        return probability >= alpha
    first = max(0, n - (N - K))
    last = min(K, n)
    selected = range(first, min(x, last) + 1) if upper else range(max(x, first), last + 1)
    numerator = sum(comb(K, j) * comb(N - K, n - j) for j in selected)
    threshold = Fraction(str(alpha))
    return numerator * threshold.denominator >= comb(N, n) * threshold.numerator


def _feasible_counts(N: int, n: int, x: int, alpha: float) -> tuple[int, int]:
    if not 0 <= x <= n <= N:
        raise ValueError("expected 0 <= x <= n <= N")
    if not 0 < alpha <= 1:
        raise ValueError("expected 0 < alpha <= 1")
    return x, N - n + x


def hyper_upper(N: int, n: int, x: int, alpha: float) -> int:
    """Return the largest population event count with P(X <= x) >= alpha."""
    low, high = _feasible_counts(N, n, x, alpha)
    while low < high:
        mid = (low + high + 1) // 2
        if _tail_reaches_alpha(N, n, mid, x, alpha, upper=True):
            low = mid
        else:
            high = mid - 1
    return low


def hyper_lower(N: int, n: int, x: int, alpha: float) -> int:
    """Return the smallest population event count with P(X >= x) >= alpha."""
    low, high = _feasible_counts(N, n, x, alpha)
    while low < high:
        mid = (low + high) // 2
        if _tail_reaches_alpha(N, n, mid, x, alpha, upper=False):
            high = mid
        else:
            low = mid + 1
    return low
