"""Acceptance rules for the fixed IAV audit and independent full-pool evaluation."""

from collections import Counter
from collections.abc import Iterable

from .schemas import Outcome


def decide(est_A: dict, est_B: dict, N: int, N_S2: int) -> tuple[str, list[str]]:
    """Apply all four criteria separately to the k=40, seed=0 estimates."""
    if not 0 <= N_S2 <= N or N <= 0:
        raise ValueError("Expected 0 <= N_S2 <= N and N > 0")
    failures = []
    for agent, est in (("A", est_A), ("B", est_B)):
        fix = est["fix"]
        reg = est["regress"]
        s2_change = est["s2_changes"]
        criteria = (
            (fix["point"] - reg["point"] > 0, "fix_hat - reg_hat > 0"),
            (fix["lower"] >= 1, "fix_lower >= 1"),
            (reg["upper"] / N <= 0.05, "reg_upper / N <= 0.05"),
            (
                s2_change["upper"] / N_S2 <= 0.10 if N_S2 else s2_change["upper"] == 0,
                "s2_change_upper / N_S2 <= 0.10",
            ),
        )
        failures.extend(f"{agent}: {name}" for passes, name in criteria if not passes)
    return ("pending", failures) if failures else ("accept", [])


def truly_good(
    outcomes_A: Iterable[tuple[Outcome, bool]],
    outcomes_B: Iterable[tuple[Outcome, bool]],
) -> bool:
    """Evaluate full-pool outcomes paired with their IAV S2 membership."""
    for rows in (outcomes_A, outcomes_B):
        counts = Counter()
        n_s2 = changes = 0
        for record, in_s2 in rows:
            counts[record.kind] += 1
            n_s2 += in_s2
            changes += in_s2 and record.kind != "invalid" and record.old != record.new
        n = sum(counts.values())
        if not (
            counts["fix"] - counts["regress"] > 0
            and counts["regress"] / n <= 0.05
            and (changes / n_s2 <= 0.10 if n_s2 else changes == 0)
        ):
            return False
    return True
