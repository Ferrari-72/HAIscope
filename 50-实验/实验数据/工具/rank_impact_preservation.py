"""Schedule controls with previously verified old labels."""

from rank_impact_by_scope import scope_order


def preservation_order(base_order, old, known, budget, *, interval=3):
    pool = set(base_order)
    if (pool != old.keys() or not known.keys() <= pool
            or any(type(label) not in (int, str, type(None))
                   for labels in (old, known) for label in labels.values())):
        raise ValueError("Expected the old predictions and a subset of known labels")
    preserve = {i for i, expected in known.items()
                if expected is not None and type(old[i]) is type(expected) and old[i] == expected}
    return scope_order(base_order, pool - preserve, budget, control_interval=interval)
