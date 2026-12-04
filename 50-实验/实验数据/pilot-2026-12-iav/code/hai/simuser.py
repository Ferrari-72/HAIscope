from pathlib import Path

from . import refs
from .guide import parse_guide
from .schemas import Answer


_GUIDES = Path(__file__).resolve().parents[2] / "guides"
_BASELINES = {"socialtc": "G.md", "toxicn": "T/G.md"}


def answer(item_id, eps, rng, *, mode, alt_labels, reason_fn) -> Answer:
    if mode not in {"label_only", "label_reason"}:
        raise ValueError(f"Unknown simulated-user mode: {mode!r}")

    reference = refs.get(item_id, purpose="sim_user")
    label = reference
    if rng.random() < eps:
        labels = tuple(alt_labels)
        if not labels:
            dataset = item_id.split("-", 1)[0]
            baseline = _GUIDES / _BASELINES[dataset]
            labels = parse_guide(baseline.read_text(encoding="utf-8"), "G").labels
        alternatives = tuple(candidate for candidate in dict.fromkeys(labels) if candidate != reference)
        if alternatives:
            label = rng.choice(alternatives)

    reason = reason_fn(item_id, label) if mode == "label_reason" else None
    return Answer(item_id=item_id, label=label, reason=reason, flipped=label != reference, leaked=False)


def leak(reason: str, deleted_text: str, n: int = 8) -> bool:
    """Check for a shared, contiguous sequence of n characters."""
    if n < 1:
        raise ValueError("n must be positive")
    return any(reason[i:i + n] in deleted_text for i in range(len(reason) - n + 1))
