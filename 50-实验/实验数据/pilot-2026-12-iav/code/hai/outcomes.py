"""Classify and validate revision outcomes."""

import json
from pathlib import Path

from .schemas import Annotation, Outcome


def outcome(old: Annotation, new: Annotation, ref: str) -> str:
    if not old.valid or not new.valid:
        return "invalid"
    old_right = old.label == ref
    new_right = new.label == ref
    if old_right == new_right:
        return "still_right" if old_right else "still_wrong"
    return "fix" if new_right else "regress"


def read_revision_outcomes(
    path: Path, revision_id: str, expected_ids: dict[str, set[str]],
) -> dict[str, dict[str, Outcome]]:
    records: dict[str, dict[str, Outcome]] = {agent: {} for agent in expected_ids}
    with path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = Outcome(**json.loads(line))
            if (
                row.revision_id != revision_id or row.agent not in records
                or row.item_id not in expected_ids[row.agent] or row.item_id in records[row.agent]
                or row.kind not in {"fix", "regress", "still_right", "still_wrong", "invalid"}
            ):
                raise ValueError(f"{revision_id}: invalid full-pool outcome for {row.item_id}")
            records[row.agent][row.item_id] = row
    if any(rows.keys() != expected_ids[agent] for agent, rows in records.items()):
        raise ValueError(f"{revision_id}: incomplete Task 12 outcome coverage")
    return records
