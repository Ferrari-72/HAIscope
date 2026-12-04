from dataclasses import dataclass


@dataclass(frozen=True)
class Item:
    id: str
    dataset: str
    text: str
    split: str
    votes: tuple[str, ...]


@dataclass(frozen=True)
class Section:
    sid: str
    title: str
    level: int
    text: str


@dataclass(frozen=True)
class Guide:
    version_id: str
    parent: str | None
    sections: tuple[Section, ...]
    labels: tuple[str, ...]


@dataclass(frozen=True)
class Edit:
    edit_id: str
    target_title: str
    op: str
    text: str
    applies_when: str
    excludes: str
    origin: str


@dataclass(frozen=True)
class Annotation:
    item_id: str
    agent: str
    version_id: str
    rep: int
    cell: str
    label: str | None
    rule: str | None
    reason: str | None
    valid: bool
    request_hash: str


@dataclass(frozen=True)
class Group:
    group_id: str
    world: str
    signature: str
    item_ids: tuple[str, ...]
    summary: str


@dataclass(frozen=True)
class Outcome:
    revision_id: str
    agent: str
    item_id: str
    old: str | None
    new: str | None
    ref: str
    kind: str


@dataclass(frozen=True)
class Answer:
    item_id: str
    label: str
    reason: str | None
    flipped: bool
    leaked: bool


@dataclass(frozen=True)
class RuleEntry:
    rule_id: str
    category: str
    conditions: tuple[str, ...]
    exclusions: tuple[str, ...]
    priority_over: tuple[str, ...]
    competes_with: tuple[str, ...]
    source_title: str
    origin: str
