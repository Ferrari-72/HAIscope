"""Aggregate paired baseline annotation errors by normalized rule citation."""

from collections import defaultdict
import json
from pathlib import Path
import random
import re
import unicodedata

from . import llm, refs
from .guide import render
from .prompts import GROUP_SUMMARY_PROMPT
from .schemas import Annotation, Group, Guide, Item


_GUIDES_DIR = Path(__file__).resolve().parents[2] / "guides"
_AGENTS = ("A", "B")
_VERSIONS = {"T": "G", "W1": "G-1", "W2": "G-2", "W3": "G-3"}
_PURPOSE = {"seed": "seed", "dev": "group_eval"}
_HEADING_NUMBER = re.compile(r"^(?:第\s*[0-9一二三四五六七八九十百]+\s*[章节条款]|\(?[0-9]+(?:\.[0-9]+)*[)\.、:]?\s*|[一二三四五六七八九十]+[、.])\s*")
_SENTENCE_END = re.compile(r"[。！？!?]+|(?<!\d)\.(?!\d)")
_SAMPLE_NUMBER = re.compile(r"(?:样本|示例)\s*[#＃]?\s*\d+|第\s*\d+\s*[条个]")


def _index(anns: dict[str, list[Annotation]]) -> dict[str, dict[str, Annotation]]:
    index: dict[str, dict[str, Annotation]] = defaultdict(dict)
    for agent in _AGENTS:
        for ann in anns[agent]:
            if ann.agent != agent or agent in index[ann.item_id]:
                raise ValueError(f"Unexpected annotation for {ann.item_id} from {agent}")
            index[ann.item_id][agent] = ann
    return index


def _pair(index: dict[str, dict[str, Annotation]], item_id: str) -> tuple[Annotation, Annotation]:
    found = index.get(item_id, {})
    if found.keys() != set(_AGENTS):
        raise ValueError(f"Incomplete paired annotations for {item_id}")
    return found["A"], found["B"]


def error_items(world: str, anns: dict[str, list[Annotation]], items: list[Item]) -> list[str]:
    if world not in _VERSIONS:
        raise ValueError(f"Unknown world {world!r}")
    index = _index(anns)
    errors = []
    for item in items:
        if item.split not in _PURPOSE:
            continue
        pair = _pair(index, item.id)
        reference = refs.get(item.id, _PURPOSE[item.split])
        if any(not ann.valid or ann.label != reference for ann in pair):
            errors.append(item.id)
    return errors


def _normalize_title(title: str) -> str:
    title = unicodedata.normalize("NFKC", title).casefold().lstrip(" #*`《〈「『\"")
    title = _HEADING_NUMBER.sub("", title)
    return "".join(char for char in title if char.isalnum())


def _rule_titles(world: str) -> dict[str, set[str]]:
    path = _GUIDES_DIR / world / "rules.json"
    titles: dict[str, set[str]] = defaultdict(set)
    for row in json.loads(path.read_text(encoding="utf-8")):
        normalized = _normalize_title(row["source_title"])
        if normalized:
            titles[normalized].add(row["category"])
    return titles


def _signature(pair: tuple[Annotation, Annotation], titles: dict[str, set[str]]) -> str:
    parts = []
    for ann in pair:
        if not ann.valid:
            parts.extend(("invalid", "other"))
            continue
        categories = titles.get(_normalize_title(ann.rule or ""), set())
        if len(categories) == 1:
            category, = categories
        else:
            # A shared section can describe several labels, as in the ToxiCN guide.
            category = ann.label if ann.label in categories else "other"
        parts.extend((ann.label or "invalid", category))
    return " | ".join(parts)


def signature(item_id: str, anns: dict[str, list[Annotation]]) -> str:
    pair = _pair(_index(anns), item_id)
    worlds = [world for world, version in _VERSIONS.items() if all(ann.version_id == version for ann in pair)]
    if not worlds:
        raise ValueError(f"Unknown or inconsistent initial guide version for {item_id}")
    return _signature(pair, _rule_titles(worlds[0]))


def make_groups(
    world: str, error_ids: list[str], anns: dict[str, list[Annotation]], *,
    min_size: int = 3, max_size: int = 12, seed: int = 20261202,
) -> list[Group]:
    if world not in _VERSIONS or not 1 <= min_size <= max_size:
        raise ValueError("Expected a known world and 1 <= min_size <= max_size")
    if not error_ids:
        return []
    titles = _rule_titles(world)
    index = _index(anns)
    by_signature: dict[str, list[str]] = defaultdict(list)
    for item_id in sorted(set(error_ids)):
        key = _signature(_pair(index, item_id), titles)
        by_signature[key].append(item_id)

    rng = random.Random(seed)
    groups = []
    for key, ids in sorted(by_signature.items()):
        if len(ids) < min_size:
            continue
        if len(ids) > max_size:
            ids = sorted(rng.sample(ids, max_size))
        groups.append(Group(f"{world}-{len(groups) + 1}", world, key, tuple(ids), ""))
    return groups


async def summarize(group: Group, items: list[Item], guide: Guide, *, audit: dict | None = None) -> str:
    by_id = {item.id: item for item in items}
    context = {
        "标注指南": render(guide),
        "标注签名（A标签 | A引用规则类别 | B标签 | B引用规则类别）": group.signature,
        "样本文本": [by_id[item_id].text for item_id in group.item_ids],
    }
    user = GROUP_SUMMARY_PROMPT + "\n\n" + json.dumps(context, ensure_ascii=False, indent=2)
    hashes = []
    invalid_reasons = []
    for attempt in range(2):
        response = await llm.chat(
            model=llm.MODELS["STRONG"], system="", user=user, json_mode=False,
            cache_scope=json.dumps(["groups", group.world, guide.version_id, group.group_id, attempt]),
        )
        hashes.append(response["request_hash"])
        summary = response["text"].strip()
        if not 0 < len(summary) <= 80:
            invalid_reasons.append("length")
        elif len(summary.splitlines()) != 1 or len(list(filter(str.strip, _SENTENCE_END.split(summary)))) != 1:
            invalid_reasons.append("sentence_count")
        elif any(item_id in summary for item_id in group.item_ids) or _SAMPLE_NUMBER.search(summary):
            invalid_reasons.append("sample_number")
        else:
            break
    else:
        summary = ""
    if audit is not None:
        audit.update(valid=bool(summary), request_hashes=hashes, invalid_reasons=invalid_reasons)
    return summary


def decide(f: dict[str, float]) -> str:
    from decimal import Decimal

    # Avoid subtraction rounding at the inclusive thresholds.
    base, aa, local, neutral, revised = (Decimal(str(f[cell])) for cell in ("base", "AA", "L", "N", "R"))
    noise = abs(aa - base)
    control = max(neutral, base)
    threshold = max(Decimal("0.30"), noise + Decimal("0.20"))
    execution = local - control >= threshold
    gap = revised - control >= threshold
    return {(True, True): "mixed", (True, False): "execution", (False, True): "gap"}.get(
        (execution, gap), "unresolved",
    )


def _truth_vote(votes: list[str | None]) -> str | None:
    # Keep failed judgments in the record. A group with missing judgments has no observed truth.
    if None in votes:
        return None
    gap = votes.count("gap")
    execution = votes.count("execution")
    if votes.count("other") > max(gap, execution) or not (gap or execution):
        return "other"
    if gap == execution:
        return "mixed"
    return "gap" if gap > execution else "execution"


def _correct(ann: Annotation, reference: str) -> bool:
    return ann.valid and ann.label == reference


def group_truth_pairs(
    group: Group, regions: dict[str, set[str]], anns_G: dict[str, list[Annotation]],
) -> dict[tuple[str, str], str]:
    index = _index(anns_G)
    votes = {}
    for item_id in group.item_ids:
        reference = None
        for ann in _pair(index, item_id):
            pair = (item_id, ann.agent)
            if item_id in regions.get(ann.agent, ()):
                votes[pair] = "gap"
            else:
                if reference is None:
                    reference = refs.get(item_id, "oracle_eval")
                votes[pair] = "other" if _correct(ann, reference) else "execution"
    return votes


def group_truth(group: Group, regions: dict[str, set[str]], anns_G: dict[str, list[Annotation]]) -> str:
    return _truth_vote(list(group_truth_pairs(group, regions, anns_G).values()))


def _triage_scope(group: Group, kind: str, pair: tuple, attempt: int) -> str:
    return json.dumps(["triage", group.world, group.group_id, kind, *pair, attempt])


def _triage_payload(response: dict) -> dict:
    raw = response["text"].strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", raw, re.DOTALL | re.IGNORECASE)
    payload = json.loads(fence[1] if fence else raw)
    if not isinstance(payload, dict):
        raise ValueError("Expected a JSON object")
    return payload


async def _triage_request(group: Group, kind: str, user: str, parse, *, pair=(), max_tokens=300) -> tuple[object, dict]:
    hashes = []
    errors = []
    for attempt in range(2):
        response = await llm.chat(
            llm.MODELS["STRONG"], "", user,
            cache_scope=_triage_scope(group, kind, pair, attempt),
            max_tokens=max_tokens,
        )
        hashes.append(response["request_hash"])
        try:
            result = parse(_triage_payload(response))
            return result, {"valid": True, "request_hashes": hashes, "errors": errors}
        except (KeyError, TypeError, ValueError) as error:
            errors.append(str(error))
    return None, {"valid": False, "request_hashes": hashes, "errors": errors}


def _choice(payload: dict, field: str, allowed: tuple[str, ...]) -> str:
    if payload.keys() != {field} or payload[field] not in allowed:
        raise ValueError(f"Invalid {field}")
    return payload[field]


async def group_truth_rules(
    group: Group, oracle_rules: list, guide_G: Guide, anns: dict[str, list[Annotation]],
    *, items: dict[str, Item] | None = None, audit: dict | None = None,
) -> str | None:
    from dataclasses import asdict

    from .prompts import ORACLE_BASIS_PROMPT

    if items is None:
        dataset = "toxicn" if group.world == "T" else "socialtc"
        rows = (_GUIDES_DIR.parent / "data" / f"{dataset}.jsonl").read_text(encoding="utf-8").splitlines()
        items = {row["id"]: Item(**row) for row in (json.loads(line) for line in rows)}
    index = _index(anns)
    rules = json.dumps([asdict(rule) for rule in oracle_rules], ensure_ascii=False)
    fields = re.compile(r"\{(oracle_rules|text|reference_label)\}")
    basis_to_vote = {"guide": "execution", "inferred": "gap", "none": "other"}
    records = []
    pending = []
    for item_id in group.item_ids:
        reference = refs.get(item_id, "oracle_eval")
        context = {"oracle_rules": rules, "text": items[item_id].text, "reference_label": reference}
        user = fields.sub(lambda match: context[match[1]], ORACLE_BASIS_PROMPT)
        for ann in _pair(index, item_id):
            record = {"item_id": item_id, "agent": ann.agent}
            if _correct(ann, reference):
                record.update(vote="other", queried=False, valid=True, request_hashes=[])
            else:
                record.update(vote=None, basis=None, queried=True, valid=False, request_hashes=[], errors=[])
                pending.append((record, user))
            records.append(record)

    for attempt in range(2):
        if not pending:
            break
        jobs = [{
            "model": llm.MODELS["STRONG"],
            "system": "",
            "user": user,
            "cache_scope": _triage_scope(group, "oracle_basis", (record["item_id"], record["agent"]), attempt),
        } for record, user in pending]
        responses = await llm.run_batch(jobs, concurrency=16)
        retry = []
        for (record, user), response in zip(pending, responses, strict=True):
            record["request_hashes"].append(response["request_hash"])
            try:
                basis = _choice(_triage_payload(response), "basis", ("guide", "inferred", "none"))
                record.update(basis=basis, vote=basis_to_vote[basis], valid=True)
            except (KeyError, TypeError, ValueError) as error:
                record["errors"].append(str(error))
                retry.append((record, user))
        pending = retry
    if audit is not None:
        audit.update(guide_version=guide_G.version_id, pairs=records)
    return _truth_vote([record["vote"] for record in records])
