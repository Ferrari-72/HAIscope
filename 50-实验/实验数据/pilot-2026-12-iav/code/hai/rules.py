"""Build guide and seed rules and preserve validation evidence for each request."""

from dataclasses import asdict
import json
import re

from . import llm, refs
from .guide import render
from .prompts import RULE_EXTRACT_PROMPT, RULE_INFER_PROMPT
from .schemas import Guide, Item, RuleEntry


_FIELDS = re.compile(r"\{(label|labels|guide|entry|examples)\}")
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def parse_rule(
    text: str, category: str, labels: tuple[str, ...], *, origin: str = "guide",
    source_title: str = "",
) -> RuleEntry:
    """Validate a response and convert it to the shared rule schema."""
    if category not in labels or origin not in {"guide", "inferred"}:
        raise ValueError("Invalid rule category or origin")
    text = text.strip()
    fenced = _FENCE.fullmatch(text)
    payload = json.loads(fenced[1] if fenced else text)
    if not isinstance(payload, dict):
        raise ValueError("Expected a rule object")

    def strings(field: str, *, categories: bool = False) -> tuple[str, ...]:
        values = payload.get(field)
        if not isinstance(values, list):
            raise ValueError(f"{field} must be a list")
        if any(
            not isinstance(value, str) or not value.strip() or len(value) > 40
            or (categories and value not in labels)
            for value in values
        ):
            raise ValueError(f"Invalid value in {field}")
        return tuple(values)

    conditions = strings("conditions")
    competes_with = strings("competes_with", categories=True)
    exclusions = ()
    priority_over = ()
    if origin == "guide":
        exclusions = strings("exclusions")
        priority_over = strings("priority_over", categories=True)
        source_title = payload.get("source_title")
        if not isinstance(source_title, str) or not source_title.strip():
            raise ValueError("source_title must be a nonempty string")

    return RuleEntry(
        f"{origin}-{labels.index(category) + 1}", category, conditions, exclusions,
        priority_over, competes_with, source_title, origin,
    )


async def _request_rules(
    guide: Guide, prompts: list[tuple[str, str, str]], purpose: str,
    audit: list[dict] | None, *, origin: str, concurrency: int, cache_scope: str | None,
) -> list[RuleEntry | None]:
    records = [{
        "category": category, "origin": origin, "guide_version": guide.version_id,
        "purpose": purpose, "valid": False, "request_hashes": [], "parse_errors": [],
    } for category, _, _ in prompts]
    results = [None] * len(prompts)
    pending = list(range(len(prompts)))
    for attempt in range(2):
        if not pending:
            break
        jobs = []
        for index in pending:
            category, prompt, _ = prompts[index]
            scope = ["rules", purpose, guide.version_id, origin, category, attempt]
            if cache_scope is not None:
                scope.append(cache_scope)
            jobs.append({
                "model": llm.MODELS["STRONG"], "system": "", "user": prompt,
                "max_tokens": 900 if origin == "inferred" else 300,
                "cache_scope": json.dumps(scope, ensure_ascii=False, separators=(",", ":")),
            })
        responses = await llm.run_batch(jobs, concurrency=concurrency)
        retry = []
        for index, response in zip(pending, responses, strict=True):
            category, _, source_title = prompts[index]
            record = records[index]
            record["request_hashes"].append(response["request_hash"])
            try:
                results[index] = parse_rule(
                    response["text"], category, guide.labels, origin=origin,
                    source_title=source_title,
                )
            except ValueError as error:
                record["parse_errors"].append(str(error))
                retry.append(index)
            else:
                record["valid"] = True
        pending = retry
    if audit is not None:
        audit.extend(records)
    return results


async def extract_rules(
    guide: Guide, *, audit: list[dict] | None = None, purpose: str = "seed",
    concurrency: int = 16, cache_scope: str | None = None,
) -> list[RuleEntry]:
    """Extract one entry per category from the supplied guide."""
    fields = {"guide": render(guide), "labels": "、".join(guide.labels)}
    prompts = []
    for category in guide.labels:
        fields["label"] = category
        prompt = _FIELDS.sub(lambda match: fields[match[1]], RULE_EXTRACT_PROMPT)
        prompts.append((category, prompt, ""))
    parsed = await _request_rules(
        guide, prompts, purpose, audit, origin="guide", concurrency=concurrency,
        cache_scope=cache_scope,
    )
    return [entry for entry in parsed if entry is not None]


async def infer_rules(
    guide: Guide, rules: list[RuleEntry], seed_items: list[Item], purpose: str = "seed",
    *, audit: list[dict] | None = None, concurrency: int = 16,
    cache_scope: str | None = None,
) -> list[RuleEntry]:
    """Append new evidence-based conditions and competitive relationships."""
    if purpose == "seed":
        allowed_splits = {"seed"}
    elif purpose == "oracle_eval":
        allowed_splits = {"seed", "dev", "test"}
    else:
        raise ValueError(f"Invalid inference purpose: {purpose!r}")
    if any(item.split not in allowed_splits for item in seed_items):
        raise ValueError(f"Invalid item split for {purpose!r}")

    samples = {category: [] for category in guide.labels}
    for item in seed_items:
        category = refs.get(item.id, purpose)
        if category not in samples:
            raise ValueError(f"Reference category {category!r} is outside the guide")
        samples[category].append({"id": item.id, "text": item.text})

    fields = {"guide": render(guide), "labels": "、".join(guide.labels)}
    by_category = {category: [] for category in guide.labels}
    for rule in rules:
        if rule.category in by_category:
            by_category[rule.category].append(rule)
    prompts = []
    for category, current in by_category.items():
        fields.update(
            label=category, entry=json.dumps([asdict(rule) for rule in current], ensure_ascii=False),
            examples=json.dumps(samples[category], ensure_ascii=False),
        )
        prompt = _FIELDS.sub(lambda match: fields[match[1]], RULE_INFER_PROMPT)
        prompts.append((category, prompt, current[0].source_title if current else ""))
    parsed = await _request_rules(
        guide, prompts, purpose, audit, origin="inferred", concurrency=concurrency,
        cache_scope=cache_scope,
    )
    result = list(rules)
    for (category, current), inferred in zip(by_category.items(), parsed, strict=True):
        if inferred is None or not samples[category]:
            continue
        known_conditions = {value for rule in current for value in rule.conditions}
        known_competitors = {value for rule in current for value in rule.competes_with}
        conditions = tuple(value for value in dict.fromkeys(inferred.conditions) if value not in known_conditions)
        competitors = tuple(value for value in dict.fromkeys(inferred.competes_with) if value not in known_competitors)
        if conditions or competitors:
            rule_id = inferred.rule_id
            existing_ids = {rule.rule_id for rule in result}
            while rule_id in existing_ids:
                rule_id += "-new"
            result.append(RuleEntry(
                rule_id, category, conditions, (), (), competitors, inferred.source_title, "inferred",
            ))
    return result


def neighbors(rules: list[RuleEntry], categories: set[str]) -> set[str]:
    """Return the starting categories and their immediate neighbors in either direction."""
    related = set(categories)
    for rule in rules:
        targets = set(rule.priority_over) | set(rule.competes_with)
        if rule.category in categories:
            related.update(targets)
        if not targets.isdisjoint(categories):
            related.add(rule.category)
    return related
