import json
import re
from dataclasses import asdict
from uuid import uuid4

from . import llm
from .guide import render
from .prompts import SYSTEM_ANNOTATE, USER_ANNOTATE
from .schemas import Annotation, Guide, Item


_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
_SYSTEM_FIELDS = re.compile(r"{exec_config}\n|{guide}|{labels}")
_INVALID = (None, None, None, False)


def parse(text: str, labels: tuple[str, ...]) -> tuple[str | None, str | None, str | None, bool]:
    text = text.strip()
    fenced = _FENCE.fullmatch(text)
    if fenced:
        text = fenced[1]
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return _INVALID
    if not isinstance(parsed, dict) or parsed.get("label") not in labels:
        return _INVALID
    rule = parsed.get("rule")
    reason = parsed.get("reason")
    return (
        parsed["label"],
        rule if isinstance(rule, str) else None,
        reason if isinstance(reason, str) else None,
        True,
    )


async def annotate(
    items: list[Item],
    guide: Guide,
    agent: str,
    *,
    rep: int = 0,
    cell: str = "base",
    hint: str = "",
    exec_config: str = "",
    model_override: str | None = None,
) -> list[Annotation]:
    fields = {
        "{exec_config}\n": exec_config + "\n" if exec_config else "",
        "{guide}": render(guide),
        "{labels}": "、".join(guide.labels),
    }
    system = _SYSTEM_FIELDS.sub(lambda match: fields[match[0]], SYSTEM_ANNOTATE)

    def cache_scope(item: Item, attempt: int) -> str:
        scope = ["annotate", item.dataset, guide.version_id, item.id, rep, cell, attempt]
        if model_override is not None:
            scope.append(model_override)
        return json.dumps(
            scope,
            ensure_ascii=False,
            separators=(",", ":"),
        )

    def make_annotation(item: Item, response: dict) -> Annotation:
        label, rule, reason, valid = parse(response["text"], guide.labels)
        return Annotation(
            item.id, agent, guide.version_id, rep, cell, label, rule, reason, valid,
            response["request_hash"],
        )

    if not items:
        return []
    jobs = [
        {
            "model": model_override or llm.model_identity(agent, dataset=item.dataset)["model"],
            "system": system,
            "user": USER_ANNOTATE.format(hint=hint, text=item.text),
            "cache_scope": cache_scope(item, 0),
        }
        for item in items
    ]
    responses = await llm.run_batch(jobs)
    results = [make_annotation(item, response) for item, response in zip(items, responses, strict=True)]
    retry_indexes = [index for index, result in enumerate(results) if not result.valid]
    if retry_indexes:
        retries = await llm.run_batch([
            {**jobs[index], "cache_scope": cache_scope(items[index], 1)}
            for index in retry_indexes
        ])
        for index, response in zip(retry_indexes, retries, strict=True):
            results[index] = make_annotation(items[index], response)

    by_dataset = {}
    for item, result in zip(items, results, strict=True):
        by_dataset.setdefault(item.dataset, []).append(result)
    for dataset, records in by_dataset.items():
        path = llm.RUNS_DIR / "ann" / dataset / guide.version_id / agent / f"rep{rep}-{cell}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        existing = {}
        if model_override is None and path.is_file():
            with path.open(encoding="utf-8") as source:
                for line in source:
                    row = json.loads(line)
                    existing[row["item_id"]] = row
        existing.update((record.item_id, asdict(record)) for record in records)
        temporary = path.with_suffix(f".{uuid4().hex}.tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                for row in existing.values():
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return results
