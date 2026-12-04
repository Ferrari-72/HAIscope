"""Select feedback and generate the seven revisions for one SocialTC world."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

from . import llm, prompts, refs, simuser
from .guide import apply_edit, delete_span, parse_guide, render
from .schemas import Edit, Guide


WIDTHS = ("narrow", "medium", "broad")
OPS = ("add_exclusion", "add_priority", "refine_condition", "add_example")
SEED = 20261202
EDIT_FIELDS = {"target_title", "op", "text", "applies_when", "excludes"}


@dataclass(frozen=True)
class Selection:
    seed_ids: tuple[str, ...]
    fill_ids: tuple[str, ...]
    baseline_ids: tuple[str, ...]


def publish_world_json(path: Path, world: str, record: dict) -> None:
    from run_base_grid import write_atomic

    path.parent.mkdir(parents=True, exist_ok=True)
    with llm._ledger_lock(path.with_suffix(".lock")):
        contents = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        contents[world] = record
        write_atomic(path, json.dumps(contents, ensure_ascii=False, indent=2) + "\n")


def select_examples(items, triage_rows, old_labels) -> Selection:
    """Use verified seed triage decisions, then use only A/B predictions to fill."""
    by_id = {item.id: item for item in items}
    seed_ids = set()
    for row in triage_rows:
        if row["source"] == "seed" and row["decision_valid"] and row["decision"] in {"gap", "mixed"}:
            if any(by_id[item_id].split != "seed" for item_id in row["item_ids"]):
                raise ValueError("Seed triage contains non-seed items")
            seed_ids.update(row["item_ids"])
    seeds = tuple(sorted(seed_ids)[:8])
    dev = sorted(item.id for item in items if item.split == "dev")
    disagreement = []
    for item_id in dev:
        a, b = old_labels.get(item_id, (None, None))
        if a is not None and b is not None and a != b:
            disagreement.append(item_id)
    n_fill = max(0, 5 - len(seeds))
    if len(disagreement) < n_fill:
        raise ValueError(f"Need {n_fill} dev disagreements for feedback; found {len(disagreement)}")
    q = n_fill + 40 + 10
    if len(dev) < q:
        raise ValueError(f"Need {q} dev records for baseline feedback; found {len(dev)}")
    return Selection(seeds, tuple(disagreement[:n_fill]), tuple(Random(SEED).sample(dev, q)))


def collect_examples(world, selection: Selection, items, labels, feedback_path: Path):
    """Yield the primary batch, then acquire baseline feedback when iteration resumes."""
    by_id = {item.id: item for item in items}
    rng = Random(SEED)
    seed = {}
    filled = {}
    baseline = {}

    def ask(item_id):
        return simuser.answer(item_id, 0, rng, mode="label_only", alt_labels=labels, reason_fn=None).label

    def log_feedback():
        publish_world_json(feedback_path, world, {
            "seed_ids": list(seed),
            "fill_ids": list(filled),
            "baseline_ids": list(baseline),
            "n_fill": len(filled),
            "feedback_ids": sorted(filled.keys() | baseline.keys()),
        })

    def examples(reference_by_id):
        return {item_id: {"text": by_id[item_id].text, "label": label}
                for item_id, label in reference_by_id.items()}

    try:
        for item_id in selection.seed_ids:
            seed[item_id] = refs.get(item_id, purpose="seed")
        for item_id in selection.fill_ids:
            filled[item_id] = ask(item_id)
    finally:
        log_feedback()
    yield examples(seed | filled)

    try:
        for item_id in selection.baseline_ids:
            baseline[item_id] = ask(item_id)
    finally:
        log_feedback()
    yield examples(seed | filled | baseline)


def _substitute(template, fields):
    names = "|".join(fields)
    return re.sub(r"\{(" + names + r")\}", lambda match: fields[match[1]], template)


def w1_retained_window_origins(guide_text: str, deleted_text: str, exact_text: str | None) -> dict[int, int]:
    """Map approved G-1 eight-character window starts to their original G starts."""
    deletion_start = 2611
    if (
        not exact_text or deleted_text != exact_text
        or sha256(guide_text.encode("utf-8")).hexdigest()
        != "113edc22f1e90a1d6de2dbec30dd6d96a19bfdda20c3bd240096c82780a50a09"
    ):
        return {}
    original = guide_text[:deletion_start] + exact_text + guide_text[deletion_start:]
    if sha256(original.encode("utf-8")).hexdigest() != (
        "a4cc10333c79e0a1eca6bc34ed07500c8b505a807531a1defa6583d541c0cc28"
    ):
        return {}
    return {
        start: start + (len(exact_text) if start >= deletion_start else 0)
        for start in range(len(guide_text) - 7)
        if not start < deletion_start < start + 8 and guide_text[start:start + 8] in exact_text
    }


def _check_prompt(prompt: str, deleted_text: str, *, exact_text=None, guide_span=None):
    if exact_text and exact_text in prompt:
        raise ValueError("Prompt contains the exact deleted text")
    if guide_span is None or not exact_text:
        if simuser.leak(prompt, deleted_text):
            raise ValueError("Prompt contains a span of eight characters from the deleted text")
        return prompt
    deleted_positions = [match.start() for match in re.finditer(f"(?={re.escape(exact_text)})", deleted_text)]
    windows = {}
    for start in range(len(deleted_text) - 7):
        window = deleted_text[start:start + 8]
        touches = any(start < pos + len(exact_text) and pos < start + 8 for pos in deleted_positions)
        windows[window] = windows.get(window, False) or touches
    left, right = guide_span
    retained_origins = w1_retained_window_origins(prompt[left:right], deleted_text, exact_text)
    for start in range(len(prompt) - 7):
        window = prompt[start:start + 8]
        if left <= start <= right - 8 and start - left in retained_origins:
            continue
        if window in windows and (windows[window] or not deleted_positions or not left <= start <= right - 8):
            raise ValueError("Prompt contains a span of eight characters from the deleted text")
    return prompt


def verified_deletion(root: Path, world: str) -> tuple[str, str, tuple[str, ...], str]:
    """Bind the deletion record to the frozen, byte-for-byte initial world guide."""
    path = root / "guides/deletions.json"
    if not path.is_file():
        raise ValueError(f"{world}: missing eligible deletion in guides/deletions.json (Task 3)")
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise ValueError("guides/deletions.json must be an array of deletion records")
    selected = [row for row in records if row.get("world") == world]
    if len(selected) != 1:
        raise ValueError(f"{world}: expected one eligible deletion in guides/deletions.json")
    row = selected[0]
    deleted = row.get("exact_text")
    leakage = row.get("leakage_text", deleted)
    labels = row.get("categories")
    count = row.get("pool_count")
    if (
        not isinstance(deleted, str) or not deleted.strip() or
        not isinstance(leakage, str) or deleted not in leakage or
        not isinstance(labels, list) or len(labels) != 2 or
        any(not isinstance(label, str) or not label.strip() for label in labels) or
        len(set(labels)) != 2 or type(count) is not int or count < 80
    ):
        raise ValueError(f"{world}: invalid deletion text, category pair or pool_count below 80")
    original = parse_guide((root / "guides/G.md").read_bytes().decode("utf-8"), "G")
    version = f"G-{world[1:]}"
    world_path = root / "guides" / world / f"{version}.md"
    if set(labels) - set(original.labels):
        raise ValueError(f"{world}: deletion categories are absent from the original guide")
    if leakage not in render(original):
        raise ValueError(f"{world}: leakage_text is not present in the original guide")
    updated = render(delete_span(original, deleted, version))
    if updated.encode("utf-8") != world_path.read_bytes():
        raise ValueError(f"{world}: guide differs from exact deletion in guides/deletions.json")
    try:
        _check_prompt(updated, leakage, exact_text=deleted, guide_span=(0, len(updated)))
    except ValueError as error:
        raise ValueError(f"{world}: {version}: {error}") from error
    return deleted, leakage, tuple(labels), updated


def _check_json_strings(value, deleted_text, exact_text):
    if isinstance(value, str):
        _check_prompt(value, deleted_text, exact_text=exact_text)
    elif isinstance(value, list):
        for child in value:
            _check_json_strings(child, deleted_text, exact_text)
    elif isinstance(value, dict):
        for key, child in value.items():
            _check_prompt(key, deleted_text, exact_text=exact_text)
            _check_json_strings(child, deleted_text, exact_text)


def _check_rules(rules, deleted_text, exact_text):
    _check_prompt(rules, deleted_text, exact_text=exact_text)
    _check_json_strings(json.loads(rules), deleted_text, exact_text)


def _checked_template(template, fields, guide_text, deleted_text, exact_text, verified_guide):
    if verified_guide != guide_text:
        return _check_prompt(_substitute(template, fields), deleted_text, exact_text=exact_text)
    before, after = template.split("{guide}", 1)
    prefix = _substitute(before, fields)
    prompt = prefix + fields["guide"] + _substitute(after, fields)
    return _check_prompt(prompt, deleted_text, exact_text=exact_text,
                         guide_span=(len(prefix), len(prefix) + len(guide_text)))


def gen_prompt(guide: Guide, examples: list[dict], deleted_text: str, *, with_reason: bool, rules: str,
               exact_text: str | None = None, verified_guide: str | None = None) -> str:
    # Check logical input as well as the JSON spelling of escaped characters.
    _check_json_strings(examples, deleted_text, exact_text)
    _check_rules(rules, deleted_text, exact_text)
    guide_text = render(guide)
    return _checked_template(prompts.GEN_PROMPT, {
        "reason_clause": "和用户给出的理由" if with_reason else "",
        "guide": f"{guide_text}\n=====规则表=====\n{rules}",
        "examples": json.dumps(examples, ensure_ascii=False, indent=2),
    }, guide_text, deleted_text, exact_text, verified_guide)


def parse_gen_output(text: str, world: str, arm: str) -> tuple[Edit, ...]:
    payload = json.loads(text)
    if not isinstance(payload, dict) or payload.keys() != set(WIDTHS):
        raise ValueError("Expected exactly the narrow, medium and broad candidates")
    edits = []
    for width in WIDTHS:
        fields = payload[width]
        if not isinstance(fields, dict) or fields.keys() != EDIT_FIELDS:
            raise ValueError(f"{width}: invalid edit fields")
        if any(not isinstance(value, str) for value in fields.values()):
            raise ValueError(f"{width}: edit fields must be strings")
        if fields["op"] not in OPS or not fields["target_title"].strip():
            raise ValueError(f"{width}: invalid edit operation or target")
        for name, limit in (("text", 150), ("applies_when", 60), ("excludes", 60)):
            value = fields[name]
            if len(value) > limit or (name != "excludes" and not value.strip()):
                raise ValueError(f"{width}: invalid {name}")
        if arm != "baseline" or width == "medium":
            edit_id = f"{world}-baseline" if arm == "baseline" else f"{world}-{arm}-{width}"
            edits.append(Edit(edit_id=edit_id, origin="generated", **fields))
    return tuple(edits)


async def _json_request(prompt, scope, parse, evidence, *, max_tokens=300):
    record = {"request_hashes": [], "errors": [], "valid": False}
    evidence[scope] = record
    for attempt in range(2):
        result = await llm.chat(llm.MODELS["STRONG"], "", prompt, max_tokens=max_tokens,
                                cache_scope=f"{scope}:{attempt}")
        record["request_hashes"].append(result["request_hash"])
        try:
            parsed = parse(result["text"])
        except ValueError as error:
            record["errors"].append(str(error))
        else:
            record["valid"] = True
            return parsed
    return None


def _parse_reason(text: str, deleted_text: str, *, exact_text=None) -> str:
    value = json.loads(text)
    reason = value.get("reason") if isinstance(value, dict) and value.keys() == {"reason"} else None
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 60:
        raise ValueError("Expected one nonempty reason with at most 60 characters")
    return _check_prompt(reason, deleted_text, exact_text=exact_text)


async def reason_examples(world, guide: Guide, examples, deleted_text: str, evidence, *, exact_text=None, verified_guide=None):
    """Precompute reasons asynchronously, then provide the synchronous simuser callback."""
    rng = Random(SEED)
    output = []
    guide_text = render(guide)
    for item_id, example in examples.items():
        _check_json_strings(example, deleted_text, exact_text)
        prompt = _checked_template(prompts.SIM_USER_REASON_PROMPT, example | {"guide": guide_text},
                                   guide_text, deleted_text, exact_text, verified_guide)
        reason = await _json_request(
            prompt,
            f"task11:{world}:reason:{item_id}",
            lambda text: _parse_reason(text, deleted_text, exact_text=exact_text),
            evidence,
        )
        if reason is None:
            raise ValueError(f"{world}: no valid simulated reason for {item_id} after retry")
        answer = simuser.answer(item_id, 0, rng, mode="label_reason", alt_labels=guide.labels,
                                reason_fn=lambda _item_id, _label: reason)
        if answer.label != example["label"] or answer.flipped or answer.leaked:
            raise ValueError(f"{world}: inconsistent simulated answer for {item_id}")
        output.append(example | {"reason": answer.reason})
    return output


async def generate_revisions(world, guide: Guide, feedback_batches, deleted_text, rules, evidence, *,
                             exact_text=None, verified_guide=None, include_label_only=True):
    _check_rules(rules, deleted_text, exact_text)

    async def generate(arm, batch):
        prompt = gen_prompt(guide, batch, deleted_text, with_reason=arm == "R", rules=rules,
                            exact_text=exact_text, verified_guide=verified_guide)

        def parse(text):
            edits = parse_gen_output(text, world, arm)
            _check_prompt(text, deleted_text, exact_text=exact_text)
            _check_json_strings(json.loads(text), deleted_text, exact_text)
            return [(edit, apply_edit(guide, edit, edit.edit_id)) for edit in edits]

        return await _json_request(prompt, f"task11:{world}:gen:{arm}", parse, evidence, max_tokens=900)

    examples = next(feedback_batches)
    with_reasons = await reason_examples(world, guide, examples, deleted_text, evidence,
                                         exact_text=exact_text, verified_guide=verified_guide)
    reasoned = await generate("R", with_reasons)
    label_only = await generate("L", list(examples.values())) if include_label_only else []
    if reasoned is None or label_only is None:
        raise ValueError(f"{world}: R or L candidate output failed validation after retry")
    baseline = await generate("baseline", list(next(feedback_batches).values()))
    if baseline is None:
        raise ValueError(f"{world}: baseline output failed validation after retry")
    return reasoned + label_only + baseline
