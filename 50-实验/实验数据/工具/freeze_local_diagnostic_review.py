"""Freeze equal-count review queues from two local formatting variants."""

import argparse
from pathlib import Path

from replay_diagnostic_selection import digest, encode, rank, read, validate_signals


VARIANTS = ("zero_first", "one_first")


def collect(trial, prespec, corpus):
    ids = [item["id"] for item in prespec["cases"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate IDs in candidate pool")
    results = {}
    hashes = {}
    for variant in VARIANTS:
        preset_path = trial / variant / "preset.json"
        answer_path = trial / variant / "old.json"
        preset, answer = read(preset_path), read(answer_path)
        if (preset["instruction"] != prespec["instruction_by_variant"][variant]
                or preset["cases"] != prespec["cases"] or preset["patch"]
                or answer["manifest"]["preset_sha256"] != digest(preset_path.read_bytes())
                or answer["stage"] != "old" or set(answer["records"]) != set(ids)):
            raise ValueError(f"{variant}: result differs from the prespecified variant")
        manifest = {k: v for k, v in answer["manifest"].items() if k != "preset_sha256"}
        if any(manifest[k + "_sha256"] != prespec["input_sha256"][k] for k in ("corpus", "guide")):
            raise ValueError(f"{variant}: guide or corpus differs from the pre-run record")
        results[variant] = (manifest, answer["records"])
        hashes[variant] = {"preset": digest(preset_path.read_bytes()), "responses": digest(answer_path.read_bytes())}
    if results[VARIANTS[0]][0] != results[VARIANTS[1]][0]:
        raise ValueError("The two formatting variants use different runtime or model settings")

    included, excluded = {}, {}
    for case_id in ids:
        values = [results[variant][1][case_id] for variant in VARIANTS]
        if any(r["status"] != "valid" or type(r["label"]) is not int or r["label"] not in (0, 1) for r in values):
            excluded[case_id] = [r["status"] for r in values]
            continue
        responses = [{
            "request_id": f"{case_id}--{variant}", "label": row["label"], "reason": row.get("reason") or "",
            "evidence": [row["evidence"]] if row.get("evidence") else [],
        } for variant, row in zip(VARIANTS, values)]
        included[case_id] = {"text": corpus[int(case_id)]["content"], "responses": responses,
                             "disagreement_slots": int(values[0]["label"] != values[1]["label"])}
    return included, excluded, hashes


def freeze(args):
    spec = args.trial / "prespec.json"
    prespec = read(spec)
    guide = args.guide.read_bytes()
    corpus_bytes = args.corpus.read_bytes()
    if (prespec["input_sha256"]["guide"] != digest(guide)
            or prespec["input_sha256"]["corpus"] != digest(corpus_bytes)):
        raise ValueError("Guide or corpus differs from the pre-run record")
    pool, excluded, hashes = collect(args.trial, prespec, read(args.corpus))
    signals = read(args.signals)
    validate_signals(signals, pool, guide.decode("utf-8-sig"))
    budget = prespec["budget_per_arm"]
    arms = rank(pool, signals, budget)
    selected = sorted(set().union(*arms.values()))
    refs = {i: digest(encode([prespec["seed"], i]))[:16] for i in selected}
    if len(set(refs.values())) != len(refs):
        raise ValueError("Duplicate review IDs")
    packet = []
    request_ids = {}
    for i in sorted(selected, key=refs.get):
        responses = sorted(pool[i]["responses"], key=lambda r: digest(encode([prespec["seed"], r["request_id"]])))
        request_ids[i] = [r["request_id"] for r in responses]
        packet.append({"review_id": refs[i], "text": pool[i]["text"],
                       "responses": [{k: r[k] for k in ("label", "reason", "evidence")} for r in responses]})
    packet_bytes = encode({"guide_sha256": digest(guide), "items": packet})
    disagreements = {i: row["disagreement_slots"] for i, row in pool.items()}
    manifest = {
        "status": prespec["status"], "budget_per_arm": budget, "pool_size": len(pool),
        "seed": prespec["seed"], "arm_order": arms, "review_ids": refs, "request_ids": request_ids,
        "signals": signals, "disagreement_slots": disagreements, "excluded_invalid_pair": excluded,
        "baseline_disagreement_count": sum(disagreements.values()),
        "input_sha256": {"guide": digest(guide), "corpus": digest(corpus_bytes),
                         "prespec": digest(spec.read_bytes()), "variants": hashes,
                         "signals": digest(args.signals.read_bytes()), "tool": digest(Path(__file__).read_bytes())},
        "review_packet_sha256": digest(packet_bytes),
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_bytes(encode(manifest))
    (args.output / "review-packet.json").write_bytes(packet_bytes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("trial", "corpus", "guide", "signals", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    try:
        freeze(args)
    except (ValueError, IndexError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
