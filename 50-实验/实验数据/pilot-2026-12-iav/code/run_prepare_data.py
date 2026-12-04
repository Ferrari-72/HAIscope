import json
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

from hai.data import load_socialtc, load_toxicn, split


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    script = Path(__file__).resolve()
    source = script.parents[4] / "30-数据"
    output = script.parents[1] / "data"

    socialtc = load_socialtc(
        source / "ANT-A/upstream/benchmark/social_text_classification"
        / "social_text_classification_parsed_zh.json"
    )
    toxicn = load_toxicn(source / "ToxiCN/sources/official_c2hkhhs4/ToxiCN_1.0.csv")
    datasets = {
        "socialtc": split(socialtc, n_total=min(700, len(socialtc)), n_seed=60),
        "toxicn": split(toxicn, n_total=400, n_seed=60),
    }

    output.mkdir(parents=True, exist_ok=True)
    for dataset, pairs in datasets.items():
        # Raw SocialTC votes would expose the reference label outside the access log.
        write_jsonl(output / f"{dataset}.jsonl", (
            asdict(replace(item, votes=())) for item, _ in pairs
        ))
        split_counts = Counter(item.split for item, _ in pairs)
        print(f"{dataset} splits: {json.dumps(split_counts)}")
    write_jsonl(output / "refs.jsonl", (
        {"item_id": item.id, "label": label}
        for pairs in datasets.values()
        for item, label in pairs
    ))

    socialtc_labels = Counter(label for _, label in datasets["socialtc"])
    socialtc_dev_test_labels = Counter(
        label for item, label in datasets["socialtc"] if item.split in {"dev", "test"}
    )
    print(f"socialtc labels: {json.dumps(socialtc_labels, ensure_ascii=False, sort_keys=True)}")
    print("socialtc dev+test labels: "
          f"{json.dumps(socialtc_dev_test_labels, ensure_ascii=False, sort_keys=True)}")
    print(f"socialtc eligible: {len(socialtc)}")
    print(f"refs rows: {sum(map(len, datasets.values()))}")


if __name__ == "__main__":
    main()
