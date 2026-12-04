"""Apply equal-length frozen review queues to a task-defined label domain."""

import argparse
from pathlib import Path

from replay_diagnostic_selection import digest, encode, read
from replay_impact_reviews import review_prefix


def evaluate(frozen, pair, references):
    ids = frozen["case_ids"]
    orders = frozen["orders"]
    if (not ids or len(ids) != len(set(ids)) or not orders or not references.keys() <= set(ids)
            or set(ids) != pair["old"].keys() or set(ids) != pair["new"].keys()):
        raise ValueError("The pair, references and frozen pool do not match")
    budget = frozen["budget"]
    if type(budget) is not int or not 1 <= budget <= len(ids) or any(len(order) != budget for order in orders.values()):
        raise ValueError("Review queues must have the same valid budget")
    return {
        "scope": frozen["scope"],
        "budget": budget,
        "queues": {
            name: review_prefix(order, references.get, pair["old"], pair["new"], domain=frozen["label_domain"])
            for name, order in orders.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("freeze", "pair", "references", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    paths = (args.freeze, args.pair, args.references)
    result = evaluate(*(read(path) for path in paths))
    result["input_sha256"] = {key: digest(path.read_bytes())
                              for key, path in zip(("freeze", "pair", "references"), paths, strict=True)}
    data = encode(result)
    if args.output.exists():
        if args.output.read_bytes() != data:
            raise ValueError("Saved report differs from replay")
    else:
        with args.output.open("xb") as output:
            output.write(data)


if __name__ == "__main__":
    main()
