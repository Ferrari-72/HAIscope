"""Score one model's paired binary labels against a frozen evaluation cohort."""

import argparse
import json
from pathlib import Path

STRATA = ('target', 'neighbor', 'preserve')
COUNTS = ('n', 'paired', 'old_correct', 'new_correct', 'fixed', 'regressed',
          'stayed_correct', 'stayed_wrong', 'missing')
TRANSITIONS = {
    (False, True): 'fixed',
    (True, False): 'regressed',
    (True, True): 'stayed_correct',
    (False, False): 'stayed_wrong',
}


def _binary(value):
    return type(value) is int and value in (0, 1)


def score(cases, old, new, *, valid_label=_binary):
    expected = {}
    for case in cases:
        case_id, stratum, label = case['id'], case['stratum'], case['expected']
        if not isinstance(case_id, str) or not case_id or case_id in expected:
            raise ValueError(f'Invalid or duplicate case ID: {case_id!r}')
        if stratum not in STRATA or not valid_label(label):
            raise ValueError(f'Invalid stratum or unconfirmed expectation: {case_id}')
        expected[case_id] = (stratum, label)

    for name, predictions in (('old', old), ('new', new)):
        for case_id, value in predictions.items():
            if case_id not in expected or (value is not None and not valid_label(value)):
                raise ValueError(f'Invalid {name} prediction: {case_id}')

    result = {stratum: dict.fromkeys(COUNTS, 0) for stratum in STRATA}
    for case_id, (stratum, label) in expected.items():
        counts = result[stratum]
        counts['n'] += 1
        a, b = old.get(case_id), new.get(case_id)
        if a is None or b is None:
            counts['missing'] += 1
            continue
        before, after = a == label, b == label
        counts['paired'] += 1
        counts['old_correct'] += before
        counts['new_correct'] += after
        counts[TRANSITIONS[before, after]] += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases', type=Path, help='JSON array of {id, stratum, expected}')
    parser.add_argument('old', type=Path, help='JSON object mapping IDs to 0, 1, or null')
    parser.add_argument('new', type=Path, help='JSON object mapping IDs to 0, 1, or null')
    args = parser.parse_args()
    try:
        inputs = (json.loads(path.read_text(encoding='utf-8-sig'))
                  for path in (args.cases, args.old, args.new))
        print(json.dumps(score(*inputs), indent=2))
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
