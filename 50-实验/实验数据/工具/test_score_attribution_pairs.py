import unittest

from score_attribution_pairs import score


class AttributionPairTests(unittest.TestCase):
    def setUp(self):
        self.cases = [
            {'id': 'a', 'stratum': 'target', 'expected': 1},
            {'id': 'b', 'stratum': 'target', 'expected': 0},
            {'id': 'c', 'stratum': 'neighbor', 'expected': 1},
            {'id': 'd', 'stratum': 'preserve', 'expected': 0},
            {'id': 'e', 'stratum': 'preserve', 'expected': 0},
        ]
        self.old = {'a': 0, 'b': 1, 'c': 1, 'd': 0, 'e': 0}
        self.new = {'a': 1, 'b': 1, 'c': 0, 'd': 0, 'e': None}

    def test_separates_fix_regression_and_missing(self):
        result = score(self.cases, self.old, self.new)
        self.assertEqual(result['target'], dict(n=2, paired=2, old_correct=0, new_correct=1,
                                               fixed=1, regressed=0, stayed_correct=0,
                                               stayed_wrong=1, missing=0))
        self.assertEqual(result['neighbor']['regressed'], 1)
        self.assertEqual(result['preserve']['missing'], 1)
        self.assertEqual(result['preserve']['paired'], 1)
        self.assertEqual(result['preserve']['stayed_correct'], 1)

    def test_rejects_unknown_ids_and_nonbinary_labels(self):
        with self.assertRaises(ValueError):
            score(self.cases, {**self.old, 'extra': 0}, self.new)
        with self.assertRaises(ValueError):
            score(self.cases, {**self.old, 'a': True}, self.new)

    def test_rejects_duplicate_or_missing_reference(self):
        with self.assertRaises(ValueError):
            score(self.cases + self.cases[:1], self.old, self.new)
        with self.assertRaises(ValueError):
            score([{**self.cases[0], 'expected': None}, *self.cases[1:]], self.old, self.new)

    def test_missing_keys_are_missing_not_incorrect(self):
        result = score(self.cases, {}, {})
        self.assertEqual(result['target']['missing'], 2)
        self.assertEqual(result['target']['paired'], 0)
