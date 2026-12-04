import unittest

from replay_regression_selection import curve, order_cases, valid_labels


class RegressionSelectionTests(unittest.TestCase):
    def test_impact_covers_distinct_families_before_repeating(self):
        pool = {
            "1": {"text": "具体攻击", "family": "first"},
            "2": {"text": "其他示例", "family": "first"},
            "3": {"text": "讨论", "family": "second"},
            "4": {"text": "具体攻击", "family": "other"},
        }
        description = {"priority": ["first", "second"], "patch": "核查具体攻击"}
        orders, lexical = order_cases(pool, description, "fixed")
        self.assertIn(orders["impact"][0], ("1", "2"))
        self.assertEqual(orders["impact"][1], "3")
        self.assertEqual(orders["impact"][-1], "4")
        self.assertEqual(set(orders["patch_similarity"][:2]), {"1", "4"})
        self.assertEqual(order_cases(dict(reversed(list(pool.items()))), description, "fixed"), (orders, lexical))

    def test_a_flip_is_not_necessarily_a_regression(self):
        a = {"fixed": 0, "wrong": 0, "unresolved": 0, "missing": 1}
        b = {"fixed": 1, "wrong": 1, "unresolved": 1, "missing": None}
        expected = {"fixed": 1, "wrong": 0, "missing": 1}
        points = curve(list(a), expected, a, b, 4)
        self.assertEqual(points[0]["regressed"], [])
        self.assertEqual(points[-1], {
            "budget": 4, "regressed": ["wrong"], "fixed": ["fixed"],
            "unresolved_expectation": ["unresolved"], "missing_pair": ["missing"],
        })

    def test_unknown_model_labels_are_not_inferred_from_status(self):
        self.assertEqual(valid_labels({"a": {"label": None, "status": "missing"}}, ["a"]), {"a": None})
        with self.assertRaises(ValueError):
            valid_labels({"a": {"label": 0, "status": "invalid"}}, ["a"])
        with self.assertRaises(ValueError):
            valid_labels({"a": {"label": True, "status": "valid"}}, ["a"])


if __name__ == "__main__":
    unittest.main()
