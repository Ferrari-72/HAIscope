from importlib import import_module
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class IavTests(unittest.TestCase):
    def module(self, name):
        try:
            return import_module(f"hai.{name}")
        except ModuleNotFoundError as error:
            if error.name != f"hai.{name}":
                raise
            self.fail(f"hai.{name} has not been implemented")

    def test_d8_w3_iav_runs_four_revisions_for_both_agents(self):
        runner = import_module("run_iav")
        cases = [
            SimpleNamespace(world="W3", revision_id=revision, agent=agent, outcomes={})
            for revision in ("narrow", "medium", "broad", "baseline")
            for agent in ("A", "B")
        ]
        with TemporaryDirectory() as directory, patch.object(runner, "PILOT", Path(directory)), \
                patch.object(runner.refs, "access_log_session"), patch.object(runner, "_run_case") as run_case:
            run_case.return_value = {}
            runner.run_world(cases, "W3")
            self.assertEqual(run_case.call_count, 8)
            self.assertTrue((Path(directory) / "runs/iav/W3/k40_seed0.json").is_file())
            with self.assertRaises(ValueError):
                runner.run_world(cases[:-1], "W3")

    def test_hyper_upper_known(self):
        hyper_upper = self.module("stats").hyper_upper
        for N, n, x, expected in [(1000, 60, 0, 47), (980, 40, 0, 69), (300, 40, 2, 42)]:
            with self.subTest(N=N, n=n, x=x):
                self.assertEqual(hyper_upper(N, n, x, 0.05), expected)

    def test_hyper_upper_includes_exact_alpha_boundary(self):
        # With 13 events among 16 items, P(X <= 0 | n=2) = 3/120 = 0.025.
        self.assertEqual(self.module("stats").hyper_upper(16, 2, 0, 0.025), 13)

    def test_hyper_lower_zero(self):
        hyper_lower = self.module("stats").hyper_lower
        for N, n, alpha in [(320, 40, 0.05), (42, 30, 0.025), (0, 0, 0.05)]:
            with self.subTest(N=N, n=n, alpha=alpha):
                self.assertEqual(hyper_lower(N, n, 0, alpha), 0)

    def test_hyper_bounds_when_all_items_are_observed(self):
        stats = self.module("stats")
        self.assertEqual(stats.hyper_lower(20, 20, 7, 0.05), 7)
        self.assertEqual(stats.hyper_upper(20, 20, 7, 0.05), 7)

    def test_estimate_combines_prefix_and_audit_with_split_alpha(self):
        estimate = self.module("iav").estimate
        self.assertEqual(
            estimate(2, {"S1": (50, 12, 0), "S2": (75, 15, 1)}),
            {"point": 7.0, "upper": 35, "lower": 3},
        )
        self.assertEqual(estimate(2, {}), {"point": 2.0, "upper": 2, "lower": 2})

    def test_estimate_unbiased_mc(self):
        results = self.monte_carlo_estimates()
        mean = sum(result["point"] for result in results) / len(results)
        self.assertAlmostEqual(mean, 12, delta=0.3)

    def test_upper_covers_mc(self):
        results = self.monte_carlo_estimates()
        coverage = sum(result["upper"] >= 12 for result in results) / len(results)
        self.assertGreaterEqual(coverage, 0.95)

    def monte_carlo_estimates(self):
        estimate = self.module("iav").estimate
        rng = Random(20261202)
        return [
            estimate(0, {"S1": (320, 40, sum(item < 12 for item in rng.sample(range(320), 40)))})
            for _ in range(5000)
        ]

    def test_prefix_audit_disjoint(self):
        prefix_audit = self.module("iav").prefix_audit
        ids = [f"item{i:02}" for i in range(32)]
        iav_score = dict(zip(ids, range(len(ids), 0, -1)))
        strata = dict.fromkeys(ids[:12], "S1") | dict.fromkeys(ids[12:], "S2")
        prefix, audit = prefix_audit(ids, iav_score, strata, k=12, seed=20261202)
        self.assertEqual(prefix, ids[:6])
        self.assertEqual({h: len(sample) for h, sample in audit.items()}, {"S1": 1, "S2": 5})
        for stratum, sample in audit.items():
            self.assertTrue(all(strata[item] == stratum for item in sample))
        selected = prefix + audit["S1"] + audit["S2"]
        self.assertEqual(len(selected), 12)
        self.assertEqual(len(set(selected)), 12)

    def test_prefix_audit_assigns_only_nonempty_strata(self):
        prefix_audit = self.module("iav").prefix_audit
        ids = ["a", "b", "c"]
        iav_score = {"a": 1, "b": 0.5, "c": 0}
        strata = {"a": "S1", "b": "S2", "c": "S2"}
        prefix, audit = prefix_audit(ids, iav_score, strata, k=3, seed=20261202)
        self.assertEqual(prefix, ["a"])
        self.assertEqual(set(audit), {"S2"})
        self.assertCountEqual(audit["S2"], ["b", "c"])

    def test_scores_apply_all_five_formulas(self):
        scores = self.module("iav").scores
        actual = scores(
            ["a", "b"], scope={"a": 0.5, "b": 1}, proxy_flip={"a": 1, "b": 0},
            cat_hit={"a": 1, "b": 0}, sim={"a": 0.25, "b": 1},
            old_disagree={"a": 0, "b": 1}, proxy_disagree={"a": 1, "b": 1},
        )
        self.assertEqual(actual, {
            "iav": {"a": 2.625, "b": 1.5},
            "iav_noinfo": {"b": 2, "a": 1},
            "text": {"b": 1, "a": 0.25},
            "disagree": {"b": 1, "a": 0},
            "flip": {"a": 1, "b": 0},
        })
        self.assertEqual(list(actual["iav"]), ["a", "b"])
        self.assertEqual(list(actual["iav_noinfo"]), ["b", "a"])

    def test_iav_noinfo_ignores_revision(self):
        scores = self.module("iav").scores
        ids = ["a", "b", "c"]
        old_disagree = {"a": 0, "b": 1, "c": 0}
        proxy_disagree = {"a": 0, "b": 0, "c": 1}
        zero = dict.fromkeys(ids, 0)
        revised = {"a": 1, "b": 0, "c": 0}
        before = scores(
            ids, scope=zero, proxy_flip=zero, cat_hit=zero, sim=zero,
            old_disagree=old_disagree, proxy_disagree=proxy_disagree,
        )
        after = scores(
            ids, scope=revised, proxy_flip=revised, cat_hit=revised, sim=revised,
            old_disagree=old_disagree, proxy_disagree=proxy_disagree,
        )
        self.assertEqual(list(before["iav_noinfo"]), list(after["iav_noinfo"]))
        self.assertEqual(list(after["iav"])[0], "a")

    def test_select_topk_ranks_scores_and_breaks_ties_by_seed(self):
        select_topk = self.module("iav").select_topk
        scores = {"a": 2, "b": 2, "c": 2, "d": 3}
        self.assertEqual(select_topk(scores, 4), ["d", "a", "c", "b"])
        self.assertEqual(select_topk(scores, 2), ["d", "a"])
        self.assertEqual(select_topk(scores, 0), [])

    def test_random_k_samples_without_replacement_by_seed(self):
        random_k = self.module("iav").random_k
        self.assertEqual(random_k(["a", "b", "c", "d"], 3, 20261202), ["b", "c", "d"])
