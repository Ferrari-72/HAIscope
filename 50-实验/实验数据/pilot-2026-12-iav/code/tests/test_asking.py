import json
from math import ceil, log2
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from hai import refs, simuser
from hai.asking import eig, run_session
from hai.schemas import Answer, Item
from run_asking import evaluate_oracle, parse_reason, reason_prompt, run_label_sessions, run_reasons, summarize_sessions


def session(cands, boundary, labels, *, method="eig", eps_m=0.0, **options):
    responses = iter(labels)

    def answer_fn(item_id, eps, rng):
        return Answer(item_id, next(responses), None, False, False)

    return run_session(
        cands, boundary, method=method, eps_true=0, eps_m=eps_m,
        n_labels=3, rng=Random(0), answer_fn=answer_fn, **options,
    )


class AskingTests(unittest.TestCase):
    def test_eig_prefers_splitting_item(self):
        post = dict.fromkeys(("true", "other", "third"), 1 / 3)
        split = eig(post, {"true": "A", "other": "B", "third": "C"}, 3, 0.1)
        same = eig(post, dict.fromkeys(post, "A"), 3, 0.1)
        self.assertGreater(split, same)
        self.assertEqual(same, 0)

    def test_noiseless_converges(self):
        items = ["x1", "x2", "x3"]
        cands = {"true": dict.fromkeys(items, "A"), "other": dict.fromkeys(items, "B"),
                 "third": dict.fromkeys(items, "C")}
        result = session(cands, list(reversed(items)), ["A", "A", "A"])
        self.assertEqual(result["chosen"], "true")
        self.assertLessEqual(result["n_q"], ceil(log2(len(cands) + 1)) + 1)
        self.assertEqual(result["asked"][0], "x1")
        self.assertEqual(result["stopped_by"], "posterior")

    def test_hard_eliminates_on_error(self):
        cands = {"true": {"x1": "A"}, "other": {"x1": "B"}}
        result = session(cands, ["x1"], ["B"], method="hard", eps_m=0.1)
        self.assertEqual(result["posterior"], {"true": 0, "other": 0.75, "none": 0.25})

    def test_noisy_survives_error(self):
        items = ["x1", "x2", "x3", "x4", "x5"]
        cands = {"true": dict.fromkeys(items, "A"), "other": dict.fromkeys(items, "B")}
        result = session(cands, items, ["B", "A", "A", "A"], eps_m=0.1, max_q=4)
        self.assertEqual(result["chosen"], "true")
        self.assertEqual(result["asked"], items[:4])
        self.assertEqual(result["n_q"], 4)
        self.assertEqual(result["stopped_by"], "max_q")

    def test_none_wins_when_no_match(self):
        cands = {"true": {"x1": "A"}, "other": {"x1": "B"}, "none": {}}
        for method in ("hard", "eig", "random"):
            with self.subTest(method=method):
                result = session(cands, ["x1"], ["C"], method=method)
                self.assertEqual(result["chosen"], "none")
                self.assertEqual(result["posterior"], {"true": 0, "other": 0, "none": 1})


class AskingOracleTests(unittest.TestCase):
    def test_d8_w3_label_sessions_use_only_r(self):
        inputs = SimpleNamespace(
            world="W3", digest="test", labels=("A", "B"), dev_text={"dev": ""},
            feedback_ids=set(), candidates={
                "R": {"none": {}, "r1": {"dev": "A"}, "r2": {"dev": "A"}, "r3": {"dev": "A"}},
            },
        )
        responses = run_label_sessions(inputs)
        self.assertEqual(set(responses["boundaries"]), {"R"})
        self.assertEqual(len(responses["trials"]), 900)
        self.assertTrue(all(trial["group"] == "R" for trial in responses["trials"]))

    def test_d9_outcome_coverage_and_positive_ties(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            for world in ("W1", "W2", "W3"):
                with self.subTest(world=world):
                    paths = {}
                    for revision, a, b in (
                        ("r1", "fix", "still_right"), ("r2", "still_right", "fix"),
                        ("r3", "still_right", "regress"), ("l1", "still_right", "still_right"),
                        ("l2", "invalid", "still_right"), ("l3", "regress", "still_right"),
                        ("baseline", "still_right", "still_right"),
                    ):
                        path = Path(directory) / f"{world}-{revision}.jsonl"
                        rows = [("A", "dev", "fix"), ("A", "test", a), ("B", "test", b)]
                        if world == "W2":
                            rows.append(("B", "dev", "regress"))
                        path.write_text("".join(json.dumps({
                            "revision_id": revision, "agent": agent, "item_id": item_id, "kind": kind,
                        }) + "\n" for agent, item_id, kind in rows), encoding="utf-8")
                        paths[revision] = path
                    inputs = SimpleNamespace(
                        world=world, evaluation_items=[
                            Item(split, "socialtc", "", split, ()) for split in ("dev", "test")
                        ],
                        candidates={"R": {"none", "r1", "r2", "r3"}, "L": {"none", "l1", "l2", "l3"}},
                        outcome_paths=paths,
                    )
                    groups = evaluate_oracle(inputs)["groups"]
                    self.assertEqual(groups["R"]["net"], {"r1": 1, "r2": 1, "r3": -1})
                    self.assertEqual(groups["R"]["correct"], ["r1", "r2"])
                    self.assertEqual(groups["R"]["tie_count"], 2)
                    self.assertEqual(groups["L"]["correct"], ["none"])
                    self.assertEqual(groups["L"]["tie_count"], 0)
                    self.assertEqual(groups["L"]["invalid"]["l2"], 1)
                    rejected = paths["baseline"]
                    lines = rejected.read_text(encoding="utf-8").splitlines(keepends=True)
                    rejected.write_text("".join(lines[:-1]), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, "incomplete Task 12 outcome coverage"):
                        evaluate_oracle(inputs)

    def test_both_positive_ties_count_as_correct(self):
        rows = [
            {"n_q": 0, "stopped_by": "posterior", "chosen": choice, "answers": []}
            for choice in ("r1", "r2", "r3", "none")
        ]
        self.assertEqual(summarize_sessions(rows, ["r1", "r2"])[2], 0.5)
        self.assertEqual(summarize_sessions(rows, ["none"])[2], 0.25)


class AskingReasonTests(unittest.IsolatedAsyncioTestCase):
    def inputs(self, directory=None):
        retained = "无实质内容的客套"
        guide = f"# Guide\n{retained}\n"
        return SimpleNamespace(
            world="W3", directory=directory, digest="fixed",
            guide=guide, verified_guide=guide,
            deleted="不包含：单向信息发布、无实质内容的客套话",
            exact_text="单向信息发布", dev_text={"allowed": "safe", "blocked": retained},
        )

    async def test_d7_reason_stage_checks_guide_and_output(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as directory:
            inputs = self.inputs(Path(directory))
            label_run = {"input_sha256": inputs.digest, "trials": [{
                "group": "R", "answers": [{"item_id": i, "label": "A"} for i in inputs.dev_text],
            }]}
            (inputs.directory / "label_trials.json").write_text(json.dumps(label_run), encoding="utf-8")
            rejection = {"text": json.dumps({"reason": inputs.exact_text}), "request_hash": "one"}
            success = {"text": '{"reason":"safe"}', "request_hash": "two"}
            with patch("run_asking.llm.run_batch", side_effect=[[rejection], [success]]) as batch:
                await run_reasons(inputs)
            self.assertEqual(batch.await_count, 2)
            self.assertIn(inputs.guide, batch.await_args_list[0].args[0][0]["user"])
            cache = json.loads((inputs.directory / "reason_cache.json").read_bytes())
            records = {row["item_id"]: row for row in cache["responses"]}
            self.assertEqual(records["allowed"]["errors"], ["response_leak"])
            self.assertEqual(records["allowed"]["request_hashes"], ["one", "two"])
            self.assertEqual(records["allowed"]["reason"], "safe")
            self.assertEqual(records["blocked"]["errors"], ["prompt_leak"])
            self.assertEqual(records["blocked"]["request_hashes"], [])

    def test_d7_reason_never_exempts_unverified_guide_or_cross_field_window(self):
        inputs = self.inputs()
        inputs.verified_guide = None
        with self.assertRaisesRegex(ValueError, "eight"):
            reason_prompt(inputs, "allowed", "A")
        inputs.verified_guide = inputs.guide = "无实质内"
        inputs.dev_text["allowed"] = "容的客套"
        with patch("run_asking.SIM_USER_REASON_PROMPT", "{guide}{text}/{label}"):
            with self.assertRaisesRegex(ValueError, "eight"):
                reason_prompt(inputs, "allowed", "A")
        for text in (json.dumps({"reason": inputs.exact_text}), '{"reason":"无实质内容的客套"}'):
            self.assertEqual(parse_reason(text, inputs.deleted, exact_text=inputs.exact_text), (None, True))


class SimuserTests(unittest.TestCase):
    def test_leak_detects_8gram(self):
        deleted = "上下甲乙丙丁戊己庚辛左右"
        self.assertTrue(simuser.leak("原因甲乙丙丁戊己庚辛说明", deleted))
        self.assertFalse(simuser.leak("原因甲乙丙丁戊己庚说明", deleted))

    def test_simuser_ref_purpose(self):
        with TemporaryDirectory() as tmp:
            source, log = Path(tmp) / "refs.jsonl", Path(tmp) / "ref_access.jsonl"
            source.write_text('{"item_id": "x1", "label": "A"}\n', encoding="utf-8")
            with patch.object(refs, "REFS_PATH", source), patch.object(refs, "ACCESS_LOG_PATH", log):
                result = simuser.answer(
                    "x1", 1, Random(0), mode="label_reason", alt_labels=["A", "B"],
                    reason_fn=lambda item_id, label: f"{item_id}/{label}",
                )
            actual = [json.loads(line)["purpose"] for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(actual, ["sim_user"])
        self.assertEqual(result, Answer("x1", "B", "x1/B", True, False))
