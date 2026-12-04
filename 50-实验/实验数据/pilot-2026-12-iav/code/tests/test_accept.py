import unittest
from importlib import import_module
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from hai.schemas import Annotation, Guide, Item, Outcome


def estimates(*, fix=6, fix_lower=1, regress=5, reg_upper=5, s2_upper=2):
    return {
        "fix": {"point": fix, "lower": fix_lower},
        "regress": {"point": regress, "upper": reg_upper},
        "s2_changes": {"point": 0, "upper": s2_upper},
    }


def full_pool(*, fixes, regressions, s2_changes=2):
    rows = []
    for index in range(100):
        in_s2 = index < 20
        old, new, kind = "y", "y", "still_wrong"
        if index < s2_changes:
            new = "z"
        elif 20 <= index < 20 + fixes:
            new, kind = "ref", "fix"
        elif 30 <= index < 30 + regressions:
            old, new, kind = "ref", "y", "regress"
        rows.append((Outcome("r1", "A", f"test-{index}", old, new, "ref", kind), in_s2))
    return rows


class AcceptTests(unittest.TestCase):
    def module(self, name):
        try:
            return import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise
            self.fail(f"{name} has not been implemented")

    def test_accept_all_pass(self):
        decide = self.module("hai.accept").decide
        self.assertEqual(decide(estimates(), estimates(), 100, 20), ("accept", []))

    def test_pending_lists_failures(self):
        decide = self.module("hai.accept").decide
        self.assertEqual(
            decide(estimates(reg_upper=6), estimates(), 100, 20),
            ("pending", ["A: reg_upper / N <= 0.05"]),
        )

    def test_one_agent_fails_blocks(self):
        decide = self.module("hai.accept").decide
        self.assertEqual(
            decide(estimates(), estimates(fix=5), 100, 20),
            ("pending", ["B: fix_hat - reg_hat > 0"]),
        )

    def test_minimum_fix_and_maximum_s2_change(self):
        decide = self.module("hai.accept").decide
        self.assertEqual(
            decide(estimates(fix_lower=0, s2_upper=3), estimates(s2_upper=0), 100, 20),
            ("pending", ["A: fix_lower >= 1", "A: s2_change_upper / N_S2 <= 0.10"]),
        )

    def test_empty_s2_passes_with_no_changes(self):
        decide = self.module("hai.accept").decide
        self.assertEqual(
            decide(estimates(s2_upper=0), estimates(s2_upper=0), 100, 0),
            ("accept", []),
        )

    def test_truly_good_exact_thresholds_in_both_agents(self):
        truly_good = self.module("hai.accept").truly_good
        acceptable = full_pool(fixes=6, regressions=5)
        self.assertTrue(truly_good(acceptable, acceptable))
        self.assertFalse(truly_good(acceptable, full_pool(fixes=5, regressions=5)))
        self.assertFalse(truly_good(acceptable, full_pool(fixes=7, regressions=6)))
        self.assertFalse(truly_good(acceptable, full_pool(fixes=6, regressions=5, s2_changes=3)))

    def test_invalid_remains_in_full_pool_denominator(self):
        truly_good = self.module("hai.accept").truly_good
        rows = full_pool(fixes=6, regressions=5)
        rows[99] = (Outcome("r1", "A", "test-99", "ref", None, "ref", "invalid"), False)
        self.assertTrue(truly_good(rows, rows))

    def test_invalid_s2_label_transition_is_not_a_change_event(self):
        truly_good = self.module("hai.accept").truly_good
        rows = full_pool(fixes=6, regressions=5)
        rows[19] = (Outcome("r1", "A", "test-19", "ref", None, "ref", "invalid"), True)
        self.assertTrue(truly_good(rows, rows))

    def test_result_uses_sample_for_decision_and_full_pool_for_evaluation(self):
        evaluate = self.module("run_accept").evaluate
        audits = {agent: {"estimates": estimates(), "N_S2": 20, "strata": {
            f"test-{index}": "S2" if index < 20 else "S1" for index in range(100)
        }} for agent in ("A", "B")}
        rows = {"A": full_pool(fixes=6, regressions=5), "B": full_pool(fixes=5, regressions=5)}
        result = evaluate("W1", "r1", audits, lambda: {
            agent: {record.item_id: record for record, _ in pairs} for agent, pairs in rows.items()
        })
        self.assertEqual(result["decision"], "accept")
        self.assertFalse(result["truly_good"])
        self.assertEqual(result["failures"], [])

    def test_task12_outcomes_are_validated_on_dev_and_test_but_return_only_test(self):
        run_accept = self.module("run_accept")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "results" / "outcomes" / "r1.jsonl"
            path.parent.mkdir(parents=True)
            rows = [{"revision_id": "r1", "agent": agent, "item_id": item_id, "old": "y", "new": "ref",
                     "ref": "ref", "kind": "fix"}
                    for agent in ("A", "B") for item_id in ("dev-1", "test-1")]
            path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
            with patch.object(run_accept, "PILOT", root):
                full = {agent: {"dev-1", "test-1"} for agent in ("A", "B")}
                result = run_accept.read_outcomes("r1", full, {"test-1"})
                self.assertEqual(set(result["A"]), {"test-1"})
                self.assertEqual(set(result["B"]), {"test-1"})

                mixed = {"A": {"dev-1", "test-1"}, "B": {"test-1"}}
                with self.assertRaisesRegex(ValueError, "invalid full-pool outcome"):
                    run_accept.read_outcomes("r1", mixed, {"test-1"})
                rows = [row for row in rows if (row["agent"], row["item_id"]) != ("B", "dev-1")]
                path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
                self.assertEqual(run_accept.read_outcomes("r1", mixed, {"test-1"}), result)
                with self.assertRaisesRegex(ValueError, "incomplete Task 12 outcome coverage"):
                    run_accept.read_outcomes("r1", full, {"test-1"})

    def test_unresolved_posterior_tie_keeps_initial_delivery(self):
        final_version = self.module("hai.deliver").final_version
        self.assertEqual(final_version("r1", "accept"), "v1.1")
        self.assertEqual(final_version("r1", "accept", posterior_tied=True), "v1.0")

    def test_delivery_excludes_only_the_selected_candidates_two_audits(self):
        deliver = self.module("run_deliver")
        ids = [f"test-{index}" for index in range(100)]
        items = [Item(item_id, "socialtc", "", "test", ()) for item_id in ids]
        revisions = [SimpleNamespace(id=revision) for revision in ("r1", "r2")]
        results = {revision.id: {"world": "W2", "revision_id": revision.id, "decision": "pending"}
                   for revision in revisions}
        cases = []
        for revision, agent, offset in [("r1", "A", 0), ("r1", "B", 10), ("r2", "A", 50), ("r2", "B", 60)]:
            sampled = ids[offset:offset + 40]
            cases.append({"world": "W2", "revision_id": revision, "agent": agent, "k": 40, "seed": 0,
                          "strata": dict.fromkeys(ids, "S1"), "components": {}, "prefix": sampled[:20],
                          "audit": {"S1": sampled[20:]}, "observed": [{"item_id": item_id} for item_id in sampled]})
        sources = [SimpleNamespace(revision_id=case["revision_id"], agent=case["agent"],
                                   components={}, provenance={}, outcomes={}) for case in cases]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            audit_path = root / "runs/iav/W2/k40_seed0.json"
            audit_path.parent.mkdir(parents=True)
            audit_path.write_text(json.dumps({"cases": cases}), encoding="utf-8")
            accept_path = root / "runs/accept/W2.json"
            accept_path.parent.mkdir(parents=True)
            accept_path.write_text(json.dumps({
                "world": "W2", "audits": cases, "iav_source": "runs/iav/W2/k40_seed0.json",
                "iav_source_sha256": sha256(audit_path.read_bytes()).hexdigest(),
                "iav_verify_ids": ids, "results": list(results.values()),
            }), encoding="utf-8")
            with (patch.object(deliver, "PILOT", root), patch.object(deliver.llm, "RUNS_DIR", root / "runs"),
                  patch.object(deliver, "load_cases", return_value=sources), patch.object(deliver, "verify_audit"),
                  patch.object(deliver, "_prepare", return_value=(ids, {}, {"iav": {}})),
                  patch.object(deliver, "read_revision_outcomes", return_value={"A": {}, "B": {}}),
                  patch.object(deliver.run_accept, "evaluate", side_effect=lambda w, r, *args: results[r])):
                selected = deliver.social_evaluation("W2", "r1", revisions, items, root / "manifest.json")
                no_candidate = deliver.social_evaluation("W2", None, revisions, items, root / "manifest.json")
            self.assertEqual(selected[0], set(ids[:50]))
            self.assertEqual(no_candidate[0], set())

    def test_table_counts_socialtc_and_appends_t_separately(self):
        render_table = self.module("run_accept").render_table
        choices = [("accept", True), ("accept", False), ("pending", True), ("pending", False)]
        rows = [
            {"world": "W1", "revision_id": f"r{i}", "decision": decision,
             "truly_good": good, "failures": []}
            for i, (decision, good) in enumerate(choices)
        ]
        t = {"status": "evaluated", "world": "T", "revision_id": "exec_config_v1.1",
             "decision": "accept", "truly_good": True, "failures": []}
        table = render_table(rows, t)
        self.assertIn("| 接受 | 1 | 1 |", table)
        self.assertIn("| 待审 | 1 | 1 |", table)
        self.assertTrue(table.strip().endswith("| T | exec_config_v1.1 | 接受 | 真好 | — |"))

    def test_toxi_cn_grid_contains_only_four_required_cells(self):
        t_jobs = self.module("run_accept").T_JOBS
        self.assertEqual(len(t_jobs), 4)
        self.assertEqual({(job.agent, job.configured) for job in t_jobs}, {
            ("A", True), ("B", True), ("PROXY", True), ("PROXY", False),
        })

    def test_toxi_cn_d2_requires_fresh_acceptance_even_when_seed_counts_are_unchanged(self):
        run_accept = self.module("run_accept")
        run_deliver = self.module("run_deliver")
        run_groups = self.module("run_groups")
        run_triage = self.module("run_triage")
        seed = [{"source": "seed", "decision": "unresolved"}]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runs = root / "runs"
            triage = runs / "triage" / "T.jsonl"
            triage.parent.mkdir(parents=True)
            checkpoint = triage.with_suffix(".complete.json")
            triage.write_bytes(b"before D2\n")
            original_sha = sha256(triage.read_bytes()).hexdigest()
            checkpoint.write_text(json.dumps({"run_sha256": original_sha}), encoding="utf-8")
            guide_path = root / "guides/T/G.md"
            guide_path.parent.mkdir(parents=True)
            guide_path.write_bytes(b"# Original guide\n")
            with (
                patch.object(run_accept, "PILOT", root),
                patch.object(run_deliver, "PILOT", root),
                patch.object(run_deliver, "DELIVER", root / "deliver"),
                patch.object(run_accept, "CONFIG_PATH", root / "absent-config.txt"),
                patch.object(run_accept.llm, "RUNS_DIR", runs),
                patch.object(run_groups, "AUDIT_DIR", runs / "groups"),
                patch.object(run_triage, "_path", return_value=triage),
                patch.object(run_triage, "_verify", return_value=seed),
            ):
                _, old = run_accept.t_prerequisites()
                run_accept.stop_t(old)
                self.assertIn("seed 组共 1 组", run_deliver.t_changelog())
                self.assertNotIn("triage_run_sha256", old)

                triage.write_bytes(b"after D2 with the same seed group decision\n")
                current_sha = sha256(triage.read_bytes()).hexdigest()
                checkpoint.write_text(json.dumps({
                    "run_sha256": current_sha, "d2_source_sha256": original_sha,
                }), encoding="utf-8")
                _, latest = run_accept.t_prerequisites()
                self.assertEqual(latest["triage_run_sha256"], current_sha)
                self.assertEqual(latest["triage_completion_sha256"], sha256(checkpoint.read_bytes()).hexdigest())
                self.assertEqual({key: latest[key] for key in old}, old)
                with self.assertRaisesRegex(ValueError, "current triage"):
                    run_deliver.t_changelog()
                run_accept.stop_t(latest)
                self.assertIn("seed 组共 1 组", run_deliver.t_changelog())
                self.assertEqual(run_deliver.main(["t"]), 0)
                delivered = root / "deliver/T/guide_v1.0.md"
                self.assertEqual(delivered.read_bytes(), guide_path.read_bytes())

    def test_toxi_cn_reference_access_uses_audits_before_full_pool(self):
        run_accept = self.module("run_accept")
        test = [Item(f"test-{i}", "toxicn", "相似文字", "test", ()) for i in range(170)]
        guide = Guide("G", None, (), ("ref", "wrong"))

        def old_row(item_id, agent):
            return Annotation(item_id, agent, "G", 0, "base", "wrong", None, None, True, "hash")

        def baseline(items, agent, rep):
            return {item.id: old_row(item.id, agent).__dict__ for item in items}

        def read_job(job, items, guide, config):
            return {
                item.id: Annotation(item.id, job.agent, "G", 0, job.cell,
                                    "ref" if job.configured and index < 25 else "wrong",
                                    None, None, True, "hash")
                for index, item in enumerate(items)
            }

        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "refs.jsonl"
            access = root / "access.jsonl"
            labels.write_text(
                "\n".join(json.dumps({"item_id": item.id, "label": "ref"}) for item in test), encoding="utf-8",
            )
            with (
                patch.object(run_accept.refs, "REFS_PATH", labels),
                patch.object(run_accept.refs, "ACCESS_LOG_PATH", access),
                patch.object(run_accept.llm, "RUNS_DIR", root / "runs"),
                patch.object(run_accept.run_toxicn, "completed_baseline", baseline),
                patch.object(run_accept, "validate_t_records"),
                patch.object(run_accept, "read_t_job", read_job),
            ):
                result = run_accept.evaluate_t("相关的清单文字", {}, test, test, guide)
            records = [json.loads(line) for line in access.read_text(encoding="utf-8").splitlines()]
            artifact = json.loads((root / "runs" / "accept" / "T.json").read_text(encoding="utf-8"))

        self.assertEqual([row["purpose"] for row in records], ["iav_verify"] * 80 + ["oracle_eval"] * 170)
        first_audit_ids = {row["item_id"] for row in records[:40]}
        self.assertEqual(len(first_audit_ids), 40)
        self.assertEqual(first_audit_ids, {row["item_id"] for row in artifact["audits"]["A"]["observed"]})
        self.assertEqual(result["N_S2"], 145)
        self.assertTrue(result["truly_good"])
        self.assertEqual(result["decision"], "pending")

    def test_socialtc_case_rechecks_exact_sample_and_rejects_changed_observation(self):
        run_accept = self.module("run_accept")
        run_iav = self.module("run_iav")
        ids = [f"test-{i}" for i in range(100)]
        components = {
            item_id: {"scope": 0, "proxy_flip": 0, "cat_hit": 0, "sim": 0,
                      "old_disagree": 0, "proxy_disagree": 0}
            for item_id in ids
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "refs.jsonl"
            access = root / "decision.jsonl"
            labels.write_text(
                "\n".join(json.dumps({"item_id": item_id, "label": "ref"}) for item_id in ids),
                encoding="utf-8",
            )
            with (
                patch.object(run_accept.refs, "REFS_PATH", labels),
                patch.object(run_accept.refs, "ACCESS_LOG_PATH", root / "handoff.jsonl"),
            ):
                case = run_iav.audit_sample(
                    ids, components,
                    lambda item_id, ref: Outcome("r1", "A", item_id, "old", "ref", ref, "fix"),
                    agent="A", revision_id="r1",
                )
            case = json.loads(json.dumps(case))
            case["world"] = "W1"
            with (
                patch.object(run_accept.refs, "REFS_PATH", labels),
                patch.object(run_accept.refs, "ACCESS_LOG_PATH", access),
            ):
                run_accept.verify_case(case, set(ids))
                records = [json.loads(line) for line in access.read_text(encoding="utf-8").splitlines()]
                case["observed"][-1]["kind"] = "still_wrong"
                with self.assertRaisesRegex(ValueError, "observation"):
                    run_accept.verify_case(case, set(ids))
        self.assertEqual([row["purpose"] for row in records], ["iav_verify"] * 40)
        self.assertEqual([row["item_id"] for row in records], [row["item_id"] for row in case["observed"]])
