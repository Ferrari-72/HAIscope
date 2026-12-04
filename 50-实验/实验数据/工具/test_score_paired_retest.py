"""Exercise paired scoring before independent references are used in a report."""

from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode
from score_paired_retest import evaluate
from assess_retest import assess_retest


class PairedRetestScoreTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.frozen, self.run = root / "frozen", root / "run"
        self.frozen.mkdir()
        self.run.mkdir()
        self.ref_file = root / "references.json"
        self.ids = ["repair", "outside", "unavailable", "undecided"]
        self.agents = ["agent-a", "agent-b"]
        shared = {"case_ids": self.ids, "agents": self.agents, "method": "scope", "input_sha256": {"pool": "pool"}}
        frozen = encode(shared)
        self.frozen.joinpath("manifest.json").write_bytes(frozen)
        values = {"repair": (0, 1), "outside": (1, 0), "unavailable": (1, None), "undecided": (0, 1)}
        pairs = []
        for i in self.ids:
            for agent in self.agents:
                row = {"id": i, "agent": agent}
                for stage, label in zip(("old", "new"), values[i], strict=True):
                    row[stage] = {"label": label, "reason": "reason" if label is not None else None, "quote": None,
                                  "request_id": f"{stage}-{i}-{agent}", "status": "ok" if label is not None else "missing"}
                pairs.append(row)
        data = encode(pairs)
        self.run.joinpath("pairs.json").write_bytes(data)
        self.run.joinpath("manifest.json").write_bytes(encode({**shared, "frozen_manifest_sha256": digest(frozen),
            "pairs_sha256": digest(data), "artifacts": {"pairs.json": digest(data)}}))
        self.ref_file.write_bytes(encode({"frozen_manifest_sha256": digest(frozen), "reference_source": "fixture",
            "labels": [0, 1], "cases": [
                {"id": "repair", "stratum": "target", "expected": 1},
                {"id": "outside", "stratum": "neighbor", "expected": 1},
                {"id": "unavailable", "stratum": "preserve", "expected": 1},
                {"id": "undecided", "stratum": "target", "expected": None},
            ]}))

    def test_counts_repairs_regressions_missing_and_unresolved_separately(self):
        report = evaluate(self.frozen, self.run, self.ref_file)
        groups = report["agents"]["agent-a"]["by_stratum"]
        self.assertEqual(groups["target"]["repair_opportunity_ids"], ["repair"])
        self.assertEqual(groups["target"]["repaired_ids"], ["repair"])
        self.assertEqual(groups["target"]["unresolved_reference_ids"], ["undecided"])
        self.assertEqual(groups["neighbor"]["regressed_ids"], ["outside"])
        self.assertEqual(groups["preserve"]["preserve_opportunity_ids"], ["unavailable"])
        self.assertEqual(groups["preserve"]["preserve_unavailable_ids"], ["unavailable"])
        self.assertEqual(report["cross_agent"]["unanimously_repaired_ids"], ["repair"])
        self.assertEqual(report["cross_agent"]["new_all_labels_available_ids"], ["repair", "outside", "undecided"])
        self.assertNotIn("unavailable", report["cross_agent"]["new_complete_agreement_ids"])

    def test_rejects_a_changed_pair_archive(self):
        path = self.run / "pairs.json"
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "pair|artifact"):
            evaluate(self.frozen, self.run, self.ref_file)

    def test_reference_alignment_distinguishes_partial_repair_from_agreement_on_an_error(self):
        path = self.run / "pairs.json"
        pairs = json.loads(path.read_bytes())
        next(row for row in pairs if row["id"] == "repair" and row["agent"] == "agent-a")["old"]["label"] = 1
        path.write_bytes(encode(pairs))
        manifest_path = self.run / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["pairs_sha256"] = manifest["artifacts"]["pairs.json"] = digest(path.read_bytes())
        manifest_path.write_bytes(encode(manifest))
        cross = evaluate(self.frozen, self.run, self.ref_file)["cross_agent"]
        self.assertEqual(cross["unanimously_repaired_ids"], [])
        alignment = cross["reference_alignment_by_stratum"]
        self.assertEqual(alignment["target"]["fixed_to_all_match_ids"], ["repair"])
        self.assertEqual(alignment["target"]["unresolved_reference_ids"], ["undecided"])
        self.assertEqual(alignment["neighbor"]["new_agreed_wrong_ids"], ["outside"])
        self.assertEqual(alignment["neighbor"]["old_all_match_ids"], ["outside"])
        self.assertEqual(alignment["preserve"]["new_unavailable_ids"], ["unavailable"])

    def test_separate_agent_repairs_do_not_satisfy_shared_repair_minimum(self):
        refs = json.loads(self.ref_file.read_bytes())
        refs["cases"][-1]["expected"] = 1
        self.ref_file.write_bytes(encode(refs))
        path = self.run / "pairs.json"
        pairs = json.loads(path.read_bytes())
        for row in pairs:
            if (row["id"], row["agent"]) in (("repair", "agent-a"), ("undecided", "agent-b")):
                row["new"]["label"] = 0
            if row["id"] == "unavailable":
                row["new"].update(label=1, status="ok")
        path.write_bytes(encode(pairs))
        manifest_path = self.run / "manifest.json"
        manifest = json.loads(manifest_path.read_bytes())
        manifest["pairs_sha256"] = manifest["artifacts"]["pairs.json"] = digest(path.read_bytes())
        manifest_path.write_bytes(encode(manifest))
        score = evaluate(self.frozen, self.run, self.ref_file)
        criteria = {"target_metric": "label", "min_target_repairs_per_agent": 1,
                    "min_protection_pairs_per_stratum_per_agent": 1, "max_label_regressions_per_agent": 1,
                    "max_reason_regressions_per_agent": None}
        self.assertEqual(assess_retest(score, criteria)["status"], "ready_for_human_decision")
        checked = assess_retest(score, {**criteria, "min_shared_target_label_repairs": 1})
        self.assertEqual(checked["status"], "needs_more_evidence")
        self.assertEqual(checked["shared_target_label_repair_ids"], [])
        self.assertIn("shared_target_label_repair_minimum_unmet", checked["unmet_requirements"])

    def test_main_cli_scores_the_same_bound_archive(self):
        output = self.ref_file.with_name("result.json")
        cli = Path(__file__).resolve().with_name("haiscope.py")
        result = subprocess.run([sys.executable, "-B", str(cli), "retest-score", str(self.frozen),
                                 str(self.run), str(self.ref_file), str(output)], capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr.decode("utf-8", errors="replace"))
        self.assertEqual(output.read_bytes(), encode(evaluate(self.frozen, self.run, self.ref_file)))
