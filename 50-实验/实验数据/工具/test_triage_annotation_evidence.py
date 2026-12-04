from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from replay_diagnostic_selection import digest, encode, read
from triage_annotation_evidence import build_triage


class AnnotationTriageTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.guide = self.root / "guide.md"
        self.alpha = "Use the specific category."
        self.beta = "Keep the existing category."
        self.guide.write_bytes((self.alpha + "\n" + self.beta + "\n").encode())
        self.cases = self.root / "cases.json"
        self.cases.write_bytes(encode([{"id": case_id, "task": "example", "text": "A source passage."}
                                       for case_id in ("a", "b", "unbound", "one-agent", "missing")]))
        self.bundle = self.root / "run"
        self.bundle.mkdir()
        self.annotations, self.requests, self.evidence = [], [], []
        for case_id in ("a", "b"):
            self.record(case_id, "left", 0, self.alpha, "missing_quote")
            self.record(case_id, "right", "other", self.alpha, "non_verbatim_quote")
        self.record("a", "left", 0, self.alpha, "missing_quote")
        self.record("unbound", "left", 0, self.alpha)
        self.record("unbound", "right", "other", self.beta)
        self.record("one-agent", "left", 0, self.alpha)
        self.record("one-agent", "left", "other", self.alpha)
        self.record("missing", "left", None, None, "transport_error", status="missing")
        self.save_bundle()

    def record(self, case_id, agent, label, clause, issue=None, *, status="ok"):
        row = {"request_id": f"request-{len(self.annotations) + 1}", "case_id": case_id, "agent": agent}
        self.annotations.append({**row, "label": label, "reason": "Reason" if label is not None else None,
                                 "quote": "A source passage." if issue is None else None})
        self.requests.append({**row, "status": "invalid" if issue and status == "ok" else status,
                              "issues": [issue] if issue else []})
        self.evidence.append({**row, "requested": True, "verified_clauses": [clause] if clause else [], "issues": []})

    def save_bundle(self):
        (self.bundle / "manifest.json").write_bytes(encode({
            "expected_requests": len(self.annotations),
            "input_sha256": {"guide": digest(self.guide.read_bytes()), "cases": digest(self.cases.read_bytes())},
        }))
        for name, data in (("annotations", self.annotations), ("requests", self.requests),
                           ("evidence_audit", self.evidence)):
            (self.bundle / f"{name}.json").write_bytes(encode(data))

    def test_groups_distinct_cases_and_retains_non_attributed_signals(self):
        report = build_triage(self.guide, self.cases, self.bundle)
        groups = {row["cue"]: row for row in report["patterns"]}
        self.assertEqual(set(groups), {"cross_agent_label_disagreement", "missing_quote", "non_verbatim_quote"})
        self.assertTrue(all(row["distinct_case_count"] == 2 for row in groups.values()))
        self.assertTrue(all(row["guide_clause"] == self.alpha for row in groups.values()))
        self.assertEqual(groups["missing_quote"]["cases"][0], {"id": "a", "request_ids": ["request-1", "request-5"]})
        self.assertEqual([row["id"] for row in report["review_queue"]], ["a", "b", "missing", "unbound"])
        cases = {row["id"]: row for row in report["cases"]}
        self.assertEqual(cases["unbound"]["unbound_signals"], [
            {"cue": "cross_agent_label_disagreement", "request_ids": ["request-6", "request-7"]},
        ])
        self.assertEqual(cases["missing"]["unusable_label_request_ids"], ["request-10"])
        self.assertEqual(cases["missing"]["unavailable_request_ids"], ["request-10"])
        self.assertFalse(cases["one-agent"]["cross_agent_label_disagreement"])
        self.assertEqual(report["status"], "pre_human_evidence_triage")
        self.assertNotIn(b"unsupported_claim", encode(report))
        self.assertNotIn(b"competing_rules", encode(report))
        self.assertNotIn(b"reference_conflict", encode(report))

    def test_checks_guide_hash_joins_and_literal_rules(self):
        self.guide.write_bytes(b"Different guide.")
        with self.assertRaisesRegex(ValueError, "guide.*hash"):
            build_triage(self.guide, self.cases, self.bundle)
        self.guide.write_bytes((self.alpha + "\n" + self.beta + "\n").encode())

        self.evidence[0]["verified_clauses"] = ["An invented clause."]
        self.save_bundle()
        with self.assertRaisesRegex(ValueError, "literal guide clause"):
            build_triage(self.guide, self.cases, self.bundle)
        self.evidence[0]["verified_clauses"] = [self.alpha]

        self.requests[0]["agent"] = "a different agent"
        self.save_bundle()
        with self.assertRaisesRegex(ValueError, "request identity"):
            build_triage(self.guide, self.cases, self.bundle)

    def test_category_pairs_group_verified_distinct_agent_disagreements(self):
        for row in self.annotations:
            if row["label"] == 0:
                row["label"] = "first"
        self.record("unbound", "third", "third", None)
        self.save_bundle()
        pairs = build_triage(self.guide, self.cases, self.bundle)["category_pair_candidates"]
        self.assertEqual(len(pairs), 1)
        first = pairs[0]
        self.assertEqual(first["categories"], ["first", "other"])
        self.assertEqual(first["distinct_case_count"], 3)
        self.assertEqual(first["cases_with_two_observed_labels"], 2)
        self.assertEqual([row["id"] for row in first["cases"]], ["a", "b", "unbound"])
        self.assertEqual(first["cases"][-1]["other_observed_labels"], ["third"])
        positions = first["cases"][-1]["evidence_by_category"]
        self.assertEqual(positions["first"][0]["guide_clauses"], [self.alpha])
        self.assertEqual(positions["other"][0]["guide_clauses"], [self.beta])

    def test_label_and_clause_cues_are_deterministic(self):
        report = build_triage(self.guide, self.cases, self.bundle)
        for name in ("annotations", "requests", "evidence_audit"):
            path = self.bundle / f"{name}.json"
            path.write_bytes(encode(list(reversed(read(path)))))
        reversed_report = build_triage(self.guide, self.cases, self.bundle)
        self.assertNotEqual(report.pop("input_sha256"), reversed_report.pop("input_sha256"))
        self.assertEqual(report, reversed_report)


if __name__ == "__main__":
    unittest.main()
