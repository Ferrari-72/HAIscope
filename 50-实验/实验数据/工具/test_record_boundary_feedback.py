"""Test the local boundary question and human feedback handoff."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from record_boundary_feedback import append_feedback, prepare_question
from replay_diagnostic_selection import encode


class BoundaryFeedbackTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        clause = "Choose the primary category."
        guide = self.root / "guide.md"
        guide.write_text(clause, encoding="utf-8")
        self.protocol = {"categories": ["A", "B"], "guide_clauses": [clause],
                         "policies": [{"id": "pick-a", "decisions": {key: "A" for key in ("action", "explanation", "balanced")}},
                                      {"id": "pick-b", "decisions": {key: "B" for key in ("action", "explanation", "balanced")}}],
                         "cases": [{"id": "past", "qualifications": {"A": "yes", "B": "yes"},
                                    "third_competitor": "no", "function": "action"},
                                   {"id": "target", "qualifications": {"A": "yes", "B": "yes"},
                                    "third_competitor": "no", "function": "action"}]}
        self.paths = (self.root, self.write("protocol.json", self.protocol), self.write("feedback.json", []), guide,
                      self.write("cases.json", [{"id": "past", "text": "Earlier case"},
                                                {"id": "target", "text": "Boundary case"}]))
        self.packet_path = self.root / "packet.json"
        self.output = self.root / "new-feedback.json"
        self.review = self.root / "review.md"
        self.review.write_text("Both categories qualify. I chose B.", encoding="utf-8")

    def write(self, name, data):
        path = self.root / name
        path.write_bytes(encode(data))
        return path

    def answer(self, packet, kind="choose", **extra):
        return self.write("answer.json", {"packet_sha256": packet["packet_sha256"], "reviewer_id": "human-01",
                                         "kind": kind, "record": {"path": self.review.name, "excerpt": "I chose B."},
                                         **extra})

    def test_prepares_exact_choice_and_appends_sourced_answer(self):
        packet = prepare_question(*self.paths, self.packet_path)
        self.assertEqual(packet["status"], "question_ready")
        self.assertEqual(packet["question"]["id"], "past")
        self.assertEqual(packet["question"]["text"], "Earlier case")
        self.assertEqual(packet["question"]["options"][1], {"kind": "choose", "label": "B"})
        answer = self.answer(packet, label="B", accepted_both_categories=True)
        result = append_feedback(*self.paths, self.packet_path, answer, self.output)
        self.assertEqual(result, json.loads(self.output.read_bytes()))
        self.assertEqual(result[0]["case_id"], "past")
        self.assertEqual(result[0]["reviewer_id"], "human-01")
        self.assertEqual(json.loads(self.paths[2].read_bytes()), [])

    def test_preserves_no_question_and_rejects_submission(self):
        self.protocol["cases"][0]["third_competitor"] = "yes"
        self.protocol["cases"][1]["function"] = "unknown"
        self.write("protocol.json", self.protocol)
        packet = prepare_question(*self.paths, self.packet_path)
        self.assertEqual(packet["status"], "no_question")
        self.assertIsNone(packet["question"])
        with self.assertRaisesRegex(ValueError, "no boundary question"):
            append_feedback(*self.paths, self.packet_path, self.answer(packet), self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_tampered_packet_and_stale_case_text(self):
        packet = prepare_question(*self.paths, self.packet_path)
        answer = self.answer(packet, label="B", accepted_both_categories=True)
        self.write("packet.json", {**packet, "question": {**packet["question"], "text": "Different text"}})
        with self.assertRaisesRegex(ValueError, "packet differs"):
            append_feedback(*self.paths, self.packet_path, answer, self.output)
        self.write("packet.json", packet)
        self.write("cases.json", [{"id": "past", "text": "Updated source"}])
        with self.assertRaisesRegex(ValueError, "packet differs"):
            append_feedback(*self.paths, self.packet_path, answer, self.output)
        self.assertFalse(self.output.exists())

    def test_rejects_wrong_option_or_missing_dual_acceptance(self):
        packet = prepare_question(*self.paths, self.packet_path)
        for values, pattern in (({"label": "C", "accepted_both_categories": True}, "offered"),
                                ({"label": "A"}, "dual-qualification")):
            with self.subTest(values=values), self.assertRaisesRegex(ValueError, pattern):
                append_feedback(*self.paths, self.packet_path, self.answer(packet, **values), self.output)
        self.assertFalse(self.output.exists())

    def test_records_unresolved_and_rejected_options_without_label(self):
        packet = prepare_question(*self.paths, self.packet_path)
        for kind in ("unresolved", "reject_options"):
            output = self.root / f"{kind}.json"
            result = append_feedback(*self.paths, self.packet_path, self.answer(packet, kind), output)
            self.assertEqual(result[0]["kind"], kind)
            self.assertIsNone(result[0].get("label"))

    def test_appends_defer_without_altering_existing_feedback(self):
        first, second = self.protocol["policies"]
        self.protocol["policies"] = [first, {**second, "decisions": {**second["decisions"], "action": "A"}},
                                     {"id": "defer-explanation", "decisions": {"action": "A",
                                                                               "explanation": "defer_rule",
                                                                               "balanced": "A"}}]
        self.protocol["cases"][1]["function"] = "explanation"
        self.write("protocol.json", self.protocol)
        historic = self.root / "historic.md"
        historic.write_text("Earlier accepted choice A.", encoding="utf-8")
        old = [{"case_id": "past", "kind": "choose", "label": "A", "accepted_both_categories": True,
                "record": {"path": historic.name, "excerpt": "Earlier accepted choice A."}}]
        self.write("feedback.json", old)
        packet = prepare_question(*self.paths, self.packet_path)
        self.assertEqual(packet["question"]["id"], "target")
        self.assertIn({"kind": "defer_rule"}, packet["question"]["options"])
        self.review.write_text("Both categories qualify. Keep the previous process.", encoding="utf-8")
        answer = self.answer(packet, "defer_rule", accepted_both_categories=True,
                             record={"path": self.review.name, "excerpt": "Keep the previous process."})
        result = append_feedback(*self.paths, self.packet_path, answer, self.output)
        self.assertEqual(result[:1], old)
        self.assertEqual(result[1]["kind"], "defer_rule")
        self.assertEqual(json.loads(self.paths[2].read_bytes()), old)
