"""Exercise the raw-input and continuation commands through the public CLI."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from replay_diagnostic_selection import digest, encode, read


CLI = Path(__file__).resolve().with_name("haiscope.py")


class SessionCommandTests(unittest.TestCase):
    def test_feedback_to_version_bound_publication_with_targeted_retest(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            guide = root / "guide.md"
            clause = "Choose the primary category."
            revision = "- 在「fixture」任务中，同时符合「A」和「B」、无第三类竞争，且主要用途为长期收纳时，标为「B」。"
            guide.write_bytes((clause + "\nA third category may apply.\n").encode())
            case_text = {"change": "Do A, then read B.", "preserve": "Report of a public event with a third competitor.",
                         "another-task": "Do A, then read B."}

            def put(name, data):
                path = root / name
                path.write_bytes(encode(data))
                return path

            def command(*args, expected_error=None):
                result = subprocess.run([sys.executable, "-B", "-X", "utf8", str(CLI), *map(str, args)],
                                        capture_output=True, text=True, encoding="utf-8")
                if expected_error is None:
                    self.assertEqual(result.returncode, 0, result.stderr)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(expected_error, result.stderr)

            cases = put("cases.json", [{"id": key, "task": "outside" if key == "another-task" else "fixture", "text": text}
                                       for key, text in case_text.items()])
            config = put("config.json", {"agents": ["left", "right"], "allowed_labels": ["A", "B", "C"],
                                         "ask_guide_clauses": True})
            requests = []

            class LocalModel(BaseHTTPRequestHandler):
                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    case = json.loads(body["messages"][-1]["content"])["text"]
                    revised = revision in body["messages"][0]["content"]
                    requests.append((body["model"], case, revised))
                    label = "C" if case.startswith("Report") else "A"
                    if case == case_text["change"] and body["model"] == "right":
                        label = "B"
                    if revised and case.startswith("Do A") and "third competitor" not in case:
                        label = "B"
                    payload = {"label": label, "reason": "Saved model reason.", "quote": case,
                               "guide_clauses": [clause]}
                    data = encode({"choices": [{"finish_reason": "stop", "message": {"content":
                        json.dumps(payload)}}]})
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

                def log_message(self, _format, *_args):
                    pass

            started = root / "session"
            server = ThreadingHTTPServer(("127.0.0.1", 0), LocalModel)
            self.addCleanup(server.server_close)
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            self.addCleanup(worker.join)
            self.addCleanup(server.shutdown)
            url = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            endpoints = put("endpoints.json", {name: {"url": url, "model": name} for name in ("left", "right")})
            command("start", guide, cases, config, endpoints, started)
            initial_count = 2 * len(case_text)
            self.assertEqual(len(requests), initial_count)
            self.assertEqual(read(started / "manifest.json")["status"], "awaiting_review")
            pairs = read(started / "triage.json")["category_pair_candidates"]
            self.assertEqual([(row["task"], row["categories"]) for row in pairs],
                             [("fixture", ["A", "B"]), ("outside", ["A", "B"])])
            self.assertEqual((started / "delivery/guide.md").read_bytes(), guide.read_bytes())
            self.assertEqual(read(started / "feedback.json"), [])

            protocol = root / "protocol.json"
            conditions = put("conditions.json", {"durable_storage": "主要用途为长期收纳", "display": "主要用途为短期展示"})
            command("propose-protocol", started / "triage.json", guide, "absent-task", "B", "A", protocol,
                    expected_error="Choose one observed category pair")
            self.assertFalse(protocol.exists())
            command("propose-protocol", started / "triage.json", guide, "fixture", "B", "A", protocol,
                    "--conditions", conditions)
            generated = read(protocol)
            self.assertEqual(generated["categories"], ["A", "B"])
            self.assertEqual(generated["guide_clauses"], [clause])
            self.assertEqual(generated["cases"], [])
            self.assertEqual(generated["triage_source"]["candidate_case_ids"], ["change"])
            self.assertEqual(len(generated["policies"]), 9)
            reviewed = [{"id": "change", "qualifications": {"A": "yes", "B": "yes"}, "third_competitor": "no",
                         "function": "durable_storage", "evidence": {"qualifications": {"A": ["Do A"], "B": ["read B"]},
                                                            "function": ["Do A, then read B"]}},
                        {"id": "preserve", "qualifications": {"A": "no", "B": "no"}, "third_competitor": "yes",
                         "function": "unknown", "evidence": {"third_competitor": ["third competitor"],
                                                            "qualifications": {"A": ["public event"]}}}]
            packets = []
            outside_worksheet = root / "outside.json"
            command("prepare-qualification", protocol, guide, cases, "one", outside_worksheet,
                    "--case-id", "another-task", expected_error="outside the protocol task")
            self.assertFalse(outside_worksheet.exists())
            for reviewer in ("one", "two"):
                worksheet = root / f"{reviewer}.json"
                command("prepare-qualification", protocol, guide, cases, reviewer, worksheet,
                        "--case-id", "change", "--case-id", "preserve")
                packet = read(worksheet)
                self.assertEqual(packet["protocol_sha256"], digest(protocol.read_bytes()))
                self.assertEqual(packet["conditions"], read(conditions))
                self.assertEqual(packet["case_sources"][0]["text"], case_text["change"])
                self.assertEqual(packet["reviews"][0]["qualifications"], {"A": "unknown", "B": "unknown"})
                packet["reviews"] = [*reviewed, {**reviewed[0], "id": "another-task"}]
                packets.append(packet)
            reviews = put("reviews.json", packets)
            spec = put("review-spec.json", {"protocol": protocol.name, "reviews": reviews.name,
                                           "baseline_agent": "left"})
            initial = root / "initial-review"
            command("resume", root, started, spec, initial)
            self.assertEqual(read(initial / "plan/report.json")["next_question"], "change")
            self.assertEqual(read(initial / "plan/report.json")["gate_by_case"]["another-task"], "outside_protocol_task")

            inputs = (root, initial / "qualify/protocol.json", started / "feedback.json",
                      started / "frozen/guide.md", started / "frozen/cases.json")
            suggested = root / "suggested.json"
            command("suggest", *inputs[:-1], suggested, "--revision-id", "fixture-r1",
                    expected_error="No confirmed choice")
            self.assertFalse(suggested.exists())
            question_path = root / "question.json"
            command("question", *inputs, question_path)
            question = read(question_path)
            self.assertEqual(question["question"]["text"], case_text["change"])
            self.assertEqual(question["question"]["condition_description"], "主要用途为长期收纳")
            self.assertIn({"kind": "choose", "label": "B"}, question["question"]["options"])
            answer = put("answers.json", {"source": "Fixture reference bank", "labels": [
                {"id": "change", "text_sha256": digest(case_text["change"].encode()), "label": "B"},
                {"id": "preserve", "text_sha256": digest(case_text["preserve"].encode()), "label": "C"},
            ]})
            feedback = root / "feedback.json"
            bad_answer = put("bad-answers.json", {"source": "Other source", "labels": [
                {"id": "change", "text_sha256": "0" * 64, "label": "B"},
            ]})
            command("feedback-reference", *inputs, question_path, bad_answer, feedback,
                    expected_error="one answer for the exact source text")
            self.assertFalse(feedback.exists())
            command("feedback-reference", *inputs, question_path, answer, feedback)
            event = read(feedback)[0]
            self.assertEqual(event["case_id"], "change")
            self.assertEqual(event["source_kind"], "existing_reference")
            self.assertNotIn("preserve", feedback.read_text(encoding="utf-8"))
            answer_raw = answer.read_bytes()
            answer.write_bytes(answer_raw + b" ")
            command("suggest", root, inputs[1], feedback, inputs[3], suggested, "--revision-id", "fixture-r1",
                    expected_error="reference answer differs from the recorded source")
            answer.write_bytes(answer_raw)
            audit = initial / "qualify/audit.json"
            stale_audit = put("stale-audit.json", {**read(audit), "protocol_sha256": "0" * 64})
            command("suggest", root, inputs[1], feedback, inputs[3], suggested, "--revision-id", "fixture-r1",
                    "--scope-audit", stale_audit, expected_error="audit does not match")
            self.assertFalse(suggested.exists())
            command("suggest", root, inputs[1], feedback, inputs[3], suggested, "--revision-id", "fixture-r1",
                    "--scope-audit", audit)
            suggestion = read(suggested)
            self.assertEqual(suggestion["guide"], "session/frozen/guide.md")
            self.assertIn({"path": feedback.name, "sha256": digest(feedback.read_bytes())}, suggestion["evidence"])
            self.assertEqual(suggestion["impact_scope"]["retrieval_evidence"]["boundary"], ["preserve"])
            self.assertIn("Do A", suggestion["impact_scope"]["trigger"])
            held_out = {"target": "Do A while reading a separate B.",
                        "neighbor": "Do A with a third competitor at a public event.",
                        "keep": "Report of a later public event.",
                        "other": "An unrelated item.", "change": "Do A in a different wording.",
                        "alias": case_text["change"]}
            pool = put("pool.json", [{"id": key, "text": val} for key, val in held_out.items()])
            retest_cases = put("retest-cases.json", [{**row, "task": "fixture"} for row in read(pool)])
            updated_spec = put("updated-review-spec.json", {**read(spec), "feedback": feedback.name,
                "proposal": suggested.name, "impact": {"pool": pool.name, "revision": suggested.name,
                                                       "seed": "fixture", "budget": 3,
                                                       "exclude_feedback_cases": True}})
            output = root / "continuation"
            command("resume", root, started, updated_spec, output)
            applied = read(output / "apply/report.json")["cases"]
            self.assertEqual((applied["change"]["label"], applied["change"]["reason"]), ("B", None))
            self.assertEqual((applied["preserve"]["label"], applied["preserve"]["reason"]),
                             ("C", "Saved model reason."))
            self.assertEqual((applied["another-task"]["label"], applied["another-task"]["reason"]),
                             ("A", "Saved model reason."))
            self.assertEqual((output / "delivery/guide.md").read_bytes(), guide.read_bytes())
            self.assertEqual((output / "draft/candidate-guide.md").read_text(encoding="utf-8"),
                             clause + "\n\n" + revision + "\n\nA third category may apply.\n")
            self.assertEqual(read(output / "manifest.json")["stages"]["publish"]["status"], "pending")
            self.assertFalse((output / "publish").exists())
            self.assertEqual(read(started / "feedback.json"), [])

            candidate = output / "draft/candidate-guide.md"
            rank = output / "impact/report.json"
            self.assertEqual(read(rank)["excluded_feedback_case_ids"], ["alias", "change"])
            self.assertEqual(read(rank)["eligible_pool_size"], 4)
            self.assertEqual(read(rank)["orders"]["automatic_impact"], ["target", "neighbor", "keep"])
            criteria = put("criteria.json", {"target_metric": "label", "min_target_repairs_per_agent": 1,
                "min_protection_pairs_per_stratum_per_agent": 1, "max_label_regressions_per_agent": 0,
                "max_reason_regressions_per_agent": None, "min_shared_target_label_repairs": 1})
            frozen = root / "retest-frozen"
            bad_rank = read(rank)
            bad_rank["orders"]["automatic_impact"][0] = "alias"
            tampered = put("bad-rank.json", bad_rank)
            command("retest-freeze", guide, candidate, retest_cases, config, tampered, frozen,
                    "--method", "automatic_impact", "--pool", pool, expected_error="feedback exclusions")
            self.assertFalse(frozen.exists())
            command("retest-freeze", guide, candidate, retest_cases, config, rank, frozen,
                    "--method", "automatic_impact", "--pool", pool, "--criteria", criteria)
            self.assertEqual(read(frozen / "manifest.json")["input_sha256"]["criteria"], digest(criteria.read_bytes()))
            references = root / "references.json"
            command("retest-references", frozen, "Fixture expectations", references)
            worksheet = read(references)
            self.assertEqual(worksheet["frozen_manifest_sha256"], digest((frozen / "manifest.json").read_bytes()))
            self.assertEqual(worksheet["labels"], ["A", "B", "C"])
            self.assertEqual([(row["id"], row["text"]) for row in worksheet["case_sources"]],
                             [(key, held_out[key]) for key in ("target", "neighbor", "keep")])
            self.assertEqual([(row["expected"], row["stratum"]) for row in worksheet["cases"]], [(None, None)] * 3)
            retest = root / "retest-results"
            command("retest-run", frozen, endpoints, retest, "--references", references,
                    expected_error="reference label or stratum")
            self.assertFalse(retest.exists())
            self.assertEqual(len(requests), initial_count)
            for row, expected, layer in zip(worksheet["cases"], ("B", "A", "C"), ("target", "neighbor", "preserve"), strict=True):
                row.update(expected=expected, stratum=layer)
            references.write_bytes(encode(worksheet))
            frozen_criteria = frozen / "criteria.json"
            frozen_criteria.write_bytes(criteria.read_bytes() + b" ")
            bad_worksheet = root / "bad-worksheet.json"
            command("retest-references", frozen, "Fixture expectations", bad_worksheet,
                    expected_error="manifest or artifacts have changed")
            self.assertFalse(bad_worksheet.exists())
            command("retest-run", frozen, endpoints, retest, expected_error="manifest or artifacts have changed")
            self.assertFalse(retest.exists())
            self.assertEqual(len(requests), initial_count)
            frozen_criteria.write_bytes(criteria.read_bytes())
            command("retest-run", frozen, endpoints, retest, "--references", references)
            self.assertEqual((retest / "references.json").read_bytes(), references.read_bytes())
            self.assertCountEqual(requests[initial_count:], [(agent, held_out[key], revised)
                for agent in ("left", "right") for key in ("target", "neighbor", "keep") for revised in (False, True)])
            evidence = root / "retest-review.json"
            altered_refs = put("altered-refs.json", {**read(references), "reference_source": "Changed after inference"})
            command("review-retest", root, guide, candidate, frozen, retest, altered_refs, evidence,
                    expected_error="differ from the references bound before inference")
            self.assertFalse(evidence.exists())
            changed = put("changed-criteria.json", {**read(criteria), "max_label_regressions_per_agent": 1})
            command("review-retest", root, guide, candidate, frozen, retest, references, evidence,
                    "--criteria", changed, expected_error="does not match the frozen adoption criteria")
            self.assertFalse(evidence.exists())
            command("review-retest", root, guide, candidate, frozen, retest, references, evidence)
            review = read(evidence)
            self.assertTrue(review["score"]["reference_bound_before_requests"])
            self.assertEqual(review["adoption_assessment"]["status"], "ready_for_human_decision")
            self.assertEqual(review["adoption_assessment"]["shared_target_label_repair_ids"], ["target"])
            self.assertTrue(review["adoption_assessment"]["criteria_frozen"])
            for agent in ("left", "right"):
                groups = review["score"]["agents"][agent]["by_stratum"]
                self.assertEqual(groups["target"]["repaired_ids"], ["target"])
                self.assertEqual(groups["neighbor"]["regressed_ids"], [])
                self.assertEqual(groups["preserve"]["regressed_ids"], [])

            acceptance = put("acceptance.json", {"decision": "accept", "reviewer_kind": "human",
                "reviewer_id": "fixture-owner", "revision_id": "fixture-r1", "reason": "Fixture acceptance",
                "base": review["base"], "candidate": review["candidate"],
                "evidence": {"path": evidence.name, "sha256": digest(evidence.read_bytes())}})
            for outcome in ("reject", "defer"):
                decision = put(f"{outcome}-decision.json", {**read(acceptance), "decision": outcome})
                decision_spec = put(f"{outcome}-spec.json", {**read(updated_spec), "decision": decision.name})
                result = root / outcome
                command("resume", root, started, decision_spec, result)
                self.assertEqual(read(result / "decision/manifest.json")["decision"], outcome)
                self.assertEqual((result / "delivery/guide.md").read_bytes(), guide.read_bytes())
                self.assertFalse((result / "publish").exists())
            stale = put("stale-decision.json", {**read(acceptance), "decision": "reject", "revision_id": "other"})
            stale_spec = put("stale-spec.json", {**read(updated_spec), "decision": stale.name})
            stale_output = root / "stale"
            command("resume", root, started, stale_spec, stale_output,
                    expected_error="review decision does not match the round proposal")
            self.assertFalse(stale_output.exists())
            final_spec = put("final-review-spec.json", {**read(updated_spec), "acceptance": acceptance.name})
            delivered = root / "delivered"
            command("resume", root, started, final_spec, delivered)
            self.assertEqual((delivered / "delivery/guide.md").read_bytes(), candidate.read_bytes())
            self.assertEqual(read(delivered / "publish/manifest.json")["version"], review["candidate"]["sha256"])
