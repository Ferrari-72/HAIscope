"""Test the SocialTC scope guard on a saved, matched local baseline."""

import argparse
import json
import os
from pathlib import Path
import re
from urllib.request import ProxyHandler, Request, build_opener

from local_trial_request_log import LocalRequestRecorder, NoRedirect, TARGET, digest, read, verify_stage
from replay_policy_feedback import gate
from run_local_socialtc_check import GUIDE, PROPOSAL, serve
from run_local_socialtc_name_check import INSTRUCTION, assess_named, category_ids


SCOPE_INSTRUCTION = """按上面的原指南评估全文，供限域补丁判断是否介入。逐项独立判断：
- everyday：是否满足生活常识的定义和来源要求。
- encyclopedia：是否满足百科知识的定义和来源要求。
- third_competitor：是否存在有实质竞争的第三类，例如操作教程、解决方案或观点洞察。
- 以上三项各用 yes、no 或 unknown。无法确认时用 unknown。
- function：全文主要帮助读者采取日常行动时用 action，主要系统解释知识时用 explanation，
  两者确实并列时用 balanced，证据不足时用 unknown。以全文为单位判断。
只输出一个 JSON 对象。除以上四个字段，再给出 evidence 对象，按同名键各给一个可逐字核对的原文片段。
没有把握时允许用空字符串；不要编造出处、证据或第三类。"""
FIELDS = ("everyday", "encyclopedia", "third_competitor", "function")


def apply_scope(fields, article, old_label, categories):
    if not isinstance(fields, dict) or any(key not in fields for key in FIELDS):
        return old_label, "invalid_scope"
    case = {"id": "scope", "qualifications": dict(zip(categories, (
        fields["everyday"], fields["encyclopedia"],
    ))), "third_competitor": fields["third_competitor"], "function": fields["function"]}
    try:
        route = gate(case, categories)
    except ValueError:
        return old_label, "invalid_scope"
    if route != "applicable":
        return old_label, route
    if fields["function"] == "balanced":
        return old_label, "balanced_no_override"
    if old_label is None:
        return old_label, "invalid_baseline"
    evidence = fields.get("evidence")
    if not isinstance(evidence, dict) or any(
        not isinstance(evidence.get(key), str)
        or not evidence[key].strip() or evidence[key] not in article for key in FIELDS
    ):
        return old_label, "unsupported_scope"
    everyday, encyclopedia = categories
    return (encyclopedia if fields["function"] == "explanation" else everyday), "applicable"


def parse_fields(text):
    text = text.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL)
    try:
        return json.loads(fence[1] if fence else text)
    except ValueError:
        return None


def body(guide, case, settings, instruction):
    publisher = f"已核发布者：{case['publisher']}\n" if case["publisher"] else ""
    return {"messages": [{"role": "system", "content": guide}, {
        "role": "user", "content": f"{publisher}全文：{case['text']}\n\n{instruction}",
    }], **{key: settings[key] for key in ("max_tokens", "temperature", "seed", "cache_prompt")}}


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def run(directory, weights, server, ids):
    preset, old, execution = (read(directory / name) for name in (
        "preset.json", "old.json", "execution-plan.json",
    ))
    guide = GUIDE.read_text(encoding="utf-8-sig")
    categories = ["生活常识", "百科知识"]
    names = category_ids(guide)
    settings = preset["generation"]
    manifest = old["manifest"]
    hashes = {key: digest(path.read_bytes()) for key, path in (
        ("guide_sha256", GUIDE), ("proposal_sha256", PROPOSAL),
        ("weights_sha256", weights), ("runtime_sha256", server),
        ("preset_sha256", directory / "preset.json"),
    )}
    if (old["stage"] != "old" or manifest["settings"] != settings
            or any(manifest[key] != value for key, value in hashes.items())
            or execution["preset_sha256"] != hashes["preset_sha256"]
            or preset["instruction"] != INSTRUCTION):
        raise ValueError("The baseline and paired inputs differ")
    originals = old["records"]
    cases = {case["id"]: case for case in preset["cases"]}
    verified = verify_stage(directory / "old.requests.jsonl", [
        (case_id, body(guide, case, settings, INSTRUCTION)) for case_id, case in cases.items()
    ], originals)
    for case_id, record in originals.items():
        decoded = assess_named(record["visible"], cases[case_id]["text"], names)
        if any(record.get(key) != value for key, value in decoded.items()):
            raise ValueError(f"{case_id}: saved baseline label differs from its response")
    if not ids or len(ids) != len(set(ids)) or not set(ids) <= cases.keys():
        raise ValueError("Expected distinct IDs from the frozen baseline")
    files = [Path(__file__), directory / "old.json", directory / "old.requests.jsonl",
             directory / "execution-plan.json"]
    freeze = {
        "case_ids": ids, "baseline_manifest": manifest, "verified_old_requests": verified,
        "scope_instruction": SCOPE_INSTRUCTION, "runtime_overrides": execution["runtime_overrides"],
        "sha256": {path.name: digest(path.read_bytes()) for path in files},
    }
    write(directory / "scope-freeze.json", freeze)
    overrides = freeze["runtime_overrides"]
    os.environ["LLAMA_ARG_REASONING"] = overrides["LLAMA_ARG_REASONING"]
    rows = [(case_id, body(guide, cases[case_id], settings, SCOPE_INSTRUCTION)) for case_id in ids]
    opener = build_opener(ProxyHandler({}), NoRedirect())
    output = {}
    with (directory / "scope.requests.jsonl").open("x", encoding="utf-8", newline="\n") as log, (
        directory / "scope.responses.jsonl"
    ).open("x", encoding="utf-8", newline="\n") as responses:
        recorder = LocalRequestRecorder(opener, rows, log)
        with serve(server, weights, settings, directory / "scope.server.log", opener):
            for case_id, request_body in rows:
                request = Request(TARGET, json.dumps(request_body).encode("utf-8"),
                                  {"Content-Type": "application/json"})
                with recorder.open(request, timeout=overrides["client_timeout_seconds"]) as response:
                    reply = json.load(response)
                text = reply["choices"][0]["message"]["content"] or ""
                fields = parse_fields(text)
                original = originals[case_id].get("emitted_category")
                label, route = apply_scope(fields, cases[case_id]["text"], original, categories)
                output[case_id] = {"old": original, "new": label, "route": route, "visible": text,
                                   "fields": fields, "status": "valid" if label else "invalid"}
                responses.write(json.dumps({"id": case_id, **output[case_id]}, ensure_ascii=False) + "\n")
                responses.flush()
                print(case_id, original, label, route, flush=True)
        recorder.verify_finished()
    verified_scope = verify_stage(directory / "scope.requests.jsonl", rows, output)
    write(directory / "scope.json", {"records": output, "verified_scope_requests": verified_scope,
          "scope_freeze_sha256": digest((directory / "scope-freeze.json").read_bytes())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "weights", "server"):
        parser.add_argument(name, type=Path)
    parser.add_argument("ids", nargs="+")
    args = parser.parse_args()
    run(args.directory, args.weights, args.server, args.ids)


if __name__ == "__main__":
    main()
