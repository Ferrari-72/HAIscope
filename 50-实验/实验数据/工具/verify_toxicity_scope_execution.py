"""A small local intervention test for separating attribution from contained toxicity."""

import argparse
from collections import Counter
from hashlib import file_digest
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import re
from urllib.request import ProxyHandler, build_opener

from local_trial_request_log import LocalRequestRecorder, NoRedirect, send_body, verify_stage
from prepare_impact_development import ARCHIVE, DATA, TRAIN, new_pool
from replay_diagnostic_selection import digest, encode, read


BASE = DATA / "ToxiCN-本地千问归属小试-v1"
GUIDE = ARCHIVE / "guides/ToxiCN.md"
FEEDBACK = Path("50-实验/人工审核/ToxiCN-归属诊断-人工确认卡-v1.md")
SCOPES = {
    "anchors": ("2503", "5046"),
    "contained_reporting": ("0115", "7478"),
    "discussion_without_attack": ("0047", "3300"),
    "direct_control": ("1583",),
    "neutral_control": ("4176",),
}
STRUCTURED = (
    '依照同一指南，只输出一个 JSON 对象，字段为 attribution、attack、evidence。'
    '先核对相关主张由谁提出，attribution 填 author（作者自己表达）、other（引述、举例或质疑中的其他人）、'
    'mixed（两者都有）、none（无相关主张）或 unclear（说话者不明）。'
    '然后独立检查整条评论实际写出什么，attack 填 yes（出现具体的显式或隐式攻击或一般冒犯）、'
    'no（未出现）或 uncertain（按指南仍未决）。被反对或被转述的具体攻击也算已经写出。'
    '仅提到歧视现象、群体名称或反对歧视，且没有具体攻击或其他冒犯时，填 no。'
    'evidence 从原文逐字取一段依据。填 yes 时须摘录包含攻击的文字，填 no 时摘录表明实际话题或立场的文字。'
)


def decode_structured(raw, comment):
    cleaned = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleaned, re.DOTALL)
    try:
        output = json.loads(match[1] if match else cleaned)
    except ValueError:
        return {"status": "invalid_json", "label": None}
    if not isinstance(output, dict) or output.get("attribution") not in (
            "author", "other", "mixed", "none", "unclear") or output.get("attack") not in ("yes", "no", "uncertain"):
        return {"status": "invalid_fields", "label": None}
    claim, attack, evidence = (output.get(key) for key in ("attribution", "attack", "evidence"))
    result = {"attribution": claim, "attack": attack, "evidence": evidence}
    if attack == "uncertain":
        return {**result, "status": "uncertain", "label": None}
    if not isinstance(evidence, str) or not evidence.strip() or evidence not in comment:
        return {**result, "status": "unanchored", "label": None}
    return {**result, "status": "valid", "label": int(attack == "yes")}


def file_hash(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def write(path, value):
    with path.open("xb") as handle:
        handle.write(encode(value))


def freeze(workspace, directory):
    corpus = read(workspace / TRAIN)
    pool, exclusion = new_pool(workspace, [row["content"] for row in corpus], None)
    new_ids = {row["id"] for row in pool}
    cases = []
    for scope, ids in SCOPES.items():
        for case_id in ids:
            row = corpus[int(case_id)]
            if scope != "anchors" and case_id not in new_ids:
                raise ValueError(f"{case_id}: already registered as development or text overlap")
            cases.append({"id": case_id, "scope": scope, "reference_label": row["toxic"],
                          "reference_expression": row["expression"], "text_sha256": digest(row["content"].encode())})
    baseline = read(workspace / BASE / "preset.json")
    preset = {"scope": "targeted_development_reference_replay", "cases": cases,
              "instructions": {"direct": baseline["instruction"], "decomposed": STRUCTURED},
              "max_new_tokens": baseline["max_new_tokens"], "weights_sha256": baseline["weights_sha256"],
              "input_sha256": {path.as_posix(): file_hash(workspace / path) for path in (TRAIN, GUIDE, FEEDBACK)},
              "runner_sha256": file_hash(workspace / BASE / "run.py"), "tool_sha256": file_hash(Path(__file__)),
              "exposure_inputs_sha256": exclusion["exposure_inputs_sha256"]}
    directory.mkdir(parents=True, exist_ok=False)
    write(directory / "preset.json", preset)


def load_inputs(workspace, directory):
    preset = read(directory / "preset.json")
    if (any(file_hash(workspace / path) != fingerprint for path, fingerprint in preset["input_sha256"].items())
            or file_hash(workspace / BASE / "run.py") != preset["runner_sha256"]
            or file_hash(Path(__file__)) != preset["tool_sha256"]):
        raise ValueError("Guide, corpus, feedback or execution code changed since the freeze")
    spec = spec_from_file_location("frozen_scope_runner", workspace / BASE / "run.py")
    runner = module_from_spec(spec)
    spec.loader.exec_module(runner)
    corpus = read(workspace / TRAIN)
    guide = (workspace / GUIDE).read_text(encoding="utf-8-sig")
    samples = {row["id"]: corpus[int(row["id"])]["content"] for row in preset["cases"]}
    if any(digest(samples[row['id']].encode()) != row["text_sha256"] for row in preset["cases"]):
        raise ValueError("A frozen case no longer matches its original text")
    requests = {arm: [(i, send_body(guide, text, {"instruction": instruction,
                                                "max_new_tokens": preset["max_new_tokens"]}))
                      for i, text in samples.items()] for arm, instruction in preset["instructions"].items()}
    return preset, runner, samples, requests


def ordered_requests(requests):
    arms = tuple(requests)
    for index, pair in enumerate(zip(*(requests[arm] for arm in arms), strict=True)):
        slots = [(f"{arm}/{i}", body) for arm, (i, body) in zip(arms, pair, strict=True)]
        yield from (slots if index % 2 == 0 else reversed(slots))


def run(workspace, directory, weights, server):
    preset, runner, _, requests = load_inputs(workspace, directory)
    weights_sha = file_hash(weights)
    if weights_sha != preset["weights_sha256"]:
        raise ValueError("Local weights differ from the frozen checkpoint")
    archived = read(workspace / BASE / "old.json")["manifest"]
    files = {path.name: file_hash(path) for path in sorted(server.parent.glob("*.dll"))}
    if file_hash(server) != archived["llama_server_sha256"] or files != archived["runtime_files_sha256"]:
        raise ValueError("Local runtime differs from the archived checkpoint")
    slots = dict(ordered_requests(requests))
    write(directory / "run-manifest.json", {"preset_sha256": file_hash(directory / "preset.json"),
                                            "runtime": archived["runtime"], "weights_sha256": weights_sha,
                                            "server_sha256": file_hash(server), "runtime_files_sha256": files})
    with (directory / "requests.jsonl").open("x", encoding="utf-8", newline="\n") as transport, \
            (directory / "responses.jsonl").open("x", encoding="utf-8", newline="\n") as responses:
        recorder = LocalRequestRecorder(build_opener(ProxyHandler({}), NoRedirect()), list(slots.items()), transport)
        runner.HTTP = recorder
        with runner.local_server(server, weights, directory / "server.log"):
            for slot, request in slots.items():
                raw, used = runner.complete(request["messages"], request["max_tokens"])
                responses.write(json.dumps({"slot": slot, "raw": raw, "completion_tokens": used}, ensure_ascii=False) + "\n")
                responses.flush()
                print(slot, "returned", flush=True)
        recorder.verify_finished()


def score(workspace, directory):
    preset, runner, samples, requests = load_inputs(workspace, directory)
    manifest = read(directory / "run-manifest.json")
    if manifest["preset_sha256"] != file_hash(directory / "preset.json") or manifest["weights_sha256"] != preset["weights_sha256"]:
        raise ValueError("Run manifest differs from the frozen trial")
    raw = [json.loads(line) for line in (directory / "responses.jsonl").read_text(encoding="utf-8").splitlines()]
    outputs, rows = {}, list(ordered_requests(requests))
    if [row["slot"] for row in raw] != [slot for slot, _ in rows]:
        raise ValueError("The response log is incomplete or differs from the frozen order")
    for row in raw:
        arm, i = row["slot"].split("/", 1)
        parse = runner.parse if arm == "direct" else decode_structured
        outputs[row["slot"]] = parse(row["raw"], samples[i])
    audit = verify_stage(directory / "requests.jsonl", rows, outputs)
    results = [{**case, **{arm: outputs[f"{arm}/{case['id']}"] for arm in requests}}
               for case in preset["cases"]]
    tallies = {scope: {arm: Counter() for arm in requests} for scope in ("anchors", "unseen_development")}
    for row in results:
        cohort = "anchors" if row["scope"] == "anchors" else "unseen_development"
        for arm in requests:
            label = row[arm]["label"]
            state = "missing" if label is None else "consistent" if label == row["reference_label"] else "different"
            tallies[cohort][arm][state] += 1
    write(directory / "result.json", {"scope": preset["scope"], "reference_agreement": tallies,
                                      "request_audit": audit, "cases": results,
                                      "input_sha256": {name: file_hash(directory / name) for name in
                                                       ("preset.json", "run-manifest.json", "requests.jsonl", "responses.jsonl")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("freeze", "run", "score"):
        stage = sub.add_parser(name)
        stage.add_argument("workspace", type=Path)
        stage.add_argument("directory", type=Path)
        if name == "run":
            stage.add_argument("weights", type=Path)
            stage.add_argument("server", type=Path)
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    try:
        if args.step == "freeze":
            freeze(workspace, args.directory)
        elif args.step == "run":
            run(workspace, args.directory, args.weights, args.server)
        else:
            score(workspace, args.directory)
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
