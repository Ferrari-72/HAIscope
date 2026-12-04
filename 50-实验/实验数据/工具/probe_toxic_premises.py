"""Probe source-grounded premise extraction without supplying reference labels."""

import argparse
import json
import os
from pathlib import Path
import re
from urllib.request import ProxyHandler, Request, build_opener

from local_trial_request_log import LocalRequestRecorder, NoRedirect, TARGET, verify_stage
from prepare_impact_development import TRAIN
from replay_diagnostic_selection import digest, encode, read
from run_local_socialtc_check import serve


VALUES = {"role": ("author", "other", "unknown"), "reproduced": ("yes", "no", "unknown"),
          "independent": ("yes", "no", "unknown")}
IDS = ("3161", "5455", "0198", "9147", "2503", "5046")
INSTRUCTION = """只根据给出的评论原文核查以下三个事实，不输出毒性标签。
role：评论中讨论的关键攻击性或归责性主张是谁提出的。作者本人用 author，被引用或被质问的人用 other，未找到或不确定用 unknown。
reproduced：评论是否明确写出了具体的攻击或贬损主张。写出具体命题用 yes，仅提到有人辱骂或归责但不写出主张用 no，无法判定用 unknown。
independent：除了转述、被质问的主张或对攻击的讨论之外，作者自己有没有额外的明确冒犯。用 yes、no、unknown。
每项给出 value 和一个最相关的原文编号 span。没有支持判断的编号时使用 unknown 和 0。
只输出 JSON，例如 {"role":{"value":"unknown","span":0},"reproduced":{"value":"unknown","span":0},"independent":{"value":"unknown","span":0}}。"""


def parse_premises(raw, spans):
    try:
        data = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw.strip()))
    except json.JSONDecodeError:
        data = None
    result = {}
    for key, allowed in VALUES.items():
        guess = data.get(key) if isinstance(data, dict) else None
        guess = guess if isinstance(guess, dict) else {}
        value, number = guess.get("value"), guess.get("span")
        result[key] = ({"value": value, "quote": spans[number - 1]}
                       if value in allowed and value != "unknown" and type(number) is int and 1 <= number <= len(spans)
                       else {"value": "unknown", "quote": None})
    return result


def run(workspace, directory, weights, server):
    source = workspace / TRAIN
    corpus = read(source)
    cases = {i: corpus[int(i)]["content"] for i in IDS}
    scope = {i: re.findall(r"[^。！？!?，,；;\n]+[。！？!?，,；;]*", cases[i]) for i in IDS}
    if any(not parts or any(span not in cases[i] for span in parts) for i, parts in scope.items()):
        raise ValueError("Source span construction failed")
    settings = {"threads": 4, "context": 4096}
    rows = [(i, {"messages": [{"role": "system", "content": INSTRUCTION},
                             {"role": "user", "content": "\n".join(f"[{n}] {span}"
                                                       for n, span in enumerate(scope[i], 1))}],
                 "temperature": 0, "seed": 42, "max_tokens": 224, "cache_prompt": False})
            for i in IDS]
    with weights.open("rb") as file:
        from hashlib import file_digest
        weight_hash = file_digest(file, "sha256").hexdigest()
    if weight_hash != "a9d0a3e1d8c91732a3812becd31f8d4a8ff57414903f226306069f0437e2ac50":
        raise ValueError("Unexpected local weights")
    directory.mkdir()
    (directory / "freeze.json").write_bytes(encode({"ids": IDS, "source_sha256": digest(source.read_bytes()),
        "weights_sha256": weight_hash, "server_sha256": digest(server.read_bytes()), "case_spans": scope,
        "runner_sha256": digest(Path(__file__).read_bytes())}))
    os.environ["LLAMA_ARG_REASONING"] = "off"
    opener = build_opener(ProxyHandler({}), NoRedirect())
    log = directory / "requests.jsonl"
    records = {}
    with log.open("x", encoding="utf-8", newline="\n") as out:
        recorder = LocalRequestRecorder(opener, rows, out)
        with serve(server, weights, settings, directory / "server.log", opener):
            for i, body in rows:
                request = Request(TARGET, json.dumps(body).encode(), {"Content-Type": "application/json"})
                with recorder.open(request, timeout=360) as response:
                    raw = json.load(response)["choices"][0]["message"]["content"] or ""
                records[i] = {"status": "recorded", "visible": raw, "premises": parse_premises(raw, scope[i])}
                print(i, records[i]["premises"], flush=True)
        recorder.verify_finished()
    (directory / "result.json").write_bytes(encode({"records": records,
        "request_audit": verify_stage(log, rows, records), "freeze_sha256": digest((directory / "freeze.json").read_bytes())}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "directory", "weights", "server"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(path.resolve() for path in vars(args).values()))
