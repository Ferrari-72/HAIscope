"""Run a paired local SocialTC development check against saved article text."""

import argparse
from contextlib import contextmanager
import importlib.util
import json
from pathlib import Path
import re
import socket
import subprocess
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

from local_trial_request_log import HEALTH, LocalRequestRecorder, NoRedirect


DATA = Path(__file__).resolve().parents[1]
GUIDE = DATA / "2026-11-09-ToxiCN-SocialTC多模型诊断/guides/SocialTC.md"
CANDIDATE = DATA / "规则修订记录-v1/primary-function/candidate-guide.md"
PROPOSAL = DATA / "规则修订记录-v1/primary-function.json"
INSTRUCTION = (
    '请选择一个最符合整篇材料的类别。只输出 JSON，字段为 label（1 至 15 的整数类别编号）、'
    'reason（一句简短判定依据）、evidence（从材料逐字截取的证据）。'
)


@contextmanager
def serve(binary, weights, settings, log, opener):
    with socket.socket() as port_check:
        port_check.bind(("127.0.0.1", 18277))
    command = [str(binary.resolve()), "--model", str(weights.resolve()), "--host", "127.0.0.1",
               "--port", "18277", "--threads", str(settings["threads"]), "--parallel", "1",
               "--ctx-size", str(settings["context"]), "--n-gpu-layers", "0"]
    with log.open("xb") as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=log_file, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            until = monotonic() + 90
            while process.poll() is None and monotonic() < until:
                try:
                    with opener.open(HEALTH, timeout=2):
                        break
                except (URLError, TimeoutError):
                    sleep(0.5)
            else:
                raise RuntimeError("Local server did not become ready")
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=15)


def assessment(text, article):
    cleared = text.strip()
    if not cleared:
        return {"status": "missing", "label": None}
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", cleared, re.DOTALL)
    try:
        response = json.loads(fence[1] if fence else cleared)
    except ValueError:
        return {"status": "invalid", "label": None}
    if not isinstance(response, dict) or type(response.get("label")) is not int or not 1 <= response["label"] <= 15:
        return {"status": "invalid", "label": None}
    evidence = response.get("evidence")
    return {
        "status": "valid", "label": response["label"], "reason": response.get("reason"),
        "evidence": evidence, "verbatim_evidence": isinstance(evidence, str) and bool(evidence.strip()) and evidence in article,
    }


def run(args):
    file = DATA / "ToxiCN-本地千问归属小试-v1/run.py"
    spec = importlib.util.spec_from_file_location("recorded_qwen_runner", file)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)

    preset_path = args.trial / "preset.json"
    preset = base.load(preset_path)
    raw_guide = GUIDE.read_text(encoding="utf-8-sig")
    revised = CANDIDATE.read_text(encoding="utf-8")
    if revised != raw_guide + "\n" + base.load(PROPOSAL)["patch"]:
        raise ValueError("Revised guide differs from the recorded append")
    settings = preset["generation"]
    input_hashes = {
        "guide_sha256": base.digest(GUIDE), "candidate_sha256": base.digest(CANDIDATE),
        "proposal_sha256": base.digest(PROPOSAL), "weights_sha256": base.digest(args.weights),
    }
    if any(preset[name] != value for name, value in input_hashes.items()):
        raise ValueError("Saved preset does not match the model or guide")
    manifest = {**input_hashes, "settings": settings, "preset_sha256": base.digest(preset_path),
                "runtime_sha256": base.digest(args.server), "runner_sha256": base.digest(Path(__file__)),
                "transport_sha256": base.digest(file)}
    stage = args.stage
    ids = [case["id"] for case in preset["cases"]]
    if len(set(ids)) != len(ids) or not ids:
        raise ValueError("Preset must contain unique cases")
    if stage == "new":
        freeze = base.load(args.trial / "freeze.json")
        if (freeze["manifest"] != manifest or freeze["case_ids"] != ids
                or freeze["old_sha256"] != base.digest(args.trial / "old.json")
                or freeze["old_requests_sha256"] != base.digest(args.trial / "old.requests.jsonl")):
            raise ValueError("Revised run differs from its old-run freeze")

    guide = raw_guide if stage == "old" else revised
    rows = []
    for case in preset["cases"]:
        metadata = f"已核发布者：{case['publisher']}\n" if case["publisher"] else ""
        messages = [{"role": "system", "content": guide},
                    {"role": "user", "content": f"{metadata}全文：{case['text']}\n\n{INSTRUCTION}"}]
        rows.append((case["id"], {
            "messages": messages, "max_tokens": settings["max_tokens"], "temperature": settings["temperature"],
            "seed": settings["seed"], "cache_prompt": settings["cache_prompt"],
        }))
    results = {}
    opener = build_opener(ProxyHandler({}), NoRedirect())
    with (args.trial / (stage + ".requests.jsonl")).open("x", encoding="utf-8", newline="\n") as request_log:
        base.HTTP = LocalRequestRecorder(opener, rows, request_log)
        with serve(args.server, args.weights, settings, args.trial / (stage + ".server.log"), opener):
            for case, (i, expected) in zip(preset["cases"], rows):
                visible, tokens = base.complete(expected["messages"], settings["max_tokens"])
                results[i] = {"visible": visible, "tokens": tokens, **assessment(visible, case["text"])}
                print(i, results[i]["status"], results[i]["label"], flush=True)
        base.HTTP.verify_finished()
    with (args.trial / (stage + ".json")).open("x", encoding="utf-8", newline="\n") as output:
        json.dump({"stage": stage, "manifest": manifest, "records": results}, output, indent=2, ensure_ascii=False)
        output.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("stage", choices=("old", "new"))
    parser.add_argument("weights", type=Path)
    parser.add_argument("server", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
