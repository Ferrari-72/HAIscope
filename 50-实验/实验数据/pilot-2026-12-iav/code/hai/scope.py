"""Estimate revision scope with D10's local llama.cpp probability model."""

import asyncio
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import httpx

from . import llm, prompts
from .schemas import Edit, Item


ENDPOINT = "http://127.0.0.1:18399/v1/chat/completions"
GGUF = "Qwen3.5-4B-ollama-a9d0a3e1.gguf"
MODEL = "local-llama.cpp/" + GGUF
PARAMS = {
    "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 10,
    "chat_template_kwargs": {"enable_thinking": False},
}


def build_local_scope(runtime: str, parallel: int, context: int):
    directory = Path.home() / ".cache/haiscope"
    binary_dir = directory / ("llama-b12887" if runtime == "cpu" else "llama-b12887-vulkan")
    files = [binary_dir / "llama-server.exe", *sorted(binary_dir.glob("*.dll"))]

    def digest(path):
        with path.open("rb") as source:
            return file_digest(source, "sha256").hexdigest()

    return LocalScope({
        "method": "D10", "model": MODEL, "endpoint": ENDPOINT, "gguf_sha256": digest(directory / GGUF),
        "runtime": runtime, "binary_sha256": {path.name: digest(path) for path in files},
        "context": context, "parallel": parallel, "threads": 8, "cache_reuse": 256,
        "gpu_layers": 99 if runtime == "vulkan" else 0, "parameters": PARAMS,
        "prompt_sha256": sha256(prompts.SCOPE_PROMPT.encode("utf-8")).hexdigest(),
    })


class LocalScope:
    def __init__(self, identity: dict):
        self.identity = identity

    async def batch(self, jobs):
        limit = asyncio.Semaphore(self.identity["parallel"])
        async with httpx.AsyncClient(timeout=180, trust_env=False) as client:
            async def run(job):
                async with limit:
                    return await self._request(client, job)

            tasks = [asyncio.create_task(run(job)) for job in jobs]
            try:
                return await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

    async def _request(self, client, job):
        from run_base_grid import write_atomic

        request = {"identity": self.identity, **job}
        canonical = json.dumps(request, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        request_hash = sha256(canonical.encode("utf-8")).hexdigest()
        path = llm.RUNS_DIR / "cache" / request_hash[:2] / f"{request_hash}.json"
        if path.is_file():
            return json.loads(path.read_bytes()), request_hash

        response = await client.post(ENDPOINT, json=job["payload"])
        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise ValueError(f"D10 local Scope HTTP {response.status_code}: {response.text}") from error
        raw = response.json()
        usage = raw.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(), "request_hash": request_hash,
            "model": self.identity["model"], "cache_scope": job["cache_scope"], "cost_cny": 0,
            "prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
            "cached_tokens": details.get("cached_tokens", 0),
        }
        write_atomic(path.with_suffix(".request"), canonical)
        write_atomic(path, response.content.decode("utf-8"))
        with llm._ledger_lock(llm.RUNS_DIR / "ledger.lock"):
            with (llm.RUNS_DIR / "ledger.jsonl").open("a", encoding="utf-8", newline="\n") as ledger:
                ledger.write(json.dumps(record, ensure_ascii=False) + "\n")
                ledger.flush()
        return raw, request_hash


def _score(raw):
    try:
        token, = raw["choices"][0]["logprobs"]["content"]
        top = token["top_logprobs"]
        if not isinstance(top, list) or not 1 <= len(top) <= PARAMS["top_logprobs"]:
            raise ValueError("missing top logprobs")
        scores = {}
        for candidate in [token, *top]:
            spelling, value = candidate["token"], candidate["logprob"]
            if not isinstance(spelling, str) or type(value) not in (int, float) or not math.isfinite(value) or value > 0:
                raise ValueError("invalid token log probability")
            if spelling.strip() in {"是", "否"}:
                scores[spelling] = value
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None, "d10_invalid", False
    if not scores:
        return 0.5, "d10_logprobs", True
    largest = max(scores.values())
    mass = sum(math.exp(value - largest) for value in scores.values())
    yes = sum(math.exp(value - largest) for spelling, value in scores.items() if spelling.strip() == "是")
    return yes / mass, "d10_logprobs", True


def scope_job(edit: Edit, item: Item, guide: str, attempt: int) -> dict:
    text = prompts.SCOPE_PROMPT.format(applies_when=edit.applies_when, excludes=edit.excludes, text=item.text)
    return {
        "cache_scope": f"task11:d10:scope:{edit.edit_id}:{item.id}:{attempt}",
        "payload": {
            "model": GGUF, **PARAMS,
            "messages": [{"role": "system", "content": guide}, {"role": "user", "content": text}],
        },
    }


async def evaluate_scope(edit: Edit, items: list[Item], guide: str, client: LocalScope) -> tuple[list[dict], list[dict]]:
    rows = []
    evidence = []
    retry = []
    results = await client.batch([scope_job(edit, item, guide, 0) for item in items])
    for index, (item, (raw, digest)) in enumerate(zip(items, results, strict=True)):
        p, method, valid = _score(raw)
        rows.append({"item_id": item.id, "p": p})
        evidence.append({"item_id": item.id, "method": method, "valid": valid, "request_hashes": [digest]})
        if not valid:
            retry.append(index)
    if retry:
        results = await client.batch([scope_job(edit, items[index], guide, 1) for index in retry])
        for index, (raw, digest) in zip(retry, results, strict=True):
            p, method, valid = _score(raw)
            rows[index]["p"] = p
            evidence[index].update(method=method, valid=valid)
            evidence[index]["request_hashes"].append(digest)
    return rows, evidence
