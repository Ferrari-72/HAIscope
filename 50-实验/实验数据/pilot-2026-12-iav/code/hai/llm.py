"""SiliconFlow chat, raw response cache, and token ledger for the pilot."""

import asyncio
import errno
import hashlib
import json
import os
import sys
import time
import warnings
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from uuid import uuid4
from weakref import WeakValueDictionary

import openai


_ANNOTATION_MODELS = {
    "baseline": {"A": "deepseek-ai/DeepSeek-V4.1-Flash", "B": "zai-org/GLM-5.3-Flash"},
    "free": {"A": "Qwen/Qwen3-8B", "B": "THUDM/GLM-4-9B-0414"},
    "flash": {"A": "inclusionAI/Ling-flash-2.0", "B": "zai-org/GLM-5.3-Flash"},
}
_ANNOTATION_PROFILE = os.environ.get("HAISCOPE_ANNOTATION_PROFILE", "baseline")
if _ANNOTATION_PROFILE not in _ANNOTATION_MODELS:
    raise ValueError("HAISCOPE_ANNOTATION_PROFILE must be baseline, free, or flash")

MODELS = {
    **_ANNOTATION_MODELS[_ANNOTATION_PROFILE],
    "STRONG": "Qwen/Qwen3.8-27B",
    "PROXY": "Qwen/Qwen2.5-7B-Instruct",
}
PAID_PROXY_MODEL = "Pro/Qwen/Qwen2.5-7B-Instruct"
XING_PROXY_MODEL = "XingChenAGI/Xing4.1-Preview"

# Input, output, and cached input in CNY per million tokens.
PRICE_PER_MILLION_CNY = {
    _ANNOTATION_MODELS["baseline"]["A"]: (2.00, 8.00, 0.04),
    _ANNOTATION_MODELS["baseline"]["B"]: (0.80, 2.80, 0.23),
    _ANNOTATION_MODELS["free"]["A"]: (0.00, 0.00, 0.00),
    _ANNOTATION_MODELS["free"]["B"]: (0.00, 0.00, 0.00),
    _ANNOTATION_MODELS["flash"]["A"]: (1.00, 4.00, None),
    MODELS["STRONG"]: (3.00, 12.00, None),
    MODELS["PROXY"]: (0.00, 0.00, 0.00),
    PAID_PROXY_MODEL: (0.35, 0.35, None),
    XING_PROXY_MODEL: (0.00, 0.00, 0.00),
}
RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"
_MAX_RETRIES = 6
_CONTENT_REJECTION_HTTP_STATUS = 451
_CONTENT_REJECTION_PROVIDER_CODE = 20021
_sleep = asyncio.sleep
_request_locks = WeakValueDictionary()
_batch_client_factory = ContextVar("batch_client_factory", default=None)
trace_proxy_trial = False
_PROJECT_BUDGET_CNY = Decimal("90")
_MILLION = Decimal(1_000_000)
# Published context limits, with full input and output allowances reserved separately.
_PAID_CONTEXT = {
    "deepseek-ai/DeepSeek-V4.1-Flash": 1_048_576,
    "zai-org/GLM-5.3-Flash": 1_048_576,
    "inclusionAI/Ling-flash-2.0": 131_072,
    "Qwen/Qwen3.8-27B": 262_144,
    PAID_PROXY_MODEL: 32_768,
}


class ProjectBudgetError(RuntimeError):
    """A new request cannot be funded safely by the cumulative project budget."""


class XingProxyUnavailableError(RuntimeError):
    """The provider declined the current Xing free route."""


def model_identity(agent: str, *, dataset: str = "socialtc") -> dict[str, str]:
    """Return the model identity for manifests and dataset-specific annotation."""
    if dataset not in {"socialtc", "toxicn"}:
        raise ValueError(f"Unknown annotation dataset: {dataset!r}")
    profile = _ANNOTATION_PROFILE if dataset == "socialtc" and agent in {"A", "B"} else "baseline"
    model = _ANNOTATION_MODELS[profile].get(agent, MODELS[agent])
    return {"profile": profile, "agent": agent, "model": model}


def _read_api_key() -> str:
    path = Path(os.environ["LOCALAPPDATA"]) / "HAIscope" / "secrets" / "providers.json"
    with path.open(encoding="utf-8-sig") as source:
        return json.load(source)["providers"]["siliconflow"]["api_key"]


def _new_client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(
        base_url="https://api.siliconflow.cn/v1",
        api_key=_read_api_key(),
        max_retries=0,
    )


async def _send(payload: dict) -> dict:
    batch_factory = _batch_client_factory.get()
    if batch_factory is not None:
        return await _send_with_client(batch_factory(), payload)
    async with _new_client() as client:
        return await _send_with_client(client, payload)


def _trace_proxy_status(model: str, status: int, attempt: int) -> None:
    if trace_proxy_trial and model == MODELS["PROXY"]:
        print(json.dumps({
            "event": "oracle_proxy_http", "time": datetime.now(timezone.utc).isoformat(),
            "model": model, "status": status, "attempt": attempt,
        }), file=sys.stderr, flush=True)


async def _send_with_client(client: openai.AsyncOpenAI, payload: dict) -> dict:
    retries = 0
    while True:
        try:
            response = await client.chat.completions.with_raw_response.create(**payload)
            _trace_proxy_status(payload["model"], response.http_response.status_code, retries + 1)
            return response.http_response.json()
        except openai.APIStatusError as error:
            status = error.status_code
            _trace_proxy_status(payload["model"], status, retries + 1)
            problem = str(error).lower()
            if payload["model"] == XING_PROXY_MODEL and (status == 402 or str(error.code) == "30001"):
                raise XingProxyUnavailableError("Xing free PROXY stopped: HTTP 402 (Error code: 402)") from error
            if status == _CONTENT_REJECTION_HTTP_STATUS and str(error.code) == str(_CONTENT_REJECTION_PROVIDER_CODE):
                return {"http_status": status, "body": error.response.json()}
            if status == 429 or (_is_free(payload["model"]) and 500 <= status < 600):
                if retries == _MAX_RETRIES:
                    raise
                await _sleep(2 ** retries)
                retries += 1
            elif (
                status in (400, 422)
                and "extra_body" in payload
                and "enable_thinking" in problem
                and any(word in problem for word in ("support", "unknown parameter", "unrecognized", "不支持"))
            ):
                payload.pop("extra_body")
                warnings.warn(
                    f"{payload['model']} request returned HTTP {status}. Retrying without enable_thinking.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            else:
                raise


@contextmanager
def _ledger_lock(path: Path):
    # Keep the same lock file across writers. Closing its handle releases the lock.
    with path.open("a+b") as lock:
        if os.name == "nt":
            import msvcrt

            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno != errno.EACCES:
                        raise
                    time.sleep(0.01)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        yield


def _is_free(model: str) -> bool:
    return PRICE_PER_MILLION_CNY.get(model) == (0.00, 0.00, 0.00)


def _budget_rates(model: str) -> tuple[Decimal, Decimal]:
    if model not in _PAID_CONTEXT:
        raise ProjectBudgetError(f"No verified budget bound for paid model {model}")
    input_rate, output_rate, _ = PRICE_PER_MILLION_CNY[model]
    # Take the higher output figure when the public page and its model card disagree.
    if model == MODELS["STRONG"]:
        output_rate = 14.4
    return Decimal(str(input_rate)), Decimal(str(output_rate))


def _request_ceiling(model: str) -> Decimal:
    if _is_free(model):
        return Decimal(0)
    input_rate, output_rate = _budget_rates(model)
    return _PAID_CONTEXT[model] * (input_rate + output_rate) / _MILLION


def _budget_limit() -> Decimal:
    try:
        limit = Decimal(os.environ.get("HAISCOPE_PROJECT_BUDGET_CNY", str(_PROJECT_BUDGET_CNY)))
    except InvalidOperation as error:
        raise ProjectBudgetError("Invalid HAISCOPE_PROJECT_BUDGET_CNY") from error
    if not limit.is_finite() or not 0 <= limit <= _PROJECT_BUDGET_CNY:
        raise ProjectBudgetError("HAISCOPE_PROJECT_BUDGET_CNY must be between 0 and 90")
    return limit


def _read_holds() -> dict:
    path = RUNS_DIR / "budget_holds.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _reserve_budget(model: str, request_hash: str, cache_path: Path, max_tokens: int) -> bool:
    limit = _budget_limit()
    ceiling = _request_ceiling(model)
    if not isinstance(max_tokens, int) or not 0 < max_tokens <= _PAID_CONTEXT[model]:
        raise ProjectBudgetError(f"No verified budget bound for max_tokens={max_tokens!r}")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with _ledger_lock(RUNS_DIR / "ledger.lock"):
        if cache_path.is_file():
            return False
        holds = _read_holds()
        if request_hash in holds:
            raise ProjectBudgetError(f"Project budget has an unresolved hold for {request_hash}")

        spent = Decimal(0)
        settled = set()
        already_logged = False
        ledger_path = RUNS_DIR / "ledger.jsonl"
        if ledger_path.exists():
            with ledger_path.open(encoding="utf-8") as ledger:
                for line in ledger:
                    row = json.loads(line, parse_float=Decimal)
                    already_logged |= row["request_hash"] == request_hash
                    if row.get("budget_charge_cny") is not None:
                        settled.add(row["request_hash"])
                        spent += Decimal(row["budget_charge_cny"])
                    elif "budget_charge_cny" not in row or row["request_hash"] not in holds:
                        cost = row.get("cost_cny")
                        spent += _request_ceiling(row["model"]) if cost is None else Decimal(cost)
        if already_logged:
            raise ProjectBudgetError(f"Project budget already logged request without readable cache {request_hash}")

        held = sum(Decimal(hold["cny"]) for key, hold in holds.items() if key not in settled)
        if spent + held + ceiling > limit:
            raise ProjectBudgetError(
                f"Project budget refuses {model}: spent and reserved {spent + held} CNY, "
                f"new upper bound {ceiling} CNY, limit {limit} CNY"
            )
        holds[request_hash] = {"model": model, "cny": str(ceiling)}
        _write_cache(RUNS_DIR / "budget_holds.json", holds, durable=True)
        return True


def _release_budget(request_hash: str) -> None:
    with _ledger_lock(RUNS_DIR / "ledger.lock"):
        holds = _read_holds()
        del holds[request_hash]
        _write_cache(RUNS_DIR / "budget_holds.json", holds, durable=True)


def _budget_charge(model: str, usage: dict) -> Decimal | None:
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if any(type(count) is not int or count < 0 for count in (prompt, completion)):
        return None
    details = usage.get("completion_tokens_details") or {}
    reasoning = details.get("reasoning_tokens", 0)
    total = usage.get("total_tokens", prompt + completion)
    if reasoning is not None and (type(reasoning) is not int or not 0 <= reasoning <= completion):
        return None
    if type(total) is not int or total < prompt + completion:
        return None
    input_rate, output_rate = _budget_rates(model)
    return (prompt * input_rate + (total - prompt) * output_rate) / _MILLION


def _append_ledger(
    model: str, request_hash: str, raw: dict, cache_scope: str | None, *, reserved: bool = False,
) -> None:
    usage = raw.get("usage") or {}
    rejected = raw.get("http_status") == _CONTENT_REJECTION_HTTP_STATUS
    prompt_tokens = usage.get("prompt_tokens") or 0
    completion_tokens = usage.get("completion_tokens") or 0
    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_tokens = prompt_details.get("cached_tokens")
    if cached_tokens is None:
        cached_tokens = usage.get("prompt_cache_hit_tokens", usage.get("cached_tokens")) or 0

    cost_cny = None
    prices = PRICE_PER_MILLION_CNY.get(model)
    if prices is not None and not rejected and (usage or _is_free(model)):
        input_price, output_price, cached_price = prices
        if cached_price is None:
            cached_price = input_price
        cost_cny = (
            (prompt_tokens - cached_tokens) * input_price
            + completion_tokens * output_price
            + cached_tokens * cached_price
        ) / 1_000_000

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "request_hash": request_hash,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "cost_cny": cost_cny,
    }
    if rejected:
        record.update(
            http_status=_CONTENT_REJECTION_HTTP_STATUS,
            provider_code=_CONTENT_REJECTION_PROVIDER_CODE,
            usage_reported=False,
        )
    if reserved:
        charge = _budget_charge(model, usage)
        record["budget_charge_cny"] = str(charge) if charge is not None else None
        if charge is None:
            record["usage_reported"] = False
            record["cost_cny"] = None
    if cache_scope is not None:
        record["cache_scope"] = cache_scope
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with _ledger_lock(RUNS_DIR / "ledger.lock"):
        with (RUNS_DIR / "ledger.jsonl").open("ab") as ledger:
            ledger.write(line)
            ledger.flush()
            if reserved:
                os.fsync(ledger.fileno())


def _write_cache(path: Path, raw: dict, *, durable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(raw, output, ensure_ascii=False)
            if durable:
                output.flush()
                os.fsync(output.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


async def chat(
    model: str,
    system: str,
    user: str,
    *,
    json_mode: bool = True,
    logprobs: bool = False,
    max_tokens: int = 300,
    cache_scope: str | None = None,
) -> dict:
    """Return one completion. A stable cache scope isolates repeats and parse retries."""
    request = {
        "model": model,
        "system": system,
        "user": user,
        "json_mode": json_mode,
        "logprobs": logprobs,
        "max_tokens": max_tokens,
    }
    if cache_scope is not None:
        request["cache_scope"] = cache_scope
    canonical = json.dumps(request, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    request_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    path = RUNS_DIR / "cache" / request_hash[:2] / f"{request_hash}.json"
    lock = _request_locks.setdefault((asyncio.get_running_loop(), path), asyncio.Lock())

    async with lock:
        cached = path.is_file()
        if cached:
            raw = json.loads(path.read_text(encoding="utf-8"))
        else:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": 0,
                "max_tokens": max_tokens,
            }
            if json_mode:
                payload["response_format"] = {"type": "json_object"}
            if logprobs:
                payload["logprobs"] = True
            if model == MODELS["STRONG"] or (json_mode and model == _ANNOTATION_MODELS["free"]["A"]):
                payload["extra_body"] = {"enable_thinking": False}

            reserved = False
            if not _is_free(model):
                reserved = _reserve_budget(model, request_hash, path, max_tokens)
                if not reserved:
                    cached = True
                    raw = json.loads(path.read_text(encoding="utf-8"))
            if not cached:
                try:
                    raw = await _send(payload)
                except openai.RateLimitError:
                    if reserved:
                        _release_budget(request_hash)
                    raise
                _append_ledger(model, request_hash, raw, cache_scope, reserved=reserved)
                _write_cache(path, raw)
                if reserved and _budget_charge(model, raw.get("usage") or {}) is not None:
                    _release_budget(request_hash)

    choice = (raw.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    token_scores = choice.get("logprobs")
    if isinstance(token_scores, dict):
        token_scores = token_scores.get("content")
    return {
        "text": message.get("content") or "",
        "usage": raw.get("usage") or {},
        "logprobs": token_scores,
        "request_hash": request_hash,
        "cached": cached,
    }


async def run_batch(jobs: list[dict], concurrency: int | None = None) -> list[dict]:
    """Run requests with bounded concurrency and return results in input order."""
    if concurrency is None:
        try:
            concurrency = int(os.environ.get("HAISCOPE_BATCH_CONCURRENCY", "16"))
        except ValueError as error:
            raise ValueError("HAISCOPE_BATCH_CONCURRENCY must be a positive integer") from error
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    limit = asyncio.Semaphore(concurrency)
    client = None

    def get_client() -> openai.AsyncOpenAI:
        nonlocal client
        if client is None:
            client = _new_client()
        return client

    async def run(job: dict) -> dict:
        async with limit:
            return await chat(**job)

    token = _batch_client_factory.set(get_client)
    tasks = [asyncio.create_task(run(job)) for job in jobs]
    try:
        return await asyncio.gather(*tasks)
    except ProjectBudgetError:
        # Let already admitted requests persist their responses and settle their holds.
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    finally:
        _batch_client_factory.reset(token)
        if client is not None:
            await client.close()
