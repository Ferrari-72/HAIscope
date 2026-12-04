import asyncio
from contextlib import redirect_stderr
import hashlib
import io
import json
import os
import subprocess
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import openai
from hai import llm


def response(request, status_code=200):
    if status_code != 200:
        return httpx.Response(status_code, json={"error": {"message": "test error"}})
    return httpx.Response(
        200,
        json={
            "id": "test-completion",
            "object": "chat.completion",
            "created": 1,
            "model": request["model"],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": request["messages"][-1]["content"]},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 2},
            },
            "provider_extension": {"example": True},
        },
    )


class AnnotationProfileTests(unittest.TestCase):
    def inspect_profile(self, profile):
        script = """
import json
from hai import llm

print(json.dumps({
    'models': llm.MODELS,
    'identity': [llm.model_identity(agent) for agent in ('A', 'B')],
    'toxicn': [llm.model_identity(agent, dataset='toxicn') for agent in ('A', 'B')],
    'prices': llm.PRICE_PER_MILLION_CNY,
}))
"""
        env = {**os.environ, "PYTHONPATH": str(Path(llm.__file__).resolve().parents[1])}
        env.pop("HAISCOPE_ANNOTATION_PROFILE", None)
        if profile is not None:
            env["HAISCOPE_ANNOTATION_PROFILE"] = profile
        return subprocess.run(
            [sys.executable, "-X", "utf8", "-B", "-c", script],
            env=env, capture_output=True, encoding="utf-8", timeout=15,
        )

    def test_profiles_identify_models_and_retain_prices(self):
        baseline = {"A": "deepseek-ai/DeepSeek-V4.1-Flash", "B": "zai-org/GLM-5.3-Flash"}
        free = {"A": "Qwen/Qwen3-8B", "B": "THUDM/GLM-4-9B-0414"}
        flash = {"A": "inclusionAI/Ling-flash-2.0", "B": baseline["B"]}
        fixed = {"STRONG": "Qwen/Qwen3.8-27B", "PROXY": "Qwen/Qwen2.5-7B-Instruct"}
        for setting, expected in ((None, baseline), ("free", free), ("flash", flash)):
            with self.subTest(profile=setting):
                process = self.inspect_profile(setting)
                self.assertEqual(process.returncode, 0, process.stderr)
                result = json.loads(process.stdout)
                self.assertEqual(result["models"], {**expected, **fixed})
                self.assertEqual(result["identity"], [
                    {"profile": setting or "baseline", "agent": agent, "model": model}
                    for agent, model in expected.items()
                ])
                self.assertEqual(result["toxicn"], [
                    {"profile": "baseline", "agent": agent, "model": model}
                    for agent, model in baseline.items()
                ])
                self.assertEqual(result["prices"][baseline["A"]], [2.00, 8.00, 0.04])
                self.assertEqual(result["prices"][baseline["B"]], [0.80, 2.80, 0.23])
                self.assertEqual(result["prices"][free["A"]], [0, 0, 0])
                self.assertEqual(result["prices"][free["B"]], [0, 0, 0])
                self.assertEqual(result["prices"][flash["A"]], [1.00, 4.00, None])

    def test_unknown_profile_fails_at_startup(self):
        process = self.inspect_profile("unknown")
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("HAISCOPE_ANNOTATION_PROFILE", process.stderr)


class LedgerProcessTests(unittest.TestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(TemporaryDirectory()))
        self.ledger = self.runs / "ledger.jsonl"

    def start_writer(self, name):
        script = """
import sys
from pathlib import Path
from hai import llm

llm.RUNS_DIR = Path(sys.argv[1])
name = sys.argv[2]
(llm.RUNS_DIR / f"{name}.ready").touch()
for number in range(40):
    llm._append_ledger(llm.MODELS['A'], f"{name}-{number}", {"usage": {"prompt_tokens": number}}, None)
"""
        env = {**os.environ, "PYTHONPATH": str(Path(llm.__file__).resolve().parents[1])}
        process = subprocess.Popen([sys.executable, "-B", "-c", script, str(self.runs), name], env=env)

        def cleanup():
            if process.poll() is None:
                process.kill()
            process.wait()

        self.addCleanup(cleanup)
        return process

    def test_concurrent_append_waits_for_process_lock_and_keeps_all_rows(self):
        original = b'{"request_hash":"existing"}\n'
        self.ledger.write_bytes(original)
        names = ("first", "second", "third")
        with (self.runs / "ledger.lock").open("a+b") as lock:
            lock.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)

            writers = [self.start_writer(name) for name in names]
            deadline = time.monotonic() + 15
            while not all((self.runs / f"{name}.ready").is_file() for name in names):
                self.assertLess(time.monotonic(), deadline, "Child writers did not start")
                time.sleep(0.01)

            with self.assertRaises(subprocess.TimeoutExpired):
                writers[0].wait(timeout=0.5)
            self.assertEqual(self.ledger.read_bytes(), original)

        for writer in writers:
            self.assertEqual(writer.wait(timeout=15), 0)
        written = self.ledger.read_bytes()
        self.assertTrue(written.startswith(original))
        self.assertTrue(written.endswith(b"\n"))
        hashes = [json.loads(line)["request_hash"] for line in written.splitlines()]
        expected = ["existing", *(f"{name}-{number}" for name in names for number in range(40))]
        self.assertCountEqual(hashes, expected)

    def test_failed_append_releases_process_lock(self):
        self.ledger.mkdir()
        with patch.object(llm, "RUNS_DIR", self.runs), self.assertRaises(OSError):
            llm._append_ledger(llm.MODELS["A"], "fails", {}, None)
        self.ledger.rmdir()

        self.assertEqual(self.start_writer("after-error").wait(timeout=15), 0)
        records = [json.loads(line) for line in self.ledger.read_bytes().splitlines()]
        self.assertEqual(len(records), 40)

    def test_paid_reservation_is_atomic_across_processes(self):
        script = """
import asyncio, sys
from pathlib import Path
from hai import llm

llm.RUNS_DIR = Path(sys.argv[1])
name = sys.argv[2]
async def fake_send(payload):
    (llm.RUNS_DIR / f'{name}.network').touch()
    while not (llm.RUNS_DIR / 'finish').exists():
        await asyncio.sleep(0.01)
    return {'choices': [], 'usage': {'prompt_tokens': 1, 'completion_tokens': 1}}
llm._send = fake_send
try:
    asyncio.run(llm.chat('deepseek-ai/DeepSeek-V4.1-Flash', '', name))
except llm.ProjectBudgetError:
    (llm.RUNS_DIR / f'{name}.denied').touch()
"""
        env = {**os.environ, "PYTHONPATH": str(Path(llm.__file__).resolve().parents[1]),
               "HAISCOPE_PROJECT_BUDGET_CNY": "15"}
        processes = []
        try:
            for name in ("first", "second", "third"):
                processes.append(subprocess.Popen([sys.executable, "-B", "-c", script, str(self.runs), name], env=env))
            deadline = time.monotonic() + 20
            while len(list(self.runs.glob("*.denied"))) < 2:
                self.assertLess(time.monotonic(), deadline, "The two competing writers were not denied")
                time.sleep(0.02)
            self.assertEqual(len(list(self.runs.glob("*.network"))), 1)
            self.assertFalse(self.ledger.exists())
            (self.runs / "finish").touch()
            for process in processes:
                self.assertEqual(process.wait(timeout=10), 0)
            self.assertEqual(len(self.ledger.read_text(encoding="utf-8").splitlines()), 1)
            self.assertEqual(json.loads((self.runs / "budget_holds.json").read_text()), {})
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()


class LlmTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.runs = Path(self.enterContext(TemporaryDirectory())) / "runs"
        self.enterContext(patch.object(llm, "RUNS_DIR", self.runs))
        self.enterContext(patch.object(llm, "_read_api_key", return_value="test-key"))
        self.real_openai = openai.AsyncOpenAI
        self.clients = []
        self.set_handler(lambda request: response(json.loads(request.content)))

    def set_handler(self, handler):
        def fake_openai(**kwargs):
            transport = httpx.MockTransport(handler)
            client = self.real_openai(**kwargs, http_client=httpx.AsyncClient(transport=transport))
            self.clients.append(client)
            return client

        self.enterContext(patch.object(llm.openai, "AsyncOpenAI", fake_openai))


    async def test_cache_hit_no_second_call(self):
        calls = []

        def request_handler(request):
            payload = json.loads(request.content)
            calls.append(payload)
            return response(payload)

        self.set_handler(request_handler)
        model = llm.MODELS["A"]
        first = await llm.chat(model, "system", '{"ok":true}')
        second = await llm.chat(model, "system", '{"ok":true}')
        assert len(calls) == 1
        assert calls[0]["temperature"] == 0
        assert calls[0]["response_format"] == {"type": "json_object"}
        assert first["cached"] is False
        assert second == {**first, "cached": True}
        digest = first["request_hash"]
        raw = json.loads((self.runs / "cache" / digest[:2] / f"{digest}.json").read_text(encoding="utf-8"))
        assert raw == response(calls[0]).json()

    async def test_cache_scope_preserves_request_and_isolates_repetitions(self):
        sent_bodies = []

        def request_handler(request):
            sent_bodies.append(request.content)
            return response(json.loads(request.content))

        self.set_handler(request_handler)
        args = (llm.MODELS["A"], "same system", '{"same":true}')
        default = await llm.chat(*args)
        repeat = await llm.chat(*args, cache_scope="rep1")
        retry = await llm.chat(*args, cache_scope="rep1:parse-retry-1")
        retry_again = await llm.chat(*args, cache_scope="rep1:parse-retry-1")

        self.assertEqual(len(sent_bodies), 3)
        self.assertEqual(sent_bodies, [sent_bodies[0]] * 3)
        hashes = {item["request_hash"] for item in (default, repeat, retry)}
        self.assertEqual(len(hashes), 3)
        self.assertTrue(all(not item["cached"] for item in (default, repeat, retry)))
        self.assertEqual(retry_again, {**retry, "cached": True})
        records = (self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        scopes = [json.loads(record).get("cache_scope") for record in records]
        self.assertEqual(scopes, [None, "rep1", "rep1:parse-retry-1"])


    async def test_request_hash_stable(self):
        canonical = (
            '{"json_mode":true,"logprobs":false,"max_tokens":300,'
            '"model":"deepseek-ai/DeepSeek-V4.1-Flash","system":"系统","user":"输入"}'
        )
        expected = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        first = await llm.chat(llm.MODELS["A"], "系统", "输入")
        second = await llm.chat(user="输入", system="系统", model=llm.MODELS["A"], json_mode=True)
        changed = await llm.chat(llm.MODELS["A"], "系统", "输入", max_tokens=301)
        assert first["request_hash"] == second["request_hash"] == expected
        assert changed["request_hash"] != expected


    async def test_retry_on_429(self):
        replies = iter([429, 429, 200])
        delays = []

        def request_handler(request):
            return response(json.loads(request.content), next(replies))

        async def sleep(delay):
            delays.append(delay)

        self.enterContext(patch.object(llm, "_sleep", sleep))
        self.set_handler(request_handler)
        result = await llm.chat(llm.MODELS["A"], "system", "user")
        assert result["text"] == "user"
        assert delays == [1, 2]
        assert len((self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    async def test_proxy_trial_logs_http_status_before_retry(self):
        replies = iter([429, 200])

        async def sleep(_):
            pass

        self.enterContext(patch.object(llm, "_sleep", sleep))
        self.enterContext(patch.object(llm, "trace_proxy_trial", True))
        self.set_handler(lambda request: response(json.loads(request.content), next(replies)))
        output = io.StringIO()
        with redirect_stderr(output):
            await llm.chat(llm.MODELS["PROXY"], "system", "user")
        statuses = [
            json.loads(line) for line in output.getvalue().splitlines()
            if line.startswith('{"event": "oracle_proxy_http"')
        ]
        self.assertEqual([row["status"] for row in statuses], [429, 200])
        self.assertEqual([row["attempt"] for row in statuses], [1, 2])
        self.assertEqual(len((self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()), 1)


    async def test_ledger_appends(self):
        first = await llm.chat(llm.MODELS["A"], "system", "first")
        second = await llm.chat(llm.MODELS["B"], "system", "second")
        await llm.chat(llm.MODELS["B"], "system", "second")
        lines = (self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        records = [json.loads(line) for line in lines]
        assert len(records) == 2
        assert [item["request_hash"] for item in records] == [first["request_hash"], second["request_hash"]]
        assert records[0]["model"] == llm.MODELS["A"]
        assert records[0]["prompt_tokens"] == 10
        assert records[0]["completion_tokens"] == 4
        assert records[0]["cached_tokens"] == 2
        self.assertAlmostEqual(records[0]["cost_cny"], 0.00004808)
        assert records[1]["model"] == llm.MODELS["B"]
        self.assertAlmostEqual(records[1]["cost_cny"], 0.00001806)

    async def test_ling_ledger_charges_normal_input_rate_for_cache_hits(self):
        await llm.chat("inclusionAI/Ling-flash-2.0", "system", "user")

        row = json.loads((self.runs / "ledger.jsonl").read_text(encoding="utf-8"))
        self.assertEqual(row["cached_tokens"], 2)
        self.assertAlmostEqual(row["cost_cny"], 0.000026)

    async def test_budget_refusal_avoids_network_and_keeps_cache_and_free_calls(self):
        model = "deepseek-ai/DeepSeek-V4.1-Flash"
        await llm.chat(model, "", "cached")
        client_count = len(self.clients)
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "0.001"}):
            with self.assertRaisesRegex(RuntimeError, "budget"):
                await llm.chat(model, "", "unfunded")
            self.assertTrue((await llm.chat(model, "", "cached"))["cached"])
            self.assertEqual(len(self.clients), client_count)
            self.assertEqual((await llm.chat(llm.MODELS["PROXY"], "", "free"))["text"], "free")

    async def test_pro_proxy_uses_full_price_and_hard_budget(self):
        model = "Pro/Qwen/Qwen2.5-7B-Instruct"
        free = await llm.chat(llm.MODELS["PROXY"], "", "same")
        paid = await llm.chat(model, "", "same")
        self.assertNotEqual(paid["request_hash"], free["request_hash"])
        rows = [json.loads(row) for row in (self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertAlmostEqual(rows[-1]["cost_cny"], 0.0000049)
        self.assertEqual(rows[-1]["budget_charge_cny"], "0.0000049")
        with (self.runs / "ledger.jsonl").open("a", encoding="utf-8") as ledger:
            ledger.write('{"request_hash":"history","model":"Pro/Qwen/Qwen2.5-7B-Instruct","cost_cny":93.79499022}\n')
        client_count = len(self.clients)
        with self.assertRaisesRegex(llm.ProjectBudgetError, r"93\.79499512 CNY, new upper bound 0\.0229376 CNY, limit 90"):
            await llm.chat(model, "", "unfunded")
        self.assertTrue((await llm.chat(llm.MODELS["PROXY"], "", "same"))["cached"])
        self.assertEqual(len(self.clients), client_count)

    async def test_xing_proxy_is_free_and_http_402_fails_closed(self):
        model = "XingChenAGI/Xing4.1-Preview"
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "0"}):
            await llm.chat(model, "", "qualified")
            self.set_handler(lambda request: response(json.loads(request.content), status_code=402))
            with self.assertRaisesRegex(llm.XingProxyUnavailableError, "HTTP 402"):
                await llm.chat(model, "", "pricing changed")
        rows = [json.loads(row) for row in (self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([(row["model"], row["cost_cny"]) for row in rows], [(model, 0)])
        self.assertFalse((self.runs / "budget_holds.json").exists())

    async def test_budget_history_counts_unpriced_attempts_and_caps_env_override(self):
        self.runs.mkdir()
        ledger = self.runs / "ledger.jsonl"
        ledger.write_text(
            '{"request_hash":"known","model":"deepseek-ai/DeepSeek-V4.1-Flash","cost_cny":75}\n'
            '{"request_hash":"unknown","model":"deepseek-ai/DeepSeek-V4.1-Flash","cost_cny":null}\n',
            encoding="utf-8",
        )
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "90"}):
            with self.assertRaisesRegex(llm.ProjectBudgetError, "85.48576 CNY"):
                await llm.chat(llm.MODELS["A"], "", "denied")
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "91"}):
            with self.assertRaisesRegex(llm.ProjectBudgetError, "between 0 and 90"):
                await llm.chat(llm.MODELS["A"], "", "denied")
        self.assertEqual(self.clients, [])

    async def test_budget_refusal_drains_admitted_batch_requests(self):
        async def request_handler(request):
            await asyncio.sleep(0.01)
            return response(json.loads(request.content))

        self.set_handler(request_handler)
        first = {"model": "deepseek-ai/DeepSeek-V4.1-Flash", "system": "", "user": "first"}
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "15"}):
            with self.assertRaises(llm.ProjectBudgetError):
                await llm.run_batch([first, {**first, "user": "second"}], concurrency=2)
            self.assertTrue((await llm.chat(**first))["cached"])
        self.assertEqual(json.loads((self.runs / "budget_holds.json").read_text()), {})

    async def test_paid_ambiguous_failure_keeps_hold_and_cannot_resend(self):
        attempts = []

        def request_handler(request):
            attempts.append(request)
            raise httpx.ReadTimeout("test timeout", request=request)

        self.set_handler(request_handler)
        model = "deepseek-ai/DeepSeek-V4.1-Flash"
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "15"}):
            with self.assertRaises(openai.APITimeoutError):
                await llm.chat(model, "", "ambiguous")
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                await llm.chat(model, "", "ambiguous")
            with self.assertRaisesRegex(RuntimeError, "budget"):
                await llm.chat(model, "", "another")
        self.assertEqual(len(attempts), 1)

    async def test_paid_missing_usage_keeps_hold_but_cache_stays_readable(self):
        def request_handler(request):
            body = response(json.loads(request.content)).json()
            del body["usage"]
            return httpx.Response(200, json=body)

        self.set_handler(request_handler)
        model = "deepseek-ai/DeepSeek-V4.1-Flash"
        with patch.dict(os.environ, {"HAISCOPE_PROJECT_BUDGET_CNY": "15"}):
            self.assertEqual((await llm.chat(model, "", "missing usage"))["usage"], {})
            self.assertTrue((await llm.chat(model, "", "missing usage"))["cached"])
            with self.assertRaisesRegex(RuntimeError, "budget"):
                await llm.chat(model, "", "another")

    async def test_paid_server_error_is_not_retried(self):
        attempts = []

        def request_handler(request):
            attempts.append(request)
            return response({}, 503)

        async def unexpected_sleep(delay):
            self.fail(f"A potentially billable request was retried after {delay} seconds")

        self.set_handler(request_handler)
        with patch.object(llm, "_sleep", unexpected_sleep), self.assertRaises(openai.InternalServerError):
            await llm.chat(llm.MODELS["A"], "", "ambiguous error")
        self.assertEqual(len(attempts), 1)
        self.assertEqual(len(json.loads((self.runs / "budget_holds.json").read_text())), 1)

    async def test_content_rejection_is_cached_and_returned_as_empty_completion(self):
        blocked = {"code": 20021, "message": "Content rejected", "data": {"id": "test-rejection"}}
        blocked_bodies = []

        def request_handler(request):
            payload = json.loads(request.content)
            if payload["messages"][-1]["content"] == "blocked":
                blocked_bodies.append(request.content)
                return httpx.Response(451, json=blocked)
            return response(payload)

        self.set_handler(request_handler)
        base = {"model": llm.MODELS["A"], "system": "system", "user": "blocked", "cache_scope": "rep0"}
        [first, regular] = await llm.run_batch([base, {**base, "user": "allowed"}])
        cached = await llm.chat(**base)
        retry = await llm.chat(**{**base, "cache_scope": "rep0:parse-retry-1"})

        self.assertEqual(regular["text"], "allowed")
        self.assertEqual(len(blocked_bodies), 2)
        self.assertEqual(blocked_bodies[0], blocked_bodies[1])
        self.assertNotEqual(first["request_hash"], retry["request_hash"])
        self.assertEqual(cached, {**first, "cached": True})
        lines = (self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(lines), 3)
        ledger = {row["request_hash"]: row for row in map(json.loads, lines)}
        for result, scope in ((first, "rep0"), (retry, "rep0:parse-retry-1")):
            self.assertEqual((result["text"], result["usage"], result["logprobs"]), ("", {}, None))
            self.assertFalse(result["cached"])
            digest = result["request_hash"]
            path = self.runs / "cache" / digest[:2] / f"{digest}.json"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"http_status": 451, "body": blocked})
            row = ledger[digest]
            self.assertEqual(row["cache_scope"], scope)
            self.assertEqual(row["http_status"], 451)
            self.assertEqual(row["provider_code"], 20021)
            self.assertIs(row["usage_reported"], False)
            self.assertIsNone(row["cost_cny"])

    async def test_unrelated_api_errors_still_propagate(self):
        for status, code in ((451, 20022), (400, 20021)):
            with self.subTest(status=status, code=code):
                self.set_handler(lambda request: httpx.Response(status, json={"code": code}))
                with self.assertRaises(openai.APIStatusError) as error:
                    await llm.chat(llm.MODELS["A"], "system", str(status))
                self.assertEqual(error.exception.status_code, status)
        self.assertFalse((self.runs / "ledger.jsonl").exists())
        self.assertFalse((self.runs / "cache").exists())


    async def test_batch_order(self):
        finished = []

        async def request_handler(request):
            payload = json.loads(request.content)
            user = payload["messages"][-1]["content"]
            if user == "first":
                await asyncio.sleep(0.02)
            finished.append(user)
            return response(payload)

        self.set_handler(request_handler)
        jobs = [{"model": llm.MODELS["A"], "system": "system", "user": user} for user in ("first", "second")]
        results = await llm.run_batch(jobs, concurrency=2)
        assert finished == ["second", "first"]
        assert [result["text"] for result in results] == ["first", "second"]

    async def test_batch_concurrency_default_environment_and_explicit_override(self):
        async def assert_limit(expected, environment, **kwargs):
            peak = active = 0

            async def fake_chat(**job):
                nonlocal peak, active
                active += 1
                peak = max(peak, active)
                await asyncio.sleep(0)
                active -= 1
                return job

            jobs = [{"user": str(index)} for index in range(70)]
            with patch.dict(os.environ, environment, clear=True), patch.object(llm, "chat", fake_chat):
                self.assertEqual(await llm.run_batch(jobs, **kwargs), jobs)
            self.assertEqual(peak, expected)

        await assert_limit(16, {})
        for value in (8, 16, 32, 64):
            await assert_limit(value, {"HAISCOPE_BATCH_CONCURRENCY": str(value)})
        await assert_limit(16, {"HAISCOPE_BATCH_CONCURRENCY": "8"}, concurrency=16)

    async def test_batch_shares_one_client_and_closes_it(self):
        jobs = [{"model": llm.MODELS["PROXY"], "system": "system", "user": str(i)} for i in range(20)]

        results = await llm.run_batch(jobs)

        self.assertEqual(len(results), len(jobs))
        self.assertEqual(len(self.clients), 1)
        self.assertTrue(self.clients[0].is_closed())
        with patch.object(llm, "_read_api_key", side_effect=AssertionError("cache must work without a key")):
            cached = await llm.run_batch(jobs)
        self.assertTrue(all(result["cached"] for result in cached))

    async def test_batch_drains_requests_before_closing_client_after_error(self):
        started = asyncio.Event()
        in_flight = []

        async def request_handler(request):
            payload = json.loads(request.content)
            if payload["messages"][-1]["content"] == "slow":
                started.set()
                try:
                    await asyncio.Future()
                finally:
                    in_flight.append(self.clients[0].is_closed())
            await started.wait()
            return response(payload, 400)

        self.set_handler(request_handler)
        jobs = [{"model": llm.MODELS["A"], "system": "system", "user": user} for user in ("slow", "error")]

        with self.assertRaises(openai.BadRequestError):
            await llm.run_batch(jobs, concurrency=2)

        self.assertEqual(in_flight, [False])
        self.assertEqual(len(self.clients), 1)
        self.assertTrue(self.clients[0].is_closed())


    async def test_free_a_json_disables_thinking_with_unsupported_parameter_fallback(self):
        payloads = []

        def request_handler(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            if "enable_thinking" in payload:
                return httpx.Response(400, json={"error": {"message": "Unsupported enable_thinking"}})
            return response(payload)

        self.set_handler(request_handler)
        model = "Qwen/Qwen3-8B"
        with self.assertWarnsRegex(RuntimeWarning, "enable_thinking"):
            result = await llm.chat(model, "system", '{"ok":true}')
        await llm.chat(model, "system", "plain", json_mode=False)
        self.assertEqual(result["text"], '{"ok":true}')
        self.assertEqual(payloads[0], {**payloads[1], "enable_thinking": False})
        self.assertNotIn("enable_thinking", payloads[2])

    async def test_strong_retries_without_unsupported_thinking_parameter(self):
        payloads = []

        def request_handler(request):
            payload = json.loads(request.content)
            payloads.append(payload)
            if "enable_thinking" in payload:
                return httpx.Response(
                    400,
                    json={"error": {"message": "Unsupported parameter: enable_thinking"}},
                )
            return response(payload)

        self.set_handler(request_handler)
        with self.assertWarnsRegex(RuntimeWarning, "enable_thinking"):
            result = await llm.chat(llm.MODELS["STRONG"], "system", "user")
        assert result["text"] == "user"
        assert payloads[0]["enable_thinking"] is False
        assert "enable_thinking" not in payloads[1]


    async def test_batch_deduplicates_concurrent_identical_requests(self):
        calls = []

        async def request_handler(request):
            payload = json.loads(request.content)
            calls.append(payload)
            await asyncio.sleep(0.01)
            return response(payload)

        self.set_handler(request_handler)
        job = {"model": llm.MODELS["A"], "system": "system", "user": "user"}
        result = await llm.run_batch([job, job], concurrency=2)
        assert len(calls) == 1
        assert [item["cached"] for item in result] == [False, True]
        assert len((self.runs / "ledger.jsonl").read_text(encoding="utf-8").splitlines()) == 1
