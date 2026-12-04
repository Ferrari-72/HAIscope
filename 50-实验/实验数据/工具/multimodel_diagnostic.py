"""SiliconFlow multimodel diagnostic. Review-gated three-phase execution.

CLI: --run DIR prepare [--refreeze] | status | preflight |
     {sanity,first10,remaining} [--pause ALIAS ...] [--resolved-ip IP]
CNY prices are per million tokens. Reviewed reference FX caps the CNY50 stage /
CNY450 stop at the lower USD-equivalent management limit, not exact USD billing.
Strict policy requires official inclusive thinking/output hard billing bounds.
The explicitly recorded user-requested live operational policy instead reserves
full published context plus visible output, preserves hard-bound confirmation as
FALSE, and makes no provider hard-cost guarantee. Evidence quality is separately
flagged and does not block legal-label observation in that policy.
No retry/recovery command exists. Existing locks require manual investigation,
never deletion by this tool. Refreeze is forbidden after any attempt.
"""
import argparse
import hashlib
import ipaddress
import json
import os
import re
import socket
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


ENDPOINT = 'https://api.siliconflow.cn/v1/chat/completions'
DEFAULT_RUN = Path('F:/HAIscope/50-实验/实验数据/2026-11-09-ToxiCN-SocialTC多模型诊断')
SCOPE = 'toxicsocial-20261109'
TASKS = ('SocialTC', 'ToxiCN')
EXPLICIT = {400, 401, 402, 403, 404, 422}
QUARANTINE = {'submitted', 'unknown'}
PARAMETERS = {'max_tokens', 'temperature', 'top_p', 'seed', 'frequency_penalty',
              'presence_penalty', 'reasoning_effort', 'enable_thinking', 'response_format'}


class CheckFailure(ValueError):
    """Only authored/static messages may escape to the CLI."""


class NetworkFailure(ValueError):
    def __init__(self, metadata):
        self.metadata = metadata
        super().__init__('Network failure; no retry.')


def require(ok, message):
    if not ok:
        raise CheckFailure(message)


def read(path):
    return json.loads(active_path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     allow_nan=False).encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(active_path(path).read_bytes()).hexdigest()


def atomic(path, value):
    path = active_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.multimodel-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def locked(ledger_path):
    path = Path(str(active_path(ledger_path)) + '.lock')
    token = uuid.uuid4().hex
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        raise CheckFailure('Global lock exists; investigate manually, never auto-unlock.') from None
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as f:
            f.write(token)
            f.flush()
            os.fsync(f.fileno())
        yield
    finally:
        if path.exists() and path.read_text(encoding='ascii') == token:
            path.unlink()  # Release only this invocation's own lock, never a stale lock.


def safe_error(exc, status=None, headers=None, key=None):
    cause = exc.reason if isinstance(exc, URLError) else exc
    timeout = isinstance(cause, (TimeoutError, socket.timeout))
    result = {'type': 'http' if isinstance(exc, HTTPError) else 'timeout' if timeout else
              'invalid_json' if isinstance(exc, (json.JSONDecodeError, UnicodeError)) else
              'dns' if isinstance(cause, socket.gaierror) else 'transport',
              'http_status': status if type(status) is int else None, 'timeout': timeout}
    code = getattr(cause, 'errno', None)
    result['errno'] = code if type(code) is int else None
    for name in ('x-request-id', 'request-id', 'x-siliconflow-request-id'):
        value = (headers or {}).get(name)
        if (isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value)
                and (not key or key not in value)):
            result['provider_request_id'] = value
            break
    return result


@contextmanager
def resolved_dns(ip):
    original = socket.getaddrinfo
    if ip:
        ip = str(ipaddress.ip_address(ip))
        def lookup(host, port, *args, **kwargs):
            return original(ip if host in ('api.siliconflow.cn', b'api.siliconflow.cn') else host,
                            port, *args, **kwargs)
        socket.getaddrinfo = lookup
    try:
        yield
    finally:
        socket.getaddrinfo = original


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_json(body, key):
    status = headers = None
    request = Request(ENDPOINT, data=json.dumps(body, ensure_ascii=False).encode('utf-8'),
                      headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json',
                               'Accept': 'application/json'})
    try:
        # No proxy, redirect, SDK retry or changed URL hostname; TLS uses api.siliconflow.cn.
        with build_opener(ProxyHandler({}), NoRedirect()).open(request, timeout=120) as response:
            status, headers = response.status, response.headers
            return json.load(response)
    except HTTPError as exc:
        metadata = safe_error(exc, exc.code, exc.headers, key)
        exc.close()  # Never read/persist error body or exception text.
        raise NetworkFailure(metadata) from None
    except Exception as exc:
        raise NetworkFailure(safe_error(exc, status, headers, key)) from None


def number(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation:
        raise CheckFailure('Invalid monetary value.') from None
    require(result.is_finite() and result >= 0, 'Invalid monetary value.')
    return result


def config(run):
    run = active_path(run)
    c = read(run / 'configuration' / 'frozen-models.json')
    require(c['schema_version'] == 1 and c['endpoint'] == ENDPOINT
            and c.get('provider') == 'siliconflow', 'Invalid schema/provider/endpoint.')
    require(c.get('currency') == 'CNY', 'Rates and reserves must explicitly use CNY.')
    require(0 < number(c['limits']['stage_cny']) <= 50
            and 0 < number(c['limits']['stop_cny']) <= 450, 'Invalid conservative CNY limits.')
    require(Path(c['global_ledger']).is_absolute(), 'Global ledger must be absolute.')
    require(c['secret_file'] == '%LOCALAPPDATA%/HAIscope/secrets/providers.json',
            'Invalid secret_file reference.')
    require(set(c['labels']) == set(TASKS) and len(c['labels']['SocialTC']) == 15
            and len(set(c['labels']['SocialTC'])) == 15
            and all(isinstance(x, str) and x for x in c['labels']['SocialTC'])
            and c['labels']['ToxiCN'] == ['有毒', '无毒'], 'Invalid task labels.')
    models = c['models']
    require(isinstance(models, list) and len(models) == 3, 'Exactly three models required.')
    require(len({m['alias'].casefold() for m in models}) == 3
            and len({m['id'] for m in models}) == 3, 'Duplicate alias/model.')
    for m in models:
        require(re.fullmatch(r'[A-Za-z0-9_-]{1,50}', m['alias']) and isinstance(m['id'], str)
                and m['id'], 'Invalid model identity.')
        p = m['parameters']
        require(isinstance(p, dict) and set(p) <= PARAMETERS and 'max_tokens' in p,
                'Invalid model parameters; model-specific thinking settings are allowed.')
        require(type(m['max_billable_tokens']) is int and type(p['max_tokens']) is int
                and 0 < p['max_tokens'] <= m['max_billable_tokens'], 'Invalid billable token cap.')
        require('response_format' not in p or p['response_format'] == {'type': 'json_object'},
                'Only explicit response_format json_object is supported.')
        require(set(m['rates']) == {'input', 'output', 'cache_read', 'cache_write'}, 'Invalid rates.')
        for rate in m['rates'].values():
            number(rate)
        require(number(m['per_call_reserve_cny']) > 0, 'Reserve must be positive.')
    return _paths.runtime_config(run, c)


def ledger(c):
    value = read(c['global_ledger'])  # Must be provisioned explicitly; never reset or initialize.
    require(value['schema_version'] == 1 and value['scope'] == SCOPE
            and value.get('provider') == 'siliconflow' and value.get('currency') == 'CNY'
            and isinstance(value['entries'], list), 'Invalid global ledger/provider/currency/scope.')
    _paths.validate_ledger_identity(c['global_ledger'], value['entries'])
    for e in value['entries']:
        require(e.get('provider') == 'siliconflow' and e.get('currency') == 'CNY',
                'Entry provider/currency mismatch; legacy must remain separate.')
        require(e['status'] in {'submitted', 'unknown', 'explicit_failed', 'returned'},
                'Invalid ledger status.')
        number(e['reserve_cny'])
        if e.get('cost_cny') is not None:
            number(e['cost_cny'])
    return value


def build_requests(run, c):
    run = active_path(run)
    cases = read(run / 'cases.json')
    require(isinstance(cases, list), 'cases.json must be a list.')
    ids = set()
    for case in cases:
        require(isinstance(case, dict) and {'id', 'task', 'text', 'sampling_type'} <= set(case)
                and not any(k.casefold() in {'refs', 'reference', 'references'} for k in case),
                'Cases need id/task/text/sampling_type; references must stay separate.')
        # Extra provenance/sampling metadata stays local: body is constructed ONLY from text/guide.
        require(isinstance(case['id'], str) and re.fullmatch(r'[A-Za-z0-9_-]{1,80}', case['id'])
                and case['id'].casefold() not in ids, 'Invalid/duplicate case ID.')
        ids.add(case['id'].casefold())
        require(case['task'] in TASKS and isinstance(case['text'], str) and case['text'].strip()
                and case['sampling_type'] in {'sanity', 'random', 'boundary'}, 'Invalid case.')
    result = []
    for task in TASKS:
        guide = (run / 'guides' / (task + '.md')).read_text(encoding='utf-8')
        require(bool(guide.strip()), 'Empty task guide.')
        sanity = [x for x in cases if x['task'] == task and x['sampling_type'] == 'sanity']
        diagnostic = [x for x in cases if x['task'] == task and x['sampling_type'] != 'sanity']
        require(len(sanity) == 3 and len(diagnostic) == 30, 'Need 3 sanity + 30 diagnostic cases per task.')
        instruction = (guide + '\n仅分析本条原文，不访问其他模型、参考答案或外部材料。只返回JSON对象：'
                       '{"label":类别,"target":攻击对象字符串(可为"无"),'
                       '"evidence":[逐字原文片段],"reason":简短依据}。'
                       'label、evidence、reason必填；ToxiCN的target必填。label仅能为：'
                       + json.dumps(c['labels'][task], ensure_ascii=False))
        for index, case in enumerate(sanity + diagnostic):
            phase = 'sanity' if index < 3 else 'first10' if index < 13 else 'remaining'
            for round_no in ([1] if phase == 'sanity' else [1, 2]):
                for m in c['models']:
                    body = dict(m['parameters'], model=m['id'], messages=[
                        {'role': 'system', 'content': instruction},
                        {'role': 'user', 'content': case['text']}])
                    result.append({'id': f"{case['id']}--{m['alias']}--r{round_no}",
                                   'case_id': case['id'], 'task': task, 'text': case['text'],
                                   'alias': m['alias'], 'round': round_no, 'phase': phase, 'body': body})
    return result


def hashes(run):
    run = active_path(run)
    return {p: sha(run / p) for p in ['configuration/frozen-models.json', 'cases.json',
            'guides/SocialTC.md', 'guides/ToxiCN.md', 'requests.json']}


def package(run):
    run = active_path(run)
    c = config(run)
    frozen = read(run / 'frozen.json')
    require(frozen == hashes(run), 'Frozen material hash mismatch; no silent edits allowed.')
    requests = read(run / 'requests.json')
    require(requests == build_requests(run, c), 'Requests do not match frozen source materials.')
    return c, requests


def prepare(run, refreeze=False):
    run = active_path(run)
    c = config(run)
    with locked(c['global_ledger']):
        entries = ledger(c)['entries']
        if (run / 'frozen.json').exists() and not refreeze:
            return {'requests': len(package(run)[1]), 'frozen': True}
        require(not any(e.get('run') == run_identity(run) for e in entries),
                'Cannot prepare/refreeze after any attempt.')
        atomic(run / 'requests.json', build_requests(run, c))
        atomic(run / 'frozen.json', hashes(run))
        return {'requests': 378, 'frozen': True}


def fresh(stamp):
    stamp = datetime.fromisoformat(stamp.replace('Z', '+00:00'))
    require(stamp.tzinfo is not None and timedelta(0) <= datetime.now(timezone.utc) - stamp <= timedelta(days=7),
            'Price/FX confirmation expired/not yet valid (seven days).')


def billing_bound(model):
    if model.get('billing_bound_type') == 'operational_full_context_reserve':
        require(model.get('billing_bounds_confirmed') is False
                and type(model.get('max_billable_tokens')) is int
                and model['max_billable_tokens'] >= model['parameters']['max_tokens']
                and model.get('billing_bounds_source'),
                'Operational reserve must preserve unknown hard-bound status and its source.')
        return model['max_billable_tokens']  # Management reserve, NOT a provider hard guarantee.
    require(model.get('billing_bounds_confirmed') is True
            and isinstance(model.get('billing_bounds_source'), str)
            and model['billing_bounds_source'].strip(), 'Official billing hard-bound review/source required.')
    visible = model['parameters']['max_tokens']
    kind = model.get('billing_bound_type')
    if kind == 'reasoning':
        thinking = model.get('max_reasoning_tokens')
        require(type(thinking) is int and thinking >= 0, 'Official hard reasoning-token bound required.')
        bound = visible + thinking  # max_tokens alone does NOT bound total billed output.
    else:
        context = model.get('max_context_tokens')
        require(kind == 'context' and type(context) is int and context >= visible
                and model.get('billing_context_includes_output_and_thinking_confirmed') is True,
                'Context number alone is not a hard thinking/output bound; explicit official coverage required.')
        bound = context  # Deliberately reserve full context as output, not context minus prompt.
    require(type(model.get('max_billable_tokens')) is int and model['max_billable_tokens'] >= bound,
            'Billable cap must include visible plus thinking/full-context bound.')
    return model['max_billable_tokens']


def reviewed(c):
    operational = c.get('execution_policy') == 'user_requested_live_operational_reserve'
    if operational:
        require(c.get('live_call_authorization') == '真实调用啊，我们要看分歧吧，你能了解我们要做的吗'
                and c.get('hard_cost_guarantee') is False
                and c.get('reasoning_billing_confirmed') is False
                and c.get('public_quote_budgeting_confirmed') is True,
                'Live operational policy must explicitly preserve unresolved hard cost guarantees.')
    flags = ('currency_confirmed', 'reserves_confirmed', 'models_confirmed') if operational else (
        'pricing_confirmed', 'reasoning_billing_confirmed', 'currency_confirmed', 'reserves_confirmed', 'models_confirmed')
    for flag in flags:
        require(c.get(flag) is True, 'Model, pricing, inclusive thinking, currency and reserve review required.')
    require(c.get('provider') == 'siliconflow' and c.get('currency') == 'CNY',
            'SiliconFlow CNY configuration required.')
    fresh(c['pricing_checked_at'])
    fx = c.get('fx') or {}
    require(fx.get('confirmed') is True and number(fx.get('cny_per_usd', 0)) > 0
            and isinstance(fx.get('source'), str) and fx['source'].strip(),
            'Reviewed reference CNY/USD FX and source required; not an exact USD bill.')
    fresh(fx['checked_at'])
    for model in c['models']:
        billing_bound(model)


def reserve(request, model):
    prompt = len(json.dumps(request['body'], ensure_ascii=False).encode('utf-8'))
    rate = max(number(model['rates']['input']), number(model['rates']['cache_write']))
    estimate = (prompt * rate + billing_bound(model) * number(model['rates']['output'])) / 1000000
    return max(number(model['per_call_reserve_cny']), estimate)


def exposure(entry):
    return number(entry['cost_cny'] if entry.get('cost_cny') is not None else entry['reserve_cny'])


def budget(entries, phase, amount, c):
    total = sum((exposure(e) for e in entries), Decimal(0))
    stage = sum((exposure(e) for e in entries
                 if e.get('phase') in {'sanity', 'first10', 'remaining'}), Decimal(0))
    reviewed(c)
    fx = number(c['fx']['cny_per_usd'])
    stop = min(number(c['limits']['stop_cny']), 90 * fx)
    stage_stop = min(number(c['limits']['stage_cny']), 10 * fx)
    require(total < stop and total + amount <= stop and total + amount <= 100 * fx,
            'Conservative CNY stop / reference-FX authorization limit reached.')
    require(stage + amount <= stage_stop, 'Combined sanity+diagnostic CNY stage limit reached.')


def preflight(run):
    run = active_path(run)
    c, requests = package(run)
    reviewed(c)
    with locked(c['global_ledger']):
        entries = ledger(c)['entries']
        models = {m['alias']: m for m in c['models']}
        pending = [r for r in requests if r['phase'] == 'sanity' and not attempted(entries, run, r)]
        amounts = [reserve(r, models[r['alias']]) for r in pending]
        amount = max(amounts, default=Decimal(0)) if c.get('execution_policy') == 'user_requested_live_operational_reserve' else sum(amounts, Decimal(0))
        budget(entries, 'sanity', amount, c)  # Operational mode submits strictly serially; never reserves a parallel batch.
        atomic(run / 'preflight.json', {'frozen_sha256': sha(run / 'frozen.json'),
               'verified_at': datetime.now(timezone.utc).isoformat()})
    return {'preflight': 'verified', 'network': False}


def attempted(entries, run, request):
    run = active_path(run)
    return any(e.get('run') == run_identity(run) and e.get('request_id') == request['id'] for e in entries)


def quarantined(entries, request):
    return any(e['status'] in QUARANTINE and e.get('fingerprint') == digest(request['body']) for e in entries)


def usable(entry, c):
    if entry['status'] != 'returned' or entry.get('usage_valid') is not True:
        return False
    if entry.get('valid') is True:
        return True
    return (c.get('execution_policy') == 'user_requested_live_operational_reserve'
            and bool(entry.get('issues'))
            and set(entry['issues']) <= {'non_verbatim_evidence', 'invalid_evidence',
                                        'invalid_json', 'illegal_label', 'missing_fields', 'refusal'})


def gate(entries, run, requests, phase):
    run = active_path(run)
    required = {'sanity'} if phase == 'first10' else {'sanity', 'first10'}
    c = config(run)
    if c.get('execution_policy') == 'user_requested_live_operational_reserve':
        prior = [r for r in requests if r['phase'] in required]
        if not all(any(e.get('run') == run_identity(run) and e.get('request_id') == r['id']
                       and usable(e, c) for e in entries) for r in prior):
            return False
        # Sanity requires demonstrated service per task/model, not perfect coverage.
        # Empty/refused answers remain failures; diagnostic reports coverage separately.
        sanity = [r for r in requests if r['phase'] == 'sanity']
        for task in TASKS:
            for model in c['models']:
                ids = {r['id'] for r in sanity if r['task'] == task and r['alias'] == model['alias']}
                valid = sum(e.get('request_id') in ids and e.get('run') == run_identity(run)
                            and e.get('status') == 'returned' and e.get('usage_valid') is True
                            and not (set(e.get('issues', [])) - {'non_verbatim_evidence', 'invalid_evidence'})
                            for e in entries)
                if valid < 1:
                    return False
        return True
    return all(any(e.get('run') == run_identity(run) and e.get('request_id') == r['id']
                   and usable(e, c) for e in entries)
               for r in requests if r['phase'] in required)


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k != 'reasoning_content'}
    return [clean(v) for v in value] if isinstance(value, list) else value


def cost(usage, model):
    require(isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0
            for k in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
            and usage['total_tokens'] == usage['prompt_tokens'] + usage['completion_tokens'],
            'Missing/incomplete usage; reserve retained, stopped.')
    # Thinking details are already included in completion_tokens, never added again.
    rate = max(number(model['rates']['input']), number(model['rates']['cache_write']))
    return (usage['prompt_tokens'] * rate + usage['completion_tokens'] * number(model['rates']['output'])) / 1000000


def parse(raw, request, c):
    issues, value = [], None
    if not isinstance(raw, dict):
        return None, ['invalid_response']
    if raw.get('model') != request['body']['model']:
        issues.append('model_mismatch')
    choices = raw.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return None, issues + ['invalid_response']
    choice = choices[0]
    message = choice.get('message') or {}
    if not isinstance(message, dict):
        return None, issues + ['invalid_response']
    if message.get('refusal') or choice.get('finish_reason') == 'content_filter':
        issues.append('refusal')
    if choice.get('finish_reason') == 'length':
        issues.append('truncation')
    elif choice.get('finish_reason') != 'stop':
        issues.append('incomplete')
    try:
        value = json.loads(message.get('content'))
        require(isinstance(value, dict), 'Object required.')
    except (ValueError, TypeError):
        return None, issues + ['invalid_json']
    if value.get('label') not in c['labels'][request['task']]:
        issues.append('illegal_label')
    if (not isinstance(value.get('reason'), str) or not value['reason'].strip()
            or (request['task'] == 'ToxiCN' and
                (not isinstance(value.get('target'), str) or not value['target'].strip()))
            or ('target' in value and not isinstance(value['target'], str))):
        issues.append('missing_fields')
    evidence = value.get('evidence')
    if not isinstance(evidence, list) or not all(isinstance(s, str) and s for s in evidence):
        issues.append('invalid_evidence')
    elif any(s not in request['text'] for s in evidence):
        issues.append('non_verbatim_evidence')
    return value, issues


def secret(c):
    root = os.environ.get('LOCALAPPDATA')
    require(bool(root), 'LOCALAPPDATA is not set.')
    path = Path(root) / c['secret_file'][len('%LOCALAPPDATA%/'):]
    key = read(path)['providers']['siliconflow']['api_key']
    require(isinstance(key, str) and bool(key.strip()), 'Missing SiliconFlow API key.')
    return key


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def sanity(run, paused=(), resolved_ip=None):
    run = active_path(run)
    return execute(run, 'sanity', paused, resolved_ip)


def pair_continuation(run, c, requests):
    run = active_path(run)
    plan = read(run / 'pair-continuation-v1.json')
    require(plan.get('format_version') == 'diagnostic-pair-continuation-1'
            and plan.get('authorization') == '那继续做吧'
            and plan.get('aliases') == ['qwen', 'deepseek']
            and plan.get('frozen_sha256') == sha(run / 'frozen.json')
            and plan.get('hold_sha256') == sha(run / 'execution-hold.json'),
            'Invalid pair continuation authorization or changed hold/frozen package.')
    ids = plan.get('request_ids')
    require(isinstance(ids, list) and len(ids) == len(set(ids)) and len(ids) == 124,
            'Pair continuation must enumerate exactly 124 never-attempted requests.')
    by_id = {r['id']: r for r in requests}
    require(all(rid in by_id and by_id[rid]['phase'] == 'remaining'
                and by_id[rid]['alias'] in plan['aliases'] for rid in ids),
            'Pair continuation cannot include GLM, replacements or other phases.')
    excluded = plan.get('preserved_unresolved')
    require(isinstance(excluded, dict) and len(excluded) == 1
            and set(excluded) == {'SocialTC-1345--deepseek--r2'}
            and not set(excluded).intersection(ids), 'Unknown request must remain excluded.')
    require(plan.get('baseline_ledger_entries') == 191
            and isinstance(plan.get('baseline_entries_digest'), str), 'Invalid continuation baseline.')
    return plan


def continuation_usable(entry):
    return (entry.get('status') == 'returned' and entry.get('usage_valid') is True
            and not (set(entry.get('issues', [])) - {'non_verbatim_evidence', 'invalid_evidence'}))


def execute(run, phase, paused=(), resolved_ip=None, pair_only=False):
    run = active_path(run)
    require(phase in {'sanity', 'first10', 'remaining'}, 'Unknown execution phase.')
    require(pair_only or not (run / 'execution-hold.json').exists(),
            'Execution hold: unresolved deployment parameters; no further submissions.')
    cap = {'sanity': 18, 'first10': 120, 'remaining': 240}[phase]
    c, requests = package(run)
    reviewed(c)
    require(read(run / 'preflight.json')['frozen_sha256'] == sha(run / 'frozen.json'), 'Preflight required/stale.')
    models = {m['alias']: m for m in c['models']}
    require(set(paused) <= set(models), 'Unknown paused alias; replacement is not permitted.')
    plan = pair_continuation(run, c, requests) if pair_only else None
    plan_sha = sha(run / 'pair-continuation-v1.json') if plan else None
    require(not pair_only or (phase == 'remaining' and set(paused) == {'glm'}),
            'Pair continuation only permits remaining with GLM paused.')
    if resolved_ip:
        ipaddress.ip_address(resolved_ip)
    with locked(c['global_ledger']), resolved_dns(resolved_ip):
        state = ledger(c)
        entries = state['entries']
        own = [e for e in entries if e.get('run') == run_identity(run)]
        excluded = plan['preserved_unresolved'] if plan else {}
        if plan:
            n = plan['baseline_ledger_entries']
            require(len(entries) >= n and digest(entries[:n]) == plan['baseline_entries_digest'],
                    'Continuation baseline entries changed; preserve unknown accounting.')
            baseline = entries[:n]
            baseline_own = [e for e in baseline if e.get('run') == run_identity(run)]
            require(len({e['request_id'] for e in baseline_own}) == len(baseline_own),
                    'Duplicate baseline request IDs.')
            baseline_ids = {e['request_id'] for e in baseline_own}
            expected = [r['id'] for r in requests if r['phase'] == 'remaining'
                        and r['alias'] in plan['aliases'] and r['id'] not in baseline_ids]
            require(expected == plan['request_ids'], 'Continuation request set/order changed.')
            by_id = {r['id']: r for r in requests}
            for e in baseline_own:
                original = by_id.get(e['request_id'])
                require(original and e.get('fingerprint') == digest(original['body'])
                        and e.get('model_id') == original['body']['model']
                        and e.get('phase') == original['phase'], 'Baseline request binding mismatch.')
            require(all(e.get('run') == run_identity(run)
                        and e.get('request_id') in plan['request_ids']
                        and e.get('execution_segment') == 'pair-continuation-v1'
                        and e.get('continuation_sha256') == sha(run / 'pair-continuation-v1.json')
                        and e.get('phase') == 'remaining'
                        and e.get('fingerprint') == digest(by_id[e['request_id']]['body'])
                        and e.get('model_id') == by_id[e['request_id']]['body']['model']
                        and continuation_usable(e) for e in entries[n:]),
                    'New continuation failure or binding mismatch: no automatic restart.')
            require(len({e['request_id'] for e in own}) == len(own), 'Duplicate request IDs.')
            for rid, entry_digest in excluded.items():
                matching = [e for e in own if e.get('request_id') == rid]
                require(len(matching) == 1 and digest(matching[0]) == entry_digest
                        and matching[0]['status'] in QUARANTINE,
                        'Preserved unresolved request changed; stop for reconciliation.')
        require(all(usable(e, c) or (e.get('request_id') in excluded
                    and digest(e) == excluded[e['request_id']]) for e in own),
                'Prior run failure/unknown: stopped, no retry.')
        require(all(e.get('frozen_sha256') == sha(run / 'frozen.json') for e in own),
                'Prior attempt frozen package mismatch.')
        if phase != 'sanity':
            require(gate(entries, run, requests, phase), 'Complete valid prior phases required.')
        require(sum(r['phase'] == phase for r in requests) == cap, 'Invalid phase request count.')
        key = None
        for r in requests:
            if (run / 'stop-after-current.json').exists():
                break  # Finish/record a received response; stop BEFORE another POST.
            if plan and r['id'] not in plan['request_ids']:
                continue
            if r['phase'] != phase or r['alias'] in paused or attempted(entries, run, r):
                continue
            if plan:
                require(sha(run / 'pair-continuation-v1.json') == plan_sha
                        and sha(run / 'execution-hold.json') == plan['hold_sha256']
                        and read(run / 'frozen.json') == hashes(run),
                        'Continuation authorization, hold or frozen material changed.')
            require(sum(e.get('run') == run_identity(run) and e.get('phase') == phase
                        for e in entries) < cap, 'Phase call cap reached.')
            require(not quarantined(entries, r), 'Unknown semantic request quarantined, including new aliases.')
            m = models[r['alias']]
            amount = reserve(r, m)
            budget(entries, phase, amount, c)
            if key is None:
                key = secret(c)  # The ONLY credential read, after all offline checks and lock.
            if (run / 'stop-after-current.json').exists():
                break
            entry = {'scope': SCOPE, 'provider': 'siliconflow', 'currency': 'CNY',
                     'run': run_identity(run), 'request_id': r['id'],
                     'fingerprint': digest(r['body']), 'model_id': m['id'], 'phase': phase,
                     'status': 'submitted', 'reserve_cny': str(amount), 'cost_cny': None,
                     'submitted_at_utc': utcnow(), 'returned_at_utc': None, 'failed_at_utc': None,
                     'frozen_sha256': sha(run / 'frozen.json'), 'valid': False, 'usage_valid': False}
            if plan:
                entry['execution_segment'] = 'pair-continuation-v1'
                entry['continuation_sha256'] = sha(run / 'pair-continuation-v1.json')
            entries.append(entry)
            atomic(Path(c['global_ledger']), state)  # Durable reserve + submitted BEFORE POST.
            try:
                raw = http_json(r['body'], key)
            except NetworkFailure as exc:
                entry['status'] = 'explicit_failed' if exc.metadata.get('http_status') in EXPLICIT else 'unknown'
                entry['issues'] = [entry['status']]
                entry['failed_at_utc'] = utcnow()
                if exc.metadata.get('http_status') is not None:
                    entry['returned_at_utc'] = entry['failed_at_utc']
                entry['updated_at_utc'] = entry['failed_at_utc']
                atomic(run / 'errors' / (r['id'] + '.json'), exc.metadata)
                atomic(Path(c['global_ledger']), state)
                raise CheckFailure('Phase HTTP/transport failure; stopped, no retry.') from None
            entry['returned_at_utc'] = utcnow()
            atomic(Path(c['global_ledger']), state)  # Receipt audit; status still quarantined until validated.
            atomic(run / 'raw' / (r['id'] + '.json'), clean(raw))
            usage = raw.get('usage') if isinstance(raw, dict) else None
            atomic(run / 'usage' / (r['id'] + '.json'), usage)
            value, issues = parse(raw, r, c)
            atomic(run / 'parsed' / (r['id'] + '.json'), {'value': value, 'issues': issues})
            try:
                charge = cost(usage, m)
            except CheckFailure:
                entry.update(status='unknown', issues=issues + ['missing_usage'])
            else:
                entry.update(status='returned', cost_cny=str(charge), usage_valid=True)
                if usage['completion_tokens'] > m['max_billable_tokens']:
                    issues.append('billable_cap_exceeded')
                if charge > amount:
                    issues.append('reserve_exceeded')
                if plan:
                    details = usage.get('completion_tokens_details') or {}
                    reasoning = details.get('reasoning_tokens') if isinstance(details, dict) else None
                    if type(reasoning) is not int or reasoning != 0 or usage['completion_tokens'] > m['parameters']['max_tokens']:
                        issues.append('continuation_parameter_anomaly')
                entry.update(issues=issues, valid=not issues)
            entry['updated_at_utc'] = utcnow()
            if entry['status'] != 'returned' or not entry['valid']:
                entry['failed_at_utc'] = entry['updated_at_utc']
            atomic(Path(c['global_ledger']), state)
            require(continuation_usable(entry) if plan else usable(entry, c),
                    'Phase validation/usage failure; stopped.')
    return status(run)


def status(run):
    run = active_path(run)
    c, requests = package(run)
    entries = ledger(c)['entries']
    own = [e for e in entries if e.get('run') == run_identity(run)]
    return {'provider': 'siliconflow', 'currency': 'CNY',
            'attempted': len(own), 'pending_never_attempted': sum(not attempted(entries, run, r) for r in requests),
            'statuses': dict(Counter(e['status'] for e in own)),
            'issues': dict(Counter(i for e in own for i in set(e.get('issues', [])))),
            'global_exposure_cny': str(sum((exposure(e) for e in entries), Decimal(0))),
            'execution_hold': (run / 'execution-hold.json').exists(),
            'first10_allowed': not (run / 'execution-hold.json').exists() and gate(entries, run, requests, 'first10'),
            'remaining_allowed': not (run / 'execution-hold.json').exists() and gate(entries, run, requests, 'remaining')}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=DEFAULT_RUN, help='New run directory only')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare', help='Offline generate 18 sanity + 360 diagnostic requests and freeze hashes')
    p.add_argument('--refreeze', action='store_true', help='Explicit re-freeze, only before ANY attempt')
    sub.add_parser('status', help='Read-only counts and gates; never reads credentials')
    sub.add_parser('preflight', help='Offline manual-review/price-age/budget validation; no HTTP/key read')
    sub.add_parser('continue-pair', help='Explicit manifest-only Qwen/DeepSeek unattempted continuation; no unknown retry')
    for phase, cap in [('sanity', 18), ('first10', 120), ('remaining', 240)]:
        p = sub.add_parser(phase, help=f'At most {cap} requests; prior phases must pass; stop on ANY failure, never retry')
        p.add_argument('--pause', action='append', default=[], metavar='ALIAS', help='Skip this model, no replacement')
        p.add_argument('--resolved-ip', help='Process-local fixed SiliconFlow DNS; URL/TLS hostname unchanged; no proxy')
    args = parser.parse_args()
    try:
        run = active_path(args.run)
        if args.command == 'prepare':
            result = prepare(run, args.refreeze)
        elif args.command == 'continue-pair':
            result = execute(run, 'remaining', ['glm'], pair_only=True)
        elif args.command in {'sanity', 'first10', 'remaining'}:
            result = execute(run, args.command, args.pause, args.resolved_ip)
        else:
            result = globals()[args.command](run)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except CheckFailure as exc:
        parser.exit(2, str(exc) + '\n')
    except Exception:
        parser.exit(2, 'Stopped: invalid local material or I/O failure; inspect locally, never retry automatically.\n')


if __name__ == '__main__':
    main()
