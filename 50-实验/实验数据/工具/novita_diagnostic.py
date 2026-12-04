"""Fail-closed Novita diagnostic; stdlib only, no retries or implicit key files."""
import argparse
import hashlib
import json
import ipaddress
import socket
import os
import re
import tempfile
import uuid
from contextlib import contextmanager
from decimal import Decimal
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.error import HTTPError, URLError

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity



class CheckFailure(ValueError):
    """Only static, authored validation messages may be displayed."""


class NetworkFailure(ValueError):
    def __init__(self, metadata):
        self.metadata = metadata
        super().__init__('Network request failed; no retry.')


def safe_error(exc, status=None, headers=None, key=None):
    cause = exc.reason if isinstance(exc, URLError) else exc
    timed_out = isinstance(cause, (TimeoutError, socket.timeout))
    kind = ('http' if isinstance(exc, HTTPError) else 'timeout' if timed_out else
            'invalid_json' if isinstance(exc, (json.JSONDecodeError, UnicodeError)) else
            'dns' if isinstance(cause, socket.gaierror) else 'transport')
    code = getattr(cause, 'errno', None)
    result = {'type': kind, 'http_status': status if type(status) is int else None,
              'errno': code if type(code) is int else None, 'timeout': timed_out}
    if headers is not None:
        for name in ('x-request-id', 'request-id', 'x-novita-request-id'):
            value = headers.get(name)
            if (isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.:-]{1,128}', value)
                    and (not key or key not in value)):
                result['provider_request_id'] = value
                break
    return result


def save_error(run, ident, failure):
    run = active_path(run)
    directory = run / 'errors'
    directory.mkdir(exist_ok=True)
    atomic(directory / (ident + '.json'), failure.metadata)

ENDPOINT = 'https://api.novita.ai/openai/v1'
LOCK = Path(__file__).with_name('diagnostic-api.lock')
TASKS = ('SocialTC', 'DisPA', 'ImageCI')


def require(ok, message):
    if not ok:
        raise CheckFailure(message)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def atomic(path, value):
    fd, name = tempfile.mkstemp(prefix='.diagnostic-', dir=path.parent)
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
def locked():
    token = uuid.uuid4().hex
    fd = os.open(LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, 'w', encoding='ascii') as f:
            f.write(token)
            f.flush()
            os.fsync(f.fileno())
        yield
    finally:
        if LOCK.exists() and LOCK.read_text(encoding='ascii') == token:
            LOCK.unlink()


@contextmanager
def resolved_dns(ip):
    original = socket.getaddrinfo
    if ip:
        ip = str(ipaddress.ip_address(ip))
        def lookup(host, port, *args, **kwargs):
            return original(ip if host == 'api.novita.ai' else host, port, *args, **kwargs)
        socket.getaddrinfo = lookup
    try:
        yield
    finally:
        socket.getaddrinfo = original


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def http_json(url, body=None, key=None):
    headers = {'Accept': 'application/json', 'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8')
    # urllib does not retry; redirects are disabled to avoid credential forwarding.
    status = response_headers = None
    try:
        with build_opener(NoRedirect()).open(Request(url, data=data, headers=headers), timeout=120) as r:
            status, response_headers = r.status, r.headers
            return json.load(r)
    except HTTPError as exc:
        metadata = safe_error(exc, exc.code, exc.headers, key)
        exc.close()  # Never read or persist the provider error body.
        raise NetworkFailure(metadata) from None
    except Exception as exc:
        raise NetworkFailure(safe_error(exc, status, response_headers, key)) from None


def load_package(run):
    run = active_path(run)
    m = read(run / 'manifest.json')
    package = (run / 'requests.json').read_bytes()
    require(hashlib.sha256(package).hexdigest() == m['requests_sha256'], 'Request hash mismatch.')
    require(m['endpoint'] == ENDPOINT and isinstance(m['model'], str) and m['model'], 'Invalid endpoint/model.')
    for field, expected in [('budget_usd', '1'), ('request_reserve_usd', '.05'),
                            ('input_usd_per_million', '.6'), ('output_usd_per_million', '3.6')]:
        require(Decimal(str(m[field])) == Decimal(expected), 'Unexpected budget/price configuration.')
    require(isinstance(m['labels']['SocialTC'], list) and m['labels']['SocialTC'], 'Missing SocialTC labels.')
    requests = json.loads(package)
    require(isinstance(requests, list) and len(requests) == 30, 'Require exactly 30 requests.')
    ids = set()
    for r in requests:
        ident, body = r['id'], r['body']
        require(isinstance(ident, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,100}', ident)
                and ident.casefold() not in ids, 'Invalid/duplicate request ID.')
        ids.add(ident.casefold())
        require(r['task'] in TASKS and type(r['source_index']) is int, 'Invalid task/index.')
        require(body['model'] == m['model'] and type(body['max_tokens']) is int
                and 0 < body['max_tokens'] <= 4096 and not body.get('stream')
                and body.get('n', 1) == 1 and isinstance(body.get('messages'), list)
                and body['messages'], 'Invalid request body.')
    require(all(sum(r['task'] == t for r in requests) == 10 for t in TASKS), 'Require 10 per task.')
    return m, requests


def verify_model(model, m):
    require(model['id'] == m['model'], 'Live model mismatch.')
    modalities = model.get('input_modalities', model.get('architecture', {}).get('input_modalities', []))
    features = model.get('features', [])
    require('image' in modalities or 'vision' in features or model.get('supports_vision') is True,
            'Live image support not explicitly confirmed.')
    for live, expected in [('prompt', 'input_usd_per_million'), ('completion', 'output_usd_per_million')]:
        require(Decimal(str(model['pricing'][live]['price_per_m_decimal'])) == Decimal(str(m[expected])),
                'Live price mismatch.')


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items() if k != 'reasoning_content'}
    return [clean(v) for v in value] if isinstance(value, list) else value


def sanitized(raw):
    result = {k: clean(raw[k]) for k in ('id', 'object', 'created', 'model', 'usage') if k in raw}
    result['choices'] = [{'index': c.get('index'), 'finish_reason': c.get('finish_reason'),
                          'message': {'role': c.get('message', {}).get('role'),
                                      'content': c.get('message', {}).get('content')}}
                         for c in raw.get('choices', [])]
    return result


def cost(raw, m):
    u = raw.get('usage') or {}
    require(all(type(u.get(k)) is int and u[k] >= 0 for k in
                ('prompt_tokens', 'completion_tokens', 'total_tokens'))
            and u['total_tokens'] == u['prompt_tokens'] + u['completion_tokens'],
            'Missing/incomplete usage; reservation retained; stopped.')
    return (Decimal(u['prompt_tokens']) * Decimal(str(m['input_usd_per_million']))
            + Decimal(u['completion_tokens']) * Decimal(str(m['output_usd_per_million']))) / 1000000


def validate(raw, request, m):
    require(raw.get('model') == m['model'], 'Returned model mismatch.')
    choices = raw.get('choices', [])
    require(len(choices) == 1 and choices[0].get('finish_reason') == 'stop', 'Incomplete/invalid response.')
    value = json.loads(choices[0]['message']['content'])
    require(isinstance(value, dict), 'Output must be a JSON object.')
    task = request['task']
    if task in ('SocialTC', 'DisPA'):
        require(value.get('label') in (m['labels']['SocialTC'] if task == 'SocialTC' else ['有', '无']),
                'Invalid label.')
    else:
        require(all(isinstance(value.get(k), list) and value[k]
                    and all(isinstance(x, str) and x.strip() for x in value[k])
                    for k in ('一级分类', '二级分类', '话术分析')), 'Invalid ImageCI structure.')
    return value


def reserve(body, m):
    def text_only(value):
        if isinstance(value, dict) and value.get('type') in ('image_url', 'input_image'):
            return 'x' * 50000  # Per-image conservative token assumption; never tokenize base64.
        if isinstance(value, dict):
            return {k: text_only(v) for k, v in value.items()}
        return [text_only(v) for v in value] if isinstance(value, list) else value
    tokens = len(json.dumps(text_only(body), ensure_ascii=False).encode('utf-8'))
    estimated = (Decimal(tokens) * Decimal(str(m['input_usd_per_million']))
                 + Decimal(body['max_tokens']) * Decimal(str(m['output_usd_per_million']))) / 1000000
    return max(Decimal(str(m['request_reserve_usd'])), estimated)


def execute(run, command, phase='sanity', key=None, selected=None, resolved_ip=None):
    run = active_path(run)
    if command == 'validate':
        # Strictly offline/read-only: no lock creation, DNS override, reconciliation or writes.
        m, requests = load_package(run)
        ledger = read(run / 'ledger.json')
        require(ledger.get('manifest_sha256') == hashlib.sha256((run / 'manifest.json').read_bytes()).hexdigest(),
                'Manifest changed since first use.')
        require(ledger.get('preflight') == 'verified', 'Preflight unverified/unknown; do not retry.')
        verify_model(read(run / 'live-model.json'), m)
        attempts = ledger['attempts']
        require(set(attempts).issubset({r['id'] for r in requests}), 'Unknown ledger ID.')
        unknown = returned = 0
        for r in requests:
            path = run / 'responses' / (r['id'] + '.json')
            require(not path.exists() or r['id'] in attempts, 'Response without attempt record.')
            if r['id'] in attempts:
                if not path.exists():
                    unknown += 1
                    print(f"{r['id']}: attempted_unknown, no response; NEVER RESEND.")
                else:
                    raw = read(path)
                    cost(raw, m)
                    validate(raw, r, m)
                    returned += 1
        print(f'Offline validation: returned_valid={returned}, attempted_unknown={unknown}, planned={len(requests)}.')
        require(not unknown, 'Unknown attempted request; never resend.')
        return
    with locked(), resolved_dns(resolved_ip):
        m, requests = load_package(run)
        ledger_path = run / 'ledger.json'
        ledger = read(ledger_path) if ledger_path.exists() else {'attempts': {}}
        fingerprint = hashlib.sha256((run / 'manifest.json').read_bytes()).hexdigest()
        require(ledger.get('manifest_sha256', fingerprint) == fingerprint, 'Manifest changed since first use.')
        ledger['manifest_sha256'] = fingerprint
        if command == 'preflight' and ledger.get('preflight') is None:
            ledger['preflight'] = 'attempted_unknown'
            ledger['preflight_provenance'] = {'endpoint': ENDPOINT + '/models', 'resolved_ip': resolved_ip,
                                              'tls_hostname': 'api.novita.ai', 'requests_sha256': m['requests_sha256'],
                                              'attempted_at_utc': datetime.now(timezone.utc).isoformat()}
            atomic(ledger_path, ledger)
            try:
                models = http_json(ENDPOINT + '/models')['data']
            except NetworkFailure as failure:
                save_error(run, 'preflight', failure)
                raise
            matches = [x for x in models if x.get('id') == m['model']]
            require(len(matches) == 1, 'Fixed model not found uniquely.')
            atomic(run / 'live-model.json', matches[0])
            verify_model(matches[0], m)
            ledger['preflight'] = 'verified'
            atomic(ledger_path, ledger)
        require(ledger.get('preflight') == 'verified', 'Preflight unverified/unknown; do not retry.')
        verify_model(read(run / 'live-model.json'), m)
        if command == 'preflight':
            return
        responses = run / 'responses'
        require(responses.is_dir(), 'Missing responses directory.')
        attempts = ledger['attempts']
        require(set(attempts).issubset({r['id'] for r in requests}), 'Unknown ledger ID.')
        for r in requests:
            path = responses / (r['id'] + '.json')
            require(not path.exists() or r['id'] in attempts, 'Response without attempt record.')
            if r['id'] in attempts:
                require(path.exists(), 'Unknown attempted request; never resend.')
                raw = read(path)
                attempts[r['id']].update(status='returned', cost_usd=str(cost(raw, m)), reserve_usd='0')
                atomic(ledger_path, ledger)
                validate(raw, r, m)
        sanity = [next(r for r in requests if r['task'] == t) for t in TASKS]
        if phase == 'full':
            require(all((responses / (r['id'] + '.json')).exists() for r in sanity), 'Sanity gate: need 3 valid returns.')
        require(not selected or phase == 'full', '--id requires full phase.')
        require(not selected or set(selected).issubset({r['id'] for r in requests}), 'Unknown selected ID.')
        pending = sanity if phase == 'sanity' else requests
        for r in pending:
            if (responses / (r['id'] + '.json')).exists() or (selected and r['id'] not in selected):
                continue
            require(key, 'Provide --key-file or NOVITA_API_KEY.')
            # Recheck the immutable package immediately before every potential send.
            load_package(run)
            require(hashlib.sha256((run / 'manifest.json').read_bytes()).hexdigest() == fingerprint, 'Manifest changed.')
            amount = reserve(r['body'], m)
            spent = sum((Decimal(a.get('cost_usd', '0')) + Decimal(a.get('reserve_usd', '0'))
                         for a in attempts.values()), Decimal(0))
            require(spent + amount <= Decimal(str(m['budget_usd'])), 'Insufficient budget; no send.')
            attempts[r['id']] = {'status': 'attempted_unknown', 'reserve_usd': str(amount),
                                 'attempted_at_utc': datetime.now(timezone.utc).isoformat()}
            atomic(ledger_path, ledger)
            try:
                raw = sanitized(http_json(ENDPOINT + '/chat/completions', r['body'], key))
            except NetworkFailure as failure:
                save_error(run, r['id'], failure)
                raise
            atomic(responses / (r['id'] + '.json'), raw)
            attempts[r['id']].update(status='returned', cost_usd=str(cost(raw, m)), reserve_usd='0')
            atomic(ledger_path, ledger)
            print(f"{r['id']} saved; batch_known_usd={spent + cost(raw, m):.8f}", flush=True)
            validate(raw, r, m)
            require(cost(raw, m) <= amount, 'Actual usage exceeds reservation; stopped.')
            require(spent + cost(raw, m) <= Decimal(str(m['budget_usd'])), 'Actual usage exceeds budget; stopped.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['preflight', 'run', 'validate'])
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--phase', choices=['sanity', 'full'], default='sanity')
    parser.add_argument('--key-file', type=Path)
    parser.add_argument('--id', action='append', dest='selected')
    parser.add_argument('--resolved-ip', type=lambda s: str(ipaddress.ip_address(s)))
    args = parser.parse_args()
    try:
        key = None
        if args.command == 'run':
            key = args.key_file.read_text(encoding='utf-8-sig').strip() if args.key_file else os.environ.get('NOVITA_API_KEY', '').strip()
        execute(active_path(args.run), args.command, args.phase, key, args.selected, args.resolved_ip)
        print('Completed safely; inspect this run ledger and saved responses.')
    except NetworkFailure as exc:
        print('STOP: ' + json.dumps(exc.metadata, ensure_ascii=True) + '; no retry; unknown attempt retained.')
        return 1
    except CheckFailure as exc:
        print('STOP: ' + str(exc))  # Only authored static messages, never provider/JSON exception text.
        return 1
    except FileExistsError:
        print('STOP: global lock exists; not removed; no send.')
        return 1
    except Exception:
        print('STOP: local format/I/O/validation failure; no automatic retry. Inspect local ledger.')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
