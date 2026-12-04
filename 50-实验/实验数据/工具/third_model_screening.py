"""Independent third-family screening. prepare/report offline; explicit run commands only POST.
Requires separately verified model configuration; never modifies original frozen models/GLM hold.
Six sanity requests must pass before sixty single-round formal requests. No retries.
"""
import argparse
import copy
import importlib.util
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

# Central migration adapter; frozen records retain their original identity.
import importlib.util as _path_import
_path_spec = _path_import.spec_from_file_location('experiment_paths', Path(__file__).with_name('experiment_paths.py'))
_paths = _path_import.module_from_spec(_path_spec)
_path_spec.loader.exec_module(_paths)
active_path = _paths.active_path
physical_path = _paths.physical_path
run_identity = _paths.run_identity


_spec = importlib.util.spec_from_file_location('third_adaptive', Path(__file__).with_name('adaptive_disagreement_experiment.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)
r = a.r
SEGMENT = 'third-model-screen-v1'
QUOTE = '所以还是不能用GLM是吗，那换另外一个第三个模型？把所有题目测一次？'
BASELINE_COUNT = 326
EXPECTED_STATUSES = {'returned': 324, 'submitted': 1, 'unknown': 1}


def out(run):
    run = active_path(run)
    return run / SEGMENT


def model_config(value, c):
    r.require(value.get('schema_version') == 1 and value.get('verified') is True
              and value.get('provider') == 'siliconflow' and value.get('currency') == 'CNY'
              and value.get('authorization') == QUOTE
              and value.get('source') and value.get('family'), 'Verified model configuration/authorization required.')
    r.fresh(value['checked_at'])
    m = value['model']
    r.require(re.fullmatch(r'[A-Za-z0-9_-]{1,50}', m['alias'])
              and m['alias'].casefold() not in {x['alias'].casefold() for x in c['models']}
              and isinstance(m['id'], str) and m['id'] not in {x['id'] for x in c['models']}
              and value['family'].casefold() not in {'qwen', 'deepseek', 'glm'}, 'Independent alias/model/family required.')
    p = m['parameters']
    r.require(isinstance(p, dict) and set(p) <= r.PARAMETERS and type(p.get('max_tokens')) is int
              and p['max_tokens'] == 2048 and set(m['rates']) == {'input', 'output', 'cache_read', 'cache_write'},
              'Verified parameters must explicitly cap output at 2048; complete rates required.')
    r.require('response_format' not in p or p['response_format'] == {'type': 'json_object'}, 'Unsupported response format.')
    for rate in m['rates'].values():
        r.number(rate)
    r.require(r.number(m['per_call_reserve_cny']) > 0, 'Positive operational reserve required.')
    r.billing_bound(m)
    policy = value.get('reasoning_details_policy')
    contract = value.get('thinking_contract')
    required = value.get('reasoning_details_required')
    r.require(contract in {'non_reasoning', 'explicit_disable_supported'}
              and value.get('thinking_contract_source') and type(required) is bool,
              'Verified thinking contract/source and explicit details requirement required.')
    r.require((required and policy == 'explicit_zero') or
              (not required and contract == 'non_reasoning' and policy == 'allow_missing_non_reasoning'),
              'Reasoning details policy does not match verified contract.')
    if contract == 'non_reasoning':
        r.require('enable_thinking' not in p and 'reasoning_effort' not in p,
                  'Non-reasoning model must not inherit unsupported thinking parameters.')
    else:
        r.require(p.get('enable_thinking') is False, 'Verified explicit disable must be requested.')
    r.require(policy in {'explicit_zero', 'allow_missing_non_reasoning'}, 'Explicit reasoning usage policy required.')
    if policy == 'allow_missing_non_reasoning':
        r.require(value.get('missing_reasoning_contract_confirmed') is True
                  and value.get('missing_reasoning_contract_source'), 'Official missing-reasoning contract confirmation required.')
    return m


def original_sources(run, requests):
    run = active_path(run)
    sources = {q['id']: (q, run) for q in requests}
    # Prior intentional R3s remain isolated, but must be bound to their original prepared list.
    previous = run / 'all-model-repeat-v1'
    if (previous / 'manifest.json').exists():
        old = r.read(previous / 'manifest.json')
        r.require(r.read(previous / 'seal.json') == {'manifest_sha256': r.sha(previous / 'manifest.json'),
                                                  'requests_sha256': r.sha(previous / 'requests.json')}, 'Prior repeat segment seal changed.')
        r.require(r.read(previous / 'requests.json') == [j['request'] for j in old['jobs']], 'Prior repeat requests changed.')
        for job in old['jobs']:
            # Segment R2 intentionally supersedes the same original ID only if present in prior jobs.
            sources[job['request']['id']] = (job['request'], previous)
    return sources


def make_manifest(run, c, requests, baseline, verified):
    run = active_path(run)
    m = model_config(verified, c)
    r.require(len(baseline) == BASELINE_COUNT and Counter(e['status'] for e in baseline)
              == Counter(EXPECTED_STATUSES), f'Expected {BASELINE_COUNT}-entry baseline.')
    r.require(len({e['request_id'] for e in baseline}) == len(baseline), 'Duplicate baseline request IDs.')
    sources = original_sources(run, requests)
    frozen = r.sha(run / 'frozen.json')
    pins = {}
    unresolved = {}
    for e in baseline:
        q, folder = sources.get(e['request_id'], (None, None))
        a.binding(e, q, run, frozen)
        if e['status'] in r.QUARANTINE:
            unresolved[e['request_id']] = r.digest(e)
        elif e['status'] == 'returned':
            for kind in ('raw', 'usage', 'parsed'):
                path = folder / kind / (e['request_id'] + '.json')
                pins[str(path.relative_to(run)).replace('\\', '/')] = r.sha(path)
    r.require({e['request_id']: e['status'] for e in baseline if e['status'] in r.QUARANTINE} == a.UNRESOLVED,
              'Historical quarantine identities changed.')
    # Messages are copied verbatim from original Qwen R1, never reconstructed with references.
    jobs = []
    for q in requests:
        if q['alias'] != 'qwen' or q['round'] != 1:
            continue
        body = dict(copy.deepcopy(m['parameters']), model=m['id'], messages=copy.deepcopy(q['body']['messages']))
        new = dict(copy.deepcopy(q), id=f'{q["case_id"]}--{m["alias"]}--r1', alias=m['alias'],
                   phase='sanity' if q['phase'] == 'sanity' else 'remaining', body=body)
        r.require(not r.attempted(baseline, run, new) and not r.quarantined(baseline, new), 'Attempted/quarantined new model request.')
        jobs.append({'request': new, 'source_request_id': q['id'], 'body_digest': r.digest(body)})
    r.require(len(jobs) == 66 and sum(j['request']['phase'] == 'sanity' for j in jobs) == 6,
              'Expected original six sanity and sixty formal cases.')
    # Explicit stage order, preserving frozen order within each stage.
    jobs.sort(key=lambda j: j['request']['phase'] != 'sanity')
    return {'format_version': SEGMENT, 'run': run_identity(run), 'authorization': verified['authorization'],
            'model_configuration': verified, 'frozen_sha256': frozen,
            'hold_sha256': r.sha(run / 'execution-hold.json'), 'original_requests_sha256': r.sha(run / 'requests.json'),
            'baseline_entries': baseline, 'baseline_entries_digest': r.digest(baseline),
            'preserved_unresolved': unresolved, 'baseline_artifact_hashes': pins,
            'jobs': jobs, 'stage_limit_cny': c['limits']['stage_cny'],
            'policy': 'Six sanity must all pass before sixty formal single-round requests; no GLM/old-run edits or retries. '
                      'New third family does not replace original GLM six-label human-review gate. '
                      'Full global reserves; original stage CNY50, public-rate operational estimates, not hard cost guarantees.'}


def budget_config(c, verified):
    extended = copy.deepcopy(c)
    extended['models'].append(verified['model'])
    return extended


def check_budget(c, verified, entries, jobs):
    extended = budget_config(c, verified)
    amounts = [r.reserve(j['request'], verified['model']) for j in jobs]
    r.budget(entries, 'remaining', max(amounts, default=Decimal(0)), extended)


def prepare(run, config_path):
    run = active_path(run)
    r.require(config_path is not None, 'prepare requires --model-config with independently verified model facts.')
    c, requests = r.package(run)
    verified = r.read(config_path)
    with r.locked(c['global_ledger']):
        entries = r.ledger(c)['entries']
        manifest = make_manifest(run, c, requests, entries, verified)
        check_budget(c, verified, entries, manifest['jobs'])
        try:
            out(run).mkdir()
        except FileExistsError:
            raise r.CheckFailure('Segment already exists; never overwrite preparation.') from None
        r.atomic(out(run) / 'model-config.json', verified)
        r.atomic(out(run) / 'manifest.json', manifest)
        r.atomic(out(run) / 'requests.json', [j['request'] for j in manifest['jobs']])
        r.atomic(out(run) / 'seal.json', {name: r.sha(out(run) / name) for name in ('manifest.json', 'model-config.json', 'requests.json')})
    return {'prepared': True, 'network': False, 'alias': verified['model']['alias'], 'sanity_calls': 6, 'screen_calls': 60}


def load(run):
    run = active_path(run)
    c, requests = r.package(run)
    seal = r.read(out(run) / 'seal.json')
    r.require(seal == {name: r.sha(out(run) / name) for name in ('manifest.json', 'model-config.json', 'requests.json')},
              'Segment manifest/config/request seal changed.')
    manifest = r.read(out(run) / 'manifest.json')
    verified = r.read(out(run) / 'model-config.json')
    r.require(manifest == make_manifest(run, c, requests, manifest['baseline_entries'], verified),
              'Manifest, baseline artifacts, frozen source or GLM hold changed.')
    r.require(r.read(out(run) / 'requests.json') == [j['request'] for j in manifest['jobs']], 'Request list changed.')
    return c, requests, manifest, seal['manifest.json']


def validate(run, manifest, seal, state, diagnostic=False):
    run = active_path(run)
    es = state['entries']
    r.require(len(es) >= BASELINE_COUNT and r.digest(es[:BASELINE_COUNT]) == manifest['baseline_entries_digest'],
              f'Full {BASELINE_COUNT}-entry baseline changed.')
    r.require(len({e['request_id'] for e in es}) == len(es), 'Duplicate request IDs.')
    tail = es[BASELINE_COUNT:]
    r.require(len(tail) <= 66, 'Unexpected new entries.')
    for e, job in zip(tail, manifest['jobs']):
        q = job['request']
        a.binding(e, q, run, manifest['frozen_sha256'])
        r.require(e['request_id'] == q['id'] and e.get('execution_segment') == SEGMENT
                  and e.get('manifest_sha256') == seal, 'New segment entry/order binding mismatch.')
        if not diagnostic:
            r.require(a.new_ok(e), 'New failure/unknown: automatic restart forbidden.')
        if a.new_ok(e):
            for kind in ('raw', 'usage', 'parsed'):
                r.require(r.digest(r.read(out(run) / kind / (q['id'] + '.json'))) == e.get(kind + '_digest'), 'New response artifact changed.')


def guard(run, seal, entries):
    run = active_path(run)
    c, requests, manifest, current = load(run)
    state = r.ledger(c)
    r.require(current == seal and state['entries'] == entries, 'Manifest or ledger changed during execution.')
    validate(run, manifest, seal, state)
    return c, manifest, state


def reasoning_ok(usage, config):
    details = usage.get('completion_tokens_details')
    if details is not None and not isinstance(details, dict):
        return False
    if isinstance(details, dict) and 'reasoning_tokens' in details:
        value = details['reasoning_tokens']
        return type(value) is int and value == 0
    return config['reasoning_details_policy'] == 'allow_missing_non_reasoning'


def has_reasoning(value):
    """Inspect presence only; never retain/log/display provider reasoning text."""
    if isinstance(value, dict):
        return any((key == 'reasoning_content' and bool(item)) or has_reasoning(item)
                   for key, item in value.items())
    return any(has_reasoning(item) for item in value) if isinstance(value, list) else False


def submit(run, c, manifest, job, state, seal, key):
    run = active_path(run)
    q = job['request']
    verified = manifest['model_configuration']
    m = verified['model']
    es = state['entries']
    r.require(q['alias'] == m['alias'] and q['body']['model'] == m['id'] and not r.attempted(es, run, q)
              and not r.quarantined(es, q), 'Wrong/attempted/quarantined request.')
    amount = r.reserve(q, m)
    r.budget(es, q['phase'], amount, budget_config(c, verified))
    if a.stopped(run):
        return key, False
    if key is None:
        key = r.secret(c)
    guard(run, seal, es)
    if a.stopped(run):
        return key, False
    e = {'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY', 'run': run_identity(run),
         'request_id': q['id'], 'fingerprint': r.digest(q['body']), 'model_id': m['id'], 'phase': q['phase'],
         'execution_segment': SEGMENT, 'manifest_sha256': seal, 'status': 'submitted', 'reserve_cny': str(amount),
         'cost_cny': None, 'valid': False, 'usage_valid': False, 'frozen_sha256': manifest['frozen_sha256'],
         'submitted_at_utc': r.utcnow(), 'returned_at_utc': None, 'failed_at_utc': None}
    es.append(e)
    r.atomic(Path(c['global_ledger']), state)
    try:
        raw = r.http_json(q['body'], key)
    except r.NetworkFailure as exc:
        e.update(status='explicit_failed' if exc.metadata.get('http_status') in r.EXPLICIT else 'unknown',
                 issues=['transport_failure'], failed_at_utc=r.utcnow())
        if exc.metadata.get('http_status') is not None:
            e['returned_at_utc'] = e['failed_at_utc']
        r.atomic(out(run) / 'errors' / (q['id'] + '.json'), exc.metadata)
        r.atomic(Path(c['global_ledger']), state)
        raise r.CheckFailure('New transport failure; no retry.') from None
    e['returned_at_utc'] = r.utcnow()
    r.atomic(Path(c['global_ledger']), state)
    unexpected_reasoning = has_reasoning(raw)
    raw = r.clean(raw)  # Never persist or use reasoning_content text.
    usage = raw.get('usage') if isinstance(raw, dict) else None
    value, issues = r.parse(raw, q, c)
    if unexpected_reasoning:
        issues.append('unexpected_reasoning_content')
    for kind, payload in [('raw', raw), ('usage', usage), ('parsed', {'value': value, 'issues': issues})]:
        r.atomic(out(run) / kind / (q['id'] + '.json'), payload)
        e[kind + '_digest'] = r.digest(payload)
    issues = list(issues)
    try:
        charge = r.cost(usage, m)
    except r.CheckFailure:
        e.update(status='unknown', issues=issues + ['missing_usage'])
    else:
        if not reasoning_ok(usage, verified):
            issues.append('reasoning_usage_anomaly')
        if usage['completion_tokens'] > 2048:
            issues.append('completion_cap_exceeded')
        if charge > amount:
            issues.append('reserve_exceeded')
        e.update(status='returned', cost_cny=str(charge), usage_valid=True, issues=issues, valid=not issues)
    e['updated_at_utc'] = r.utcnow()
    if not a.new_ok(e):
        e['failed_at_utc'] = e['updated_at_utc']
    r.atomic(Path(c['global_ledger']), state)
    r.require(a.new_ok(e), 'New validation/usage anomaly; automatic restart forbidden.')
    r.budget(es, q['phase'], Decimal(0), budget_config(c, verified))
    return key, True


def execute(run, phase, limit=None):
    run = active_path(run)
    r.require(phase in {'sanity', 'remaining'}, 'Invalid stage.')
    r.require(limit is None or (type(limit) is int and limit > 0), 'Invalid request limit.')
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, manifest, seal, state)
        if phase == 'remaining':
            sanity_ids = {j['request']['id'] for j in manifest['jobs'] if j['request']['phase'] == 'sanity'}
            passed = {e['request_id'] for e in state['entries'][BASELINE_COUNT:] if e['phase'] == 'sanity' and a.new_ok(e)}
            r.require(passed == sanity_ids and len(passed) == 6, 'All six legal sanity responses required before screening.')
        jobs = [j for j in manifest['jobs'] if j['request']['phase'] == phase]
        check_budget(c, manifest['model_configuration'], state['entries'], jobs)
        r.require(r.read(run / 'preflight.json')['frozen_sha256'] == manifest['frozen_sha256'], 'Original preflight stale.')
        key = None
        for job in jobs if limit is None else jobs[:limit]:
            if a.stopped(run):
                return {'stopped': True}
            if r.attempted(state['entries'], run, job['request']):
                continue
            c, manifest, state = guard(run, seal, state['entries'])
            key, sent = submit(run, c, manifest, job, state, seal, key)
            if not sent:
                return {'stopped': True}
    if limit is not None:
        return {'probe_complete': phase, 'stage_calls': min(limit, len(jobs)), 'sanity_required': 6}
    return {'stage_complete': phase, 'stage_calls': len(jobs)}


def report(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, manifest, seal, state, diagnostic=True)
        es = state['entries']
        old = {e['request_id']: e for e in es[:BASELINE_COUNT]}
        new = {e['request_id']: e for e in es[BASELINE_COUNT:]}
        observed, paired = {}, []
        alias = manifest['model_configuration']['model']['alias']
        formal = [j['request'] for j in manifest['jobs'] if j['request']['phase'] == 'remaining']
        originals = {q['id']: q for q in requests}
        for q in formal:
            answers = {}
            for who in ('qwen', 'deepseek', alias):
                rid = f'{q["case_id"]}--{who}--r1'
                e = new.get(rid) if who == alias else old.get(rid)
                if not e or e['status'] != 'returned' or e.get('usage_valid') is not True:
                    continue
                if who == alias and not a.new_ok(e):
                    continue
                original = q if who == alias else originals[rid]
                folder = out(run) if who == alias else run
                raw = r.read(folder / 'raw' / (rid + '.json'))
                answer = a.response_label(raw, original, c)
                if answer is not None:
                    observed[(q['case_id'], who)] = answer
                    answers[who] = r.parse(raw, original, c)[0]
            paired.append({'case_id': q['case_id'], 'task': q['task'], 'answers': answers, 'review_status': 'unreviewed'})
        sampling = {x['id']: x['sampling_type'] for x in r.read(run / 'cases.json')}
        strata = []
        for task in r.TASKS:
            for layer in ('random', 'boundary'):
                group = [q for q in formal if q['task'] == task and sampling[q['case_id']] == layer]
                row = {'task': task, 'sampling': layer, 'formal_distinct_questions': len(group), 'legal_coverage': {who: sum((q['case_id'], who) in observed for q in group) for who in ('qwen', 'deepseek', alias)}}
                for who in ('qwen', 'deepseek'):
                    pairs = [(observed.get((q['case_id'], who)), observed.get((q['case_id'], alias))) for q in group]
                    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                    row[who + '_vs_new'] = a.rate(sum(x != y for x, y in pairs), len(pairs))
                triples = [[observed.get((q['case_id'], who)) for who in ('qwen', 'deepseek', alias)] for q in group]
                triples = [xs for xs in triples if all(x is not None for x in xs)]
                row['trio_disagreement'] = a.rate(sum(len(set(xs)) > 1 for xs in triples), len(triples))
                strata.append(row)
        result = {'segment': SEGMENT, 'network': False, 'alias': alias, 'baseline_entries_digest': manifest['baseline_entries_digest'],
                  'baseline_calls': BASELINE_COUNT, 'new_calls': len(new), 'stage_calls': dict(Counter(e['phase'] for e in new.values())),
                  'new_statuses': dict(Counter(e['status'] for e in new.values())),
                  'new_issues': dict(Counter(issue for e in new.values() for issue in e.get('issues', []))),
                  'new_estimated_cost_cny': str(sum((r.number(e['cost_cny']) for e in new.values() if e.get('cost_cny') is not None), Decimal(0))),
                  'restart_blocked': any(not a.new_ok(e) for e in new.values()),
                  'global_statuses': dict(Counter(e['status'] for e in es)),
                  'global_segment_calls': dict(Counter(e.get('execution_segment', 'original') for e in es)),
                  'global_exposure_cny': str(sum((r.exposure(e) for e in es), Decimal(0))),
                  'estimated_returned_cost_cny': str(sum((r.number(e['cost_cny']) for e in es if e.get('cost_cny') is not None), Decimal(0))),
                  'unresolved_reserve_cny': str(sum((r.number(e['reserve_cny']) for e in es if e.get('cost_cny') is None), Decimal(0))),
                  'strata': strata, 'interpretation': 'Original Qwen/DeepSeek R1 only; each pair/trio uses its own legal-label denominator. '
                    'Random/boundary separate; sanity excluded. This new model does NOT replace GLM in original six-label human-review gates. '
                    'Reasons/evidence are unreviewed paired materials, not a judge or automatic correctness/subjectivity claim. Operational costs are not settled bills.'}
        r.atomic(out(run) / 'paired-review.json', {'status': 'unreviewed', 'pairs': paired})
        r.atomic(out(run) / 'report.json', result)
        a.write_markdown(out(run) / 'report.md', '# Third-family screening\n\n' + result['interpretation'] + '\n\n' + json.dumps({k: v for k, v in result.items() if k != 'interpretation'}, ensure_ascii=False, indent=2) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=r.DEFAULT_RUN)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--model-config', type=Path, required=True)
    for command in ('run-sanity', 'run-screen', 'report'):
        sub.add_parser(command)
    args = p.parse_args()
    try:
        run = active_path(args.run)
        result = prepare(run, args.model_config) if args.command == 'prepare' else report(run) if args.command == 'report' else execute(run, 'sanity' if args.command == 'run-sanity' else 'remaining')
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except r.CheckFailure as exc:
        p.exit(2, str(exc) + '\n')
    except Exception:
        p.exit(2, 'Stopped: invalid local material/I/O; inspect locally, never retry automatically.\n')


if __name__ == '__main__':
    main()
