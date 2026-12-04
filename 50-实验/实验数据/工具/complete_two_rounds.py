"""Complete never-attempted R2 slots of the original sixty-case diagnosis.
Offline prepare/report; only explicit run reads a key or sends inference.
Preserves old study inputs, all ledger history, and failed/unknown bodies.
"""
import argparse
import copy
import importlib.util
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

_spec = importlib.util.spec_from_file_location('completion_transport', Path(__file__).with_name('multimodel_diagnostic.py'))
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)
ALIASES = ('qwen', 'deepseek', 'kimi')
SEGMENT = 'two-round-completion-v1'
WARNINGS = {'non_verbatim_evidence', 'invalid_evidence'}
KIMI_IDS = ['Pro/moonshotai/Kimi-K2.6', 'moonshotai/Kimi-K2.6']


def out(run):
    return r.active_path(run) / SEGMENT


def acceptable(e):
    return (e.get('status') == 'returned' and e.get('usage_valid') is True
            and not (set(e.get('issues', [])) - WARNINGS))


def quarantined(entries, request):
    fingerprint = r.digest(request['body'])
    return any(e.get('fingerprint') == fingerprint
               and (e['status'] in r.QUARANTINE or 'truncation' in e.get('issues', []))
               for e in entries)


def json_container(value):
    if not isinstance(value, str) or value.lstrip()[:1] not in ('{', '['):
        return None
    try:
        decoded = json.loads(value)
    except (ValueError, TypeError):
        return None
    return decoded if isinstance(decoded, (dict, list)) else None


def has_reasoning(value):
    if isinstance(value, dict):
        return any(key == 'reasoning_content' or has_reasoning(item)
                   for key, item in value.items())
    if isinstance(value, list):
        return any(has_reasoning(item) for item in value)
    decoded = json_container(value)
    return decoded is not None and has_reasoning(decoded)


def clean_response(value):
    """Remove forbidden fields before persistence, including encoded JSON content."""
    if isinstance(value, dict):
        return {key: clean_response(item) for key, item in value.items()
                if key != 'reasoning_content'}
    if isinstance(value, list):
        return [clean_response(item) for item in value]
    decoded = json_container(value)
    if decoded is not None and has_reasoning(decoded):
        return json.dumps(clean_response(decoded), ensure_ascii=False)
    return value


def parse(raw, q, c):
    if (q['alias'] == 'kimi' and q['body']['model'] == KIMI_IDS[0]
            and isinstance(raw, dict) and raw.get('model') in KIMI_IDS):
        q = copy.deepcopy(q)
        q['body']['model'] = raw['model']
    return r.parse(raw, q, c)


def sources(run):
    result = {q['id']: (q, run) for q in r.read(run / 'requests.json')}
    for name in ('all-model-repeat-v1', 'third-model-screen-v1',
                 'kimi-model-screen-v1', 'kimi-screen-continuation-v1'):
        directory = run / name
        for q in r.read(directory / 'requests.json'):
            result[q['id']] = (q, directory)
    return result


def select(cases, source, entries):
    """R1/R2 identities fixed before collection; R3 never substitutes for R2."""
    by_id = {e['request_id']: e for e in entries}
    jobs, blocked = [], []
    for case in cases:
        if case['sampling_type'] == 'sanity':
            continue
        for alias in ALIASES:
            first = f'{case["id"]}--{alias}--r1'
            second = f'{case["id"]}--{alias}--r2'
            if second in by_id:
                if not acceptable(by_id[second]):
                    blocked.append({'case_id':case['id'], 'alias':alias,
                                    'reason':'R2 already attempted and unresolved/failed', 'request_id':second})
                continue
            r.require(first in source and first in by_id, 'Missing original R1 provenance.')
            q = copy.deepcopy(source[first][0])
            q.update(id=second, round=2, phase='remaining')
            if (not acceptable(by_id[first]) or quarantined(entries, q)):
                blocked.append({'case_id':case['id'], 'alias':alias,
                                'reason':'R1 unresolved/failed; identical-body retry excluded', 'request_id':first})
                continue
            jobs.append(q)
    return jobs, blocked


def check_tail(manifest, state):
    n = len(manifest['baseline_entries'])
    r.require(state['entries'][:n] == manifest['baseline_entries'], 'Historical ledger changed.')
    tail = state['entries'][n:]
    r.require(len(tail) <= len(manifest['jobs']), 'Unexpected ledger tail.')
    for e, q in zip(tail, manifest['jobs']):
        r.require(e['request_id'] == q['id'] and acceptable(e), 'New anomaly or unexpected order; restart forbidden.')
    return tail


def prepare(run, verified_path):
    run = r.active_path(run)
    c, _ = r.package(run)
    verified = r.read(verified_path)
    r.require(verified['provider'] == 'siliconflow' and verified['currency'] == 'CNY', 'Wrong provider/currency.')
    with r.locked(c['global_ledger']):
        state = r.ledger(c)
        r.require(len(state['entries']) == 393 and r.digest(state['entries']) ==
                  'dfc95b15ce8a25469e601256f17e7257a6ef5ee39bdc7f769c5e41931448cf24', 'Expected verified 393-entry baseline.')
        source = sources(run)
        cases = r.read(run / 'cases.json')
        jobs, blocked = select(cases, source, state['entries'])
        r.require(Counter(q['alias'] for q in jobs) == Counter(qwen=11, deepseek=8, kimi=59)
                  and len(blocked) == 3, 'Unexpected missing-round inventory.')
        kimi = r.read(run / 'kimi-screen-continuation-v1/model-config.json')['model']
        c = copy.deepcopy(c)
        c['models'] = [m for m in c['models'] if m['alias'] in ALIASES] + [kimi]
        for model in c['models']:
            facts = verified['models'][model['alias']]
            r.require(model['id'] == facts['id'] and facts['id'] in verified['available_model_ids'], 'Exact model unavailable.')
            model['rates'] = facts['rates']
        c['pricing_checked_at'] = verified['checked_at']
        c['fx'] = verified['fx']
        r.reviewed(c)
        pins = {}
        for path in run.rglob('*'):
            if path.is_file() and out(run) not in path.parents and path.suffix in {'.json', '.md'}:
                # Include all frozen inputs, old manifests/reports and historical answers.
                pins[path.relative_to(run).as_posix()] = r.sha(path)
        for e in state['entries']:
            q, directory = source[e['request_id']]
            r.require(e['fingerprint'] == r.digest(q['body']), 'Historical request fingerprint mismatch.')
            if e['status'] == 'returned':
                raw = r.read(directory / 'raw' / (q['id'] + '.json'))
                if e.get('raw_digest'):
                    r.require(r.digest(raw) == e['raw_digest'], 'Historical raw digest mismatch.')
                value, issues = parse(raw, q, c)
                if acceptable(e) and q['alias'] in ALIASES:
                    r.require(isinstance(value, dict) and value.get('label') in c['labels'][q['task']]
                              and not (set(issues)-WARNINGS), 'Historical legal-label mismatch.')
        manifest = {'segment':SEGMENT, 'authorization':'首先三个模型各自两轮，来看看自己会不会改变，有没有问题，然后找是否有差异，不是要产生新的实验，其次你来确定差异原因',
                    'created_at':r.utcnow(), 'baseline_entries':state['entries'], 'baseline_metadata':{k:v for k,v in state.items() if k!='entries'},
                    'pins':pins, 'config':c, 'verification':verified, 'jobs':jobs, 'blocked':blocked,
                    'policy':'Original formal cases and R1 bodies only; reuse existing R2; no R3 substitution or failed/unknown retry.'}
        r.require(not out(run).exists(), 'Existing completion segment preserved.')
        for q in jobs:
            r.budget(state['entries'], 'remaining', r.reserve(q, next(m for m in c['models'] if m['alias']==q['alias'])), c)
        r.atomic(out(run)/'manifest.json', manifest)
        r.atomic(out(run)/'requests.json', jobs)
        r.atomic(out(run)/'seal.json', {'manifest_digest':r.digest(manifest), 'requests_digest':r.digest(jobs)})
        return {'planned':len(jobs), 'by_model':dict(Counter(q['alias'] for q in jobs)), 'blocked':blocked}


def load(run):
    m = r.read(out(run)/'manifest.json')
    seal = r.read(out(run)/'seal.json')
    r.require(seal == {'manifest_digest':r.digest(m), 'requests_digest':r.digest(m['jobs'])}
              and r.read(out(run)/'requests.json') == m['jobs'], 'Completion seal mismatch.')
    c = m['config']
    for name, digest in m['pins'].items():
        r.require(r.sha(run/name) == digest, 'Historical evidence changed: '+name)
    return c, m, seal['manifest_digest']


def guard(run, seal, entries):
    c, m, actual = load(run)
    state = r.ledger(c)
    r.require(actual == seal and state['entries'] == entries, 'Concurrent manifest/ledger change.')
    r.require({k:v for k,v in state.items() if k!='entries'} == m['baseline_metadata'], 'Ledger metadata changed.')
    tail = check_tail(m, state)
    for e, q in zip(tail, m['jobs']):
        r.require(e.get('fingerprint') == r.digest(q['body']) and e.get('manifest_sha256') == seal
                  and e.get('execution_segment') == SEGMENT, 'New entry binding mismatch.')
        for kind in ('raw', 'usage', 'parsed'):
            payload = r.read(out(run)/kind/(q['id']+'.json'))
            r.require(r.digest(payload) == e.get(kind+'_digest'), 'New artifact mismatch.')
    return c, m, state


def stopped(run):
    return (run/'stop-after-current.json').exists() or (run/'STOP').exists()


def submit(run, c, q, state, seal, key):
    r.require(not any(e['request_id'] == q['id'] for e in state['entries'])
              and not quarantined(state['entries'], q), 'Attempted/quarantined body forbidden.')
    model = next(m for m in c['models'] if m['alias']==q['alias'])
    amount = r.reserve(q, model)
    r.budget(state['entries'], 'remaining', amount, c)
    guard(run, seal, state['entries'])
    r.require(not stopped(run), 'Stop requested.')
    e = {'scope':r.SCOPE, 'provider':'siliconflow', 'currency':'CNY', 'run':r.run_identity(run),
         'request_id':q['id'], 'fingerprint':r.digest(q['body']), 'model_id':q['body']['model'],
         'phase':'remaining', 'execution_segment':SEGMENT, 'manifest_sha256':seal,
         'status':'submitted', 'reserve_cny':str(amount), 'cost_cny':None, 'usage_valid':False,
         'valid':False, 'frozen_sha256':r.sha(run/'frozen.json'), 'submitted_at_utc':r.utcnow(),
         'returned_at_utc':None, 'failed_at_utc':None}
    state['entries'].append(e)
    r.atomic(Path(c['global_ledger']),state)
    try:
        raw = r.http_json(q['body'],key)
    except r.NetworkFailure as exc:
        e.update(status='explicit_failed' if exc.metadata.get('http_status') in r.EXPLICIT else 'unknown',
                 issues=['transport_failure'], failed_at_utc=r.utcnow())
        r.atomic(out(run)/'errors'/(q['id']+'.json'),exc.metadata)
        r.atomic(Path(c['global_ledger']),state)
        raise r.CheckFailure('New transport failure; no retry.') from None
    unexpected_reasoning = has_reasoning(raw)
    raw = clean_response(raw)
    usage = raw.get('usage') if isinstance(raw,dict) else None
    value, issues = parse(raw,q,c)
    if unexpected_reasoning:
        issues.append('unexpected_reasoning_content')
    for kind,payload in [('raw',raw),('usage',usage),('parsed',{'value':value,'issues':issues})]:
        r.atomic(out(run)/kind/(q['id']+'.json'),payload)
        e[kind+'_digest']=r.digest(payload)
    try:
        cost = r.cost(usage,model)
    except r.CheckFailure:
        e.update(status='unknown',issues=issues+['missing_usage'])
    else:
        details=usage.get('completion_tokens_details')
        thinking=details.get('reasoning_tokens') if isinstance(details,dict) else None
        if type(thinking) is not int or thinking != 0:
            issues.append('reasoning_tokens_not_explicit_int_zero')
        if 'max_tokens' in q['body'] and usage['completion_tokens']>q['body']['max_tokens']:
            issues.append('completion_cap_exceeded')
        if cost>amount:
            issues.append('reserve_exceeded')
        e.update(status='returned',cost_cny=str(cost),usage_valid=True,issues=issues,valid=not issues)
    e.update(returned_at_utc=r.utcnow(),updated_at_utc=r.utcnow())
    if not acceptable(e):
        e['failed_at_utc']=r.utcnow()
    r.atomic(Path(c['global_ledger']),state)
    r.require(acceptable(e), 'New response/usage anomaly; restart forbidden.')
    return e


def execute(run):
    c,m,seal=load(run)
    with r.locked(c['global_ledger']):
        c,m,state=guard(run,seal,r.ledger(c)['entries'])
        key=None
        for q in m['jobs'][len(state['entries'])-len(m['baseline_entries']):]:
            if stopped(run):
                return {'stopped':True}
            # Budget and input validation precede credential access.
            model=next(model for model in c['models'] if model['alias']==q['alias'])
            r.budget(state['entries'],'remaining',r.reserve(q,model),c)
            if key is None:
                key=r.secret(c)
            submit(run,c,q,state,seal,key)
            print(json.dumps({'returned':q['id'],'completed':len(state['entries'])-len(m['baseline_entries']),
                              'planned':len(m['jobs'])}),flush=True)
    return {'complete':True,'new_calls':len(m['jobs'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=r.DEFAULT_RUN)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--verification',type=Path,required=True)
    sub.add_parser('run')
    sub.add_parser('validate')
    args=parser.parse_args()
    try:
        run=r.active_path(args.run)
        if args.command=='prepare':
            result=prepare(run,args.verification)
        elif args.command=='run':
            result=execute(run)
        else:
            c,m,seal=load(run)
            _,_,state=guard(run,seal,r.ledger(c)['entries'])
            result={'new_calls':len(state['entries'])-len(m['baseline_entries']),'planned':len(m['jobs']),'history_preserved':True}
        print(json.dumps(result,ensure_ascii=True,indent=2))
    except r.CheckFailure as exc:
        parser.exit(2,str(exc)+'\n')
    except Exception:
        parser.exit(2,'Stopped on local I/O or unexpected data; no automatic retry.\n')


if __name__=='__main__':
    main()
