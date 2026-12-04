"""Explicit prepare/run/report for retrospective Qwen/DeepSeek disagreement repeats.
No GLM, frozen edits, retries or LLM judge. Only run reads a key or POSTs.
All new response artifacts live in this segment, outside old report denominators.
"""
import argparse
import copy
import importlib.util
import json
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


_spec = importlib.util.spec_from_file_location('repeat_adaptive', Path(__file__).with_name('adaptive_disagreement_experiment.py'))
a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(a)
r = a.r
SEGMENT = 'all-model-repeat-v1'
QUOTE = '有分歧的题目每个模型再测一次，看看跟自己的一不一样理由，然后看看这种分歧比例高不高，是因为模型理解能力不足还是是因为就是各个的观点是正确的'
ALIASES = ['qwen', 'deepseek']


def out(run):
    run = active_path(run)
    return run / SEGMENT


def label(raw, q, c):
    return a.response_label(raw, q, c)


def make_plan(run, c, requests, baseline):
    run = active_path(run)
    r.require(len(baseline) == 292 and Counter(e['status'] for e in baseline)
              == Counter({'returned': 290, 'submitted': 1, 'unknown': 1}), 'Expected complete 292-entry baseline.')
    by_id = {q['id']: q for q in requests}
    frozen = r.sha(run / 'frozen.json')
    r.require(len({e['request_id'] for e in baseline}) == len(baseline), 'Duplicate baseline request IDs.')
    unresolved = {e['request_id']: e for e in baseline if e['status'] in r.QUARANTINE}
    r.require({rid: e['status'] for rid, e in unresolved.items()} == a.UNRESOLVED,
              'Historical quarantine identities/statuses changed.')
    pins, observations = {}, {}
    for e in baseline:
        q = by_id.get(e['request_id'])
        a.binding(e, q, run, frozen)
        if e['status'] != 'returned':
            continue
        for folder in ('raw', 'usage', 'parsed'):
            name = f'{folder}/{q["id"]}.json'
            pins[name] = r.sha(run / name)
        if q['phase'] == 'sanity' or q['alias'] not in ALIASES or e.get('usage_valid') is not True:
            continue
        raw = r.read(run / 'raw' / (q['id'] + '.json'))
        value, issues = r.parse(raw, q, c)
        answer = label(raw, q, c)
        if answer is not None:
            observations[q['id']] = {'round': q['round'], 'label': answer,
                                     'value': value, 'issues': issues, 'request_id': q['id']}
    quarantined_fingerprints = {e['fingerprint'] for e in baseline if e['status'] in r.QUARANTINE}
    excluded_cases = {q['case_id'] for q in requests if r.digest(q['body']) in quarantined_fingerprints}
    cases = r.read(run / 'cases.json')
    chosen, jobs = [], []
    for case in cases:
        cid = case['id']
        if case['sampling_type'] == 'sanity' or cid in excluded_cases:
            continue
        differing = []
        rounds = sorted({q['round'] for q in requests if q['case_id'] == cid})
        for rd in rounds:
            pair = [observations.get(f'{cid}--{alias}--r{rd}') for alias in ALIASES]
            if all(pair) and pair[0]['label'] != pair[1]['label']:
                differing.append(rd)
        if not differing:
            continue
        chosen.append({'case_id': cid, 'task': case['task'], 'sampling': case['sampling_type'],
                       'disagreement_rounds': differing, 'r1_disagreement_subset': 1 in differing})
        for alias in ALIASES:
            originals = [q for q in requests if q['case_id'] == cid and q['alias'] == alias]
            originals.sort(key=lambda q: q['round'])
            successful = [observations[q['id']] for q in originals if q['id'] in observations]
            r.require(bool(successful), 'Selected model has no returned legal comparison label.')
            latest = max(successful, key=lambda x: x['round'])
            original_r2 = next(q for q in originals if q['round'] == 2)
            attempted_rounds = [by_id[e['request_id']]['round'] for e in baseline
                                if by_id[e['request_id']]['case_id'] == cid and by_id[e['request_id']]['alias'] == alias]
            rd = 2 if not r.attempted(baseline, run, original_r2) else max(attempted_rounds) + 1
            q = copy.deepcopy(original_r2)
            q.update(id=f'{cid}--{alias}--r{rd}', round=rd, phase='remaining')
            r.require(not r.attempted(baseline, run, q) and not r.quarantined(baseline, q),
                      'New request already attempted or has quarantined body.')
            # New rounds intentionally repeat successful original bodies, never quarantined ones.
            jobs.append({'request': q, 'body_digest': r.digest(q['body']),
                         'source_request_id': original_r2['id'],
                         'comparison_baseline': latest, 'intentional_successful_body_repeat': True})
    r.require(bool(jobs), 'No eligible disagreement repeats.')
    return {'format_version': SEGMENT, 'authorization': QUOTE, 'run': run_identity(run),
            'phase': 'remaining', 'aliases': ALIASES, 'frozen_sha256': frozen,
            'hold_sha256': r.sha(run / 'execution-hold.json'), 'requests_sha256': r.sha(run / 'requests.json'),
            'baseline_entries': baseline, 'baseline_entries_digest': r.digest(baseline),
            'preserved_unresolved': {rid: r.digest(e) for rid, e in unresolved.items()},
            'baseline_artifact_hashes': pins, 'baseline_legal_observations': observations,
            'excluded_quarantine_cases': sorted(excluded_cases), 'selected_cases': chosen,
            'jobs': jobs, 'stage_limit_cny': c['limits']['stage_cny'],
            'selection': 'Retrospective any corresponding observed round legal-label disagreement; R1 subset separately flagged.',
            'comparison': 'Each model versus its latest returned legal-label original round; paired reason/evidence preserved verbatim.',
            'budget': 'Full global entries and unresolved reserves, original stage CNY50, serial operational reserves, no new authorization.',
            'interpretation': 'No LLM judge; text changes alone are not semantic changes; no automatic correctness or subjectivity claims.'}


def check_budget(c, entries, jobs):
    # Serial live budget does not require summing all full-context reserves in advance.
    # Check the original global exposure plus the largest next-call reserve, not new authorization.
    models = {m['alias']: m for m in c['models']}
    amounts = [r.reserve(j['request'], models[j['request']['alias']]) for j in jobs]
    r.budget(entries, 'remaining', max(amounts, default=Decimal(0)), c)


def prepare(run):
    run = active_path(run)
    c, requests = r.package(run)
    with r.locked(c['global_ledger']):
        entries = r.ledger(c)['entries']
        manifest = make_plan(run, c, requests, entries)
        check_budget(c, entries, manifest['jobs'])
        try:
            out(run).mkdir()
        except FileExistsError:
            raise r.CheckFailure('Segment directory exists; never overwrite preparation.') from None
        r.atomic(out(run) / 'manifest.json', manifest)
        r.atomic(out(run) / 'requests.json', [j['request'] for j in manifest['jobs']])
        r.atomic(out(run) / 'seal.json', {'manifest_sha256': r.sha(out(run) / 'manifest.json'),
                                        'requests_sha256': r.sha(out(run) / 'requests.json')})
    return {'prepared': True, 'network': False, 'selected_cases': len(manifest['selected_cases']),
            'calls': len(manifest['jobs']), 'r1_subset_cases': sum(x['r1_disagreement_subset'] for x in manifest['selected_cases']),
            'rounds': dict(Counter(j['request']['round'] for j in manifest['jobs']))}


def load(run):
    run = active_path(run)
    c, requests = r.package(run)
    manifest = r.read(out(run) / 'manifest.json')
    seal = r.sha(out(run) / 'manifest.json')
    r.require(r.read(out(run) / 'seal.json') == {'manifest_sha256': seal, 'requests_sha256': r.sha(out(run) / 'requests.json')},
              'Manifest/request seal changed.')
    r.require(manifest == make_plan(run, c, requests, manifest['baseline_entries']),
              'Manifest, baseline artifacts, frozen package or hold changed.')
    r.require(r.read(out(run) / 'requests.json') == [j['request'] for j in manifest['jobs']], 'Segment request list changed.')
    return c, requests, manifest, seal


def validate(run, c, manifest, seal, state, diagnostic=False):
    run = active_path(run)
    entries = state['entries']
    r.require(len(entries) >= 292 and r.digest(entries[:292]) == manifest['baseline_entries_digest'],
              'Complete baseline changed, including historical quarantine reserves.')
    tail = entries[292:]
    r.require(len(tail) <= len(manifest['jobs']), 'Unexpected new ledger entries.')
    r.require(len({e['request_id'] for e in entries}) == len(entries), 'Duplicate request IDs; no retries.')
    for e, job in zip(tail, manifest['jobs']):
        q = job['request']
        a.binding(e, q, run, manifest['frozen_sha256'])
        r.require(e['request_id'] == q['id'] and e.get('execution_segment') == SEGMENT
                  and e.get('manifest_sha256') == seal and e.get('comparison_digest') == r.digest(job['comparison_baseline']),
                  'New entry request/order/segment/comparison binding mismatch.')
        if not diagnostic:
            r.require(a.new_ok(e), 'New failure/unknown: automatic restart forbidden.')
        if a.new_ok(e):
            for folder in ('raw', 'usage', 'parsed'):
                r.require(r.digest(r.read(out(run) / folder / (q['id'] + '.json'))) == e.get(folder + '_digest'),
                          'New artifact changed.')


def guard(run, seal, entries):
    run = active_path(run)
    c, requests, manifest, actual = load(run)
    state = r.ledger(c)
    r.require(actual == seal and state['entries'] == entries, 'Manifest or global ledger changed during execution.')
    validate(run, c, manifest, seal, state)
    return c, manifest, state


def submit(run, c, job, state, seal, key):
    run = active_path(run)
    q = job['request']
    r.require(q['alias'] in ALIASES and q['round'] >= 2 and q['phase'] == 'remaining'
              and q['body']['max_tokens'] == 2048 and not r.attempted(state['entries'], run, q)
              and not r.quarantined(state['entries'], q), 'Invalid/retried/quarantined request; GLM forbidden.')
    model = next(m for m in c['models'] if m['alias'] == q['alias'])
    amount = r.reserve(q, model)
    r.budget(state['entries'], 'remaining', amount, c)
    if a.stopped(run):
        return key, False
    if key is None:
        key = r.secret(c)
    guard(run, seal, state['entries'])
    if a.stopped(run):
        return key, False
    e = {'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY', 'run': run_identity(run),
         'request_id': q['id'], 'fingerprint': r.digest(q['body']), 'model_id': q['body']['model'],
         'phase': 'remaining', 'execution_segment': SEGMENT, 'manifest_sha256': seal,
         'comparison_digest': r.digest(job['comparison_baseline']), 'status': 'submitted',
         'reserve_cny': str(amount), 'cost_cny': None, 'usage_valid': False, 'valid': False,
         'frozen_sha256': r.sha(run / 'frozen.json'), 'submitted_at_utc': r.utcnow(),
         'returned_at_utc': None, 'failed_at_utc': None}
    state['entries'].append(e)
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
    raw = r.clean(raw)
    usage = raw.get('usage') if isinstance(raw, dict) else None
    value, issues = r.parse(raw, q, c)
    for folder, payload in [('raw', raw), ('usage', usage), ('parsed', {'value': value, 'issues': issues})]:
        r.atomic(out(run) / folder / (q['id'] + '.json'), payload)
        e[folder + '_digest'] = r.digest(payload)
    issues = list(issues)
    try:
        charge = r.cost(usage, model)
    except r.CheckFailure:
        e.update(status='unknown', issues=issues + ['missing_usage'])
    else:
        details = usage.get('completion_tokens_details')
        thinking = details.get('reasoning_tokens') if isinstance(details, dict) else None
        if type(thinking) is not int or thinking != 0:
            issues.append('reasoning_tokens_not_explicit_int_zero')
        if usage['completion_tokens'] > 2048:
            issues.append('completion_cap_exceeded')
        if charge > amount:
            issues.append('reserve_exceeded')
        e.update(status='returned', usage_valid=True, cost_cny=str(charge), issues=issues, valid=not issues)
    e['updated_at_utc'] = r.utcnow()
    if not a.new_ok(e):
        e['failed_at_utc'] = e['updated_at_utc']
    r.atomic(Path(c['global_ledger']), state)
    r.require(a.new_ok(e), 'New response/usage anomaly; restart forbidden.')
    r.budget(state['entries'], 'remaining', Decimal(0), c)
    return key, True


def execute(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, c, manifest, seal, state)
        check_budget(c, state['entries'], manifest['jobs'][len(state['entries']) - 292:])
        r.require(r.read(run / 'preflight.json')['frozen_sha256'] == manifest['frozen_sha256'], 'Original preflight stale.')
        key = None
        for job in manifest['jobs']:
            if a.stopped(run):
                return {'stopped': True}
            if r.attempted(state['entries'], run, job['request']):
                continue
            c, manifest, state = guard(run, seal, state['entries'])
            key, sent = submit(run, c, job, state, seal, key)
            if not sent:
                return {'stopped': True}
    return {'complete': True, 'selected_cases': len(manifest['selected_cases']), 'calls': len(manifest['jobs'])}


def report(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, c, manifest, seal, state, diagnostic=True)
        obs = manifest['baseline_legal_observations']
        cases = r.read(run / 'cases.json')
        tail = {e['request_id']: e for e in state['entries'][292:]}
        repeated, pairs = {}, []
        for job in manifest['jobs']:
            q = job['request']
            e = tail.get(q['id'])
            if e and a.new_ok(e):
                raw = r.read(out(run) / 'raw' / (q['id'] + '.json'))
                value, issues = r.parse(raw, q, c)
                repeated[(q['case_id'], q['alias'])] = label(raw, q, c)
                pairs.append({'case_id': q['case_id'], 'model': q['alias'], 'new_request_id': q['id'],
                              'before': job['comparison_baseline'], 'after': {'value': value, 'issues': issues},
                              'label_changed': value['label'] != job['comparison_baseline']['label'],
                              'review_status': 'unreviewed; reason text difference is not a semantic-change judgment'})
        strata = []
        selected = {x['case_id'] for x in manifest['selected_cases']}
        for task in r.TASKS:
            for sampling in ('random', 'boundary'):
                group = [x for x in cases if x['task'] == task and x['sampling_type'] == sampling]
                r1 = [(obs.get(f'{x["id"]}--qwen--r1'), obs.get(f'{x["id"]}--deepseek--r1')) for x in group]
                r1 = [(x['label'], y['label']) for x, y in r1 if x is not None and y is not None]
                chosen = [x for x in group if x['id'] in selected]
                post = [(repeated.get((x['id'], 'qwen')), repeated.get((x['id'], 'deepseek'))) for x in chosen]
                post = [(x, y) for x, y in post if x is not None and y is not None]
                changes = {}
                for alias in ALIASES:
                    eligible = [j for j in manifest['jobs'] if j['request']['alias'] == alias
                                and any(x['id'] == j['request']['case_id'] for x in chosen)]
                    available = [(j['comparison_baseline']['label'], repeated.get((j['request']['case_id'], alias))) for j in eligible]
                    available = [(x, y) for x, y in available if y is not None]
                    changes[alias] = a.rate(sum(x != y for x, y in available), len(available))
                strata.append({'task': task, 'sampling': sampling, 'original_r1_cross_disagreement': a.rate(sum(x != y for x, y in r1), len(r1)),
                               'selected_cases': len(chosen), 'r1_disagreement_subset': sum(x['r1_disagreement_subset'] for x in manifest['selected_cases'] if x['case_id'] in {y['id'] for y in chosen}),
                               'selected_self_label_change': changes,
                               'selected_post_cross_disagreement': a.rate(sum(x != y for x, y in post), len(post))})
        result = {'segment': SEGMENT, 'network': False, 'baseline_entries_digest': manifest['baseline_entries_digest'],
                  'baseline_calls': 292, 'new_calls': len(tail), 'selected_distinct_questions': len(selected),
                  'new_distinct_questions': len({j['request']['case_id'] for j in manifest['jobs'] if j['request']['id'] in tail}),
                  'statuses': dict(Counter(e['status'] for e in tail.values())),
                  'restart_blocked': any(not a.new_ok(e) for e in tail.values()), 'strata': strata,
                  'global_statuses': dict(Counter(e['status'] for e in state['entries'])),
                  'global_segment_calls': dict(Counter(e.get('execution_segment', 'original') for e in state['entries'])),
                  'estimated_returned_cost_cny': str(sum((r.number(e['cost_cny']) for e in state['entries'] if e.get('cost_cny') is not None), Decimal(0))),
                  'unresolved_reserve_cny': str(sum((r.number(e['reserve_cny']) for e in state['entries'] if e.get('cost_cny') is None), Decimal(0))),
                  'global_exposure_cny': str(sum((r.exposure(e) for e in state['entries']), Decimal(0))),
                  'interpretation': 'Selection is retrospective any-round disagreement; selected self-change and post-cross rates are conditional, not population rates. '
                                    'R1 uses original legal-pair denominator; random/boundary separate. Reasons/evidence are paired for human review only; '
                                    'no LLM judge, no automatic understanding-error/correctness/subjectivity judgment. New rounds do not enter old fixed-360 reports.'}
        r.atomic(out(run) / 'paired-review.json', {'status': 'unreviewed', 'pairs': pairs})
        r.atomic(out(run) / 'report.json', result)
        lines = ['# All-model disagreement repeat', '', result['interpretation'], '',
                 f'Baseline calls: 292; selected questions: {len(selected)}; new calls: {len(tail)}.',
                 f'New failure blocks restart: {result["restart_blocked"]}.',
                 'Original CNY50 stage, full quarantine reserves; public-rate operational exposure, not settled costs.',
                 'Cases/labels/reasons are not displayed here; local paired-review.json is unreviewed audit material.', '']
        for row in strata:
            lines.append(f'## {row["task"]} / {row["sampling"]}')
            lines.append(json.dumps(row, ensure_ascii=False))
        a.write_markdown(out(run) / 'report.md', '\n'.join(lines) + '\n')
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, default=r.DEFAULT_RUN)
    p.add_argument('command', choices=['prepare', 'run', 'report'])
    args = p.parse_args()
    try:
        result = {'prepare': prepare, 'run': execute, 'report': report}[args.command](active_path(args.run))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except r.CheckFailure as exc:
        p.exit(2, str(exc) + '\n')
    except Exception:
        p.exit(2, 'Stopped: invalid local material/I/O; inspect locally, no automatic retries.\n')


if __name__ == '__main__':
    main()
