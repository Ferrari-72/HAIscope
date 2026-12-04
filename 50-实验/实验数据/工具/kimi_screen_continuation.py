"""Only the 35 never-submitted formal Kimi requests; offline prepare/report, explicit run.
The failed original segment stays sealed and restart-blocked. No retries or new sanity.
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


_spec = importlib.util.spec_from_file_location('continuation_historical_kimi', Path(__file__).with_name('kimi_model_screening.py'))
k = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(k)
# Do NOT mutate k.x: its historical make_manifest still requires exactly 327.
x = k.module('continuation_isolated_third')
r = x.r
a = x.a
r.parse = k.parse
SEGMENT = 'kimi-screen-continuation-v1'
BASELINE_COUNT = 358
QUOTE = '继续测'
EXPECTED_STATUSES = {'returned': 356, 'submitted': 1, 'unknown': 1}
x.SEGMENT = SEGMENT
x.BASELINE_COUNT = BASELINE_COUNT
x.EXPECTED_STATUSES = EXPECTED_STATUSES


def original(run, baseline):
    """Validate the old 327 contract, all 31 attempts, including failed artifacts."""
    run = active_path(run)
    c, requests, manifest, seal = k.load(run)
    r.require(len(baseline) == BASELINE_COUNT and Counter(e['status'] for e in baseline) == Counter(EXPECTED_STATUSES),
              'Expected the complete 358-entry baseline.')
    r.require(baseline[:327] == manifest['baseline_entries'], 'Original 327-entry baseline changed.')
    k.validate(run, manifest, seal, {'entries': baseline}, diagnostic=True)
    tail = baseline[327:]
    r.require(len(tail) == 31 and sum(a.new_ok(e) for e in tail) == 30
              and tail[-1]['request_id'] == 'SocialTC-0072--kimi--r1'
              and tail[-1]['issues'] == ['truncation', 'invalid_json'], 'Original Kimi stop boundary changed.')
    r.require(all(e['phase'] == ('sanity' if i < 6 else 'remaining') for i, e in enumerate(tail)),
              'Original six sanity/25 formal ordering changed.')
    pins = dict(manifest['baseline_artifact_hashes'])
    pins.update(manifest['prior_segment_seals'])
    for name in ('seal.json', 'manifest.json', 'model-config.json', 'requests.json'):
        path = k.out(run) / name
        pins[path.relative_to(run).as_posix()] = r.sha(path)
    for e, job in zip(tail, manifest['jobs']):
        payloads = {}
        for kind in ('raw', 'usage', 'parsed'):
            path = k.out(run) / kind / (e['request_id'] + '.json')
            value = r.read(path)
            r.require(r.digest(value) == e.get(kind + '_digest'), 'Original Kimi artifact/ledger digest changed.')
            pins[path.relative_to(run).as_posix()] = r.sha(path)
            payloads[kind] = value
        raw, usage = payloads['raw'], payloads['usage']
        value, issues = r.parse(raw, job['request'], c)
        # parsed issues are parser output, not the later ledger-only usage checks.
        r.require(r.clean(raw) == raw and raw.get('usage') == usage
                  and payloads['parsed'] == {'value': value, 'issues': issues},
                  'Original Kimi cleaned raw/usage/parser binding changed.')
        r.require(x.reasoning_ok(usage, manifest['model_configuration'])
                  and usage['completion_tokens'] <= 2048
                  and r.cost(usage, manifest['model_configuration']['model']) == r.number(e['cost_cny'])
                  and e.get('usage_valid') is True and e.get('valid') == (not issues)
                  and e.get('issues') == issues, 'Original Kimi usage/validation changed.')
    return manifest, pins


def make_manifest(run, c, requests, baseline, verified):
    run = active_path(run)
    prior, pins = original(run, baseline)
    r.require(verified == prior['model_configuration'], 'Continuation must use the identical sealed Kimi configuration.')
    k.model_config(verified, c)
    r.require(verified.get('reasoning_details_required') is True
              and verified.get('reasoning_details_policy') == 'explicit_zero', 'Strict integer zero reasoning required.')
    attempted = {e['request_id'] for e in baseline}
    r.require(len(attempted) == len(baseline), 'Duplicate baseline IDs.')
    jobs = [copy.deepcopy(j) for j in prior['jobs']
            if j['request']['phase'] == 'remaining' and j['request']['id'] not in attempted]
    r.require(len(jobs) == 35 and all(not r.attempted(baseline, run, j['request'])
                                   and not r.quarantined(baseline, j['request']) for j in jobs),
              'Only the 35 never-attempted original formal requests are allowed.')
    return {'format_version': SEGMENT, 'run': run_identity(run), 'authorization': QUOTE,
            'source_authorization': k.QUOTE, 'authorization_scope': 'Only 35 unsubmitted original formal requests; exclude failure, no retry, no parameter changes.',
            'model_configuration': verified, 'frozen_sha256': r.sha(run / 'frozen.json'),
            'hold_sha256': r.sha(run / 'execution-hold.json'), 'original_requests_sha256': r.sha(run / 'requests.json'),
            'baseline_entries': copy.deepcopy(baseline), 'baseline_entries_digest': r.digest(baseline),
            'baseline_artifact_hashes': pins, 'jobs': jobs, 'stage_limit_cny': c['limits']['stage_cny'],
            'policy': 'Original Kimi remains restart-blocked. New failures forbid restart; full global/stage reserve before every POST; no sanity or retries.'}


x.make_manifest = make_manifest
out = x.out
load = x.load
_base_validate = x.validate


def validate(run, manifest, seal, state, diagnostic=False):
    run = active_path(run)
    r.require(len(state['entries']) <= BASELINE_COUNT + len(manifest['jobs']),
              'Unexpected continuation entries beyond the frozen 35 jobs.')
    return _base_validate(run, manifest, seal, state, diagnostic=diagnostic)


x.validate = validate


def prepare(run, config_path=None):
    run = active_path(run)
    result = x.prepare(run, config_path or (k.out(run) / 'model-config.json'))
    return dict(result, sanity_calls=0, screen_calls=35)


def execute(run, phase='remaining', limit=None):
    run = active_path(run)
    r.require(phase == 'remaining', 'Continuation has no sanity requests.')
    r.require(limit is None or (type(limit) is int and limit > 0), 'Invalid request limit.')
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, _, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, manifest, seal, state)
        jobs = manifest['jobs'] if limit is None else manifest['jobs'][:limit]
        x.check_budget(c, manifest['model_configuration'], state['entries'], jobs)
        r.require(r.read(run / 'preflight.json')['frozen_sha256'] == manifest['frozen_sha256'], 'Original preflight stale.')
        key, sent_count = None, 0
        for job in jobs:
            if a.stopped(run):
                return {'stopped': True, 'sent': sent_count}
            if r.attempted(state['entries'], run, job['request']):
                continue
            c, manifest, state = x.guard(run, seal, state['entries'])
            key, sent = x.submit(run, c, manifest, job, state, seal, key)
            if not sent:
                return {'stopped': True, 'sent': sent_count}
            sent_count += 1
    return {'stage_complete': 'remaining', 'sent': sent_count, 'screen_calls': 35, 'sanity_calls': 0}


def report(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load(run)
        state = r.ledger(c)
        validate(run, manifest, seal, state, diagnostic=True)
        es = state['entries']
        by_id = {e['request_id']: e for e in es}
        prior = r.read(k.out(run) / 'manifest.json')
        formal = [j['request'] for j in prior['jobs'] if j['request']['phase'] == 'remaining']
        originals = {q['id']: q for q in requests}
        alias = manifest['model_configuration']['model']['alias']
        observed, paired = {}, []
        for q in formal:
            answers = {}
            for who in ('qwen', 'deepseek', alias):
                rid = f'{q["case_id"]}--{who}--r1'
                e = by_id.get(rid)
                if not e or e['status'] != 'returned' or e.get('usage_valid') is not True:
                    continue
                if who == alias and not a.new_ok(e):
                    continue
                request = q if who == alias else originals[rid]
                folder = (out(run) if e.get('execution_segment') == SEGMENT else k.out(run)) if who == alias else run
                raw = r.read(folder / 'raw' / (rid + '.json'))
                answer = a.response_label(raw, request, c)
                if answer is not None:
                    observed[(q['case_id'], who)] = answer
                    answers[who] = r.parse(raw, request, c)[0]
            paired.append({'case_id': q['case_id'], 'task': q['task'], 'answers': answers, 'review_status': 'unreviewed'})
        sampling = {v['id']: v['sampling_type'] for v in r.read(run / 'cases.json')}
        strata = []
        for task in r.TASKS:
            for layer in ('random', 'boundary'):
                group = [q for q in formal if q['task'] == task and sampling[q['case_id']] == layer]
                row = {'task': task, 'sampling': layer, 'formal_distinct_questions': len(group),
                       'legal_coverage': {who: sum((q['case_id'], who) in observed for q in group) for who in ('qwen', 'deepseek', alias)}}
                for who in ('qwen', 'deepseek'):
                    pairs = [(observed.get((q['case_id'], who)), observed.get((q['case_id'], alias))) for q in group]
                    pairs = [(v, w) for v, w in pairs if v is not None and w is not None]
                    row[who + '_vs_new'] = a.rate(sum(v != w for v, w in pairs), len(pairs))
                triples = [[observed.get((q['case_id'], who)) for who in ('qwen', 'deepseek', alias)] for q in group]
                triples = [vs for vs in triples if all(v is not None for v in vs)]
                row['trio_disagreement'] = a.rate(sum(len(set(vs)) > 1 for vs in triples), len(triples))
                strata.append(row)
        tail = es[BASELINE_COUNT:]
        kimi_entries = es[327:]
        result = {'segment': SEGMENT, 'network': False, 'alias': alias, 'baseline_calls': BASELINE_COUNT,
                  'baseline_entries_digest': manifest['baseline_entries_digest'], 'new_calls': len(tail),
                  'stage_calls': dict(Counter(e['phase'] for e in tail)),
                  'new_statuses': dict(Counter(e['status'] for e in tail)),
                  'new_issues': dict(Counter(issue for e in tail for issue in e.get('issues', []))),
                  'new_estimated_cost_cny': str(sum((r.number(e['cost_cny']) for e in tail if e.get('cost_cny') is not None), Decimal(0))),
                  'restart_blocked': any(not a.new_ok(e) for e in tail), 'original_segment_restart_blocked': True,
                  'kimi_calls': len(kimi_entries), 'kimi_issues': dict(Counter(issue for e in kimi_entries for issue in e.get('issues', []))),
                  'global_statuses': dict(Counter(e['status'] for e in es)),
                  'global_segment_calls': dict(Counter(e.get('execution_segment', 'original') for e in es)),
                  'global_exposure_cny': str(sum((r.exposure(e) for e in es), Decimal(0))),
                  'estimated_returned_cost_cny': str(sum((r.number(e['cost_cny']) for e in es if e.get('cost_cny') is not None), Decimal(0))),
                  'unresolved_reserve_cny': str(sum((r.number(e['reserve_cny']) for e in es if e.get('cost_cny') is None), Decimal(0))),
                  'strata': strata, 'interpretation': 'All 60 original formal questions; original Qwen/DeepSeek R1 only. Kimi original 24 valid formal plus continuation; failed 0072 retained, excluded from legal pair/trio denominators. Sanity excluded; random/boundary separate. No GLM gate replacement or correctness claim; materials unreviewed, estimates not settled bills.'}
        r.atomic(out(run) / 'paired-review.json', {'status': 'unreviewed', 'pairs': paired})
        r.atomic(out(run) / 'report.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=r.DEFAULT_RUN)
    sub = parser.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--model-config', type=Path)
    run_parser = sub.add_parser('run')
    run_parser.add_argument('--limit', type=int)
    sub.add_parser('report')
    args = parser.parse_args()
    try:
        run = active_path(args.run)
        result = prepare(run, args.model_config) if args.command == 'prepare' else report(run) if args.command == 'report' else execute(run, limit=args.limit)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (r.CheckFailure, k.r.CheckFailure, k.old.r.CheckFailure) as exc:
        parser.exit(2, str(exc) + '\n')
    except Exception:
        parser.exit(2, 'Stopped: invalid local material/I/O; inspect locally, never retry automatically.\n')


if __name__ == '__main__':
    main()
