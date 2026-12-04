"""Offline prepare/report; only explicit run may read credentials and POST.

Original frozen requests, run artifacts and global CNY50 stage are reused.
No retries, replacements, unfreezing, stale-lock removal or budget expansion.
Selection is fixed after ALL screening R1s, before ANY selected DeepSeek R2.
"""
import argparse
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


_spec = importlib.util.spec_from_file_location(
    'adaptive_transport', Path(__file__).with_name('multimodel_diagnostic.py'))
r = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r)

SEGMENT = 'adaptive-disagreement-v1'
QUOTE = '你就是要做实验啊，接下来的实验'
UNRESOLVED = {'SocialTC-1345--deepseek--r2': 'submitted',
              'ToxiCN-train-1106--qwen--r1': 'unknown'}
WARNINGS = {'non_verbatim_evidence', 'invalid_evidence'}
RULE = {'screening': 'all never-attempted remaining ToxiCN qwen/deepseek R1 in frozen order',
        'repeat': 'never-attempted original DeepSeek R2 only; two legal R1 labels required',
        'disagreement': 'select all comparable differing R1 labels',
        'controls': 'at most 4 equal-label cases; frozen candidate order priority; no R2 input',
        'barrier': 'finish all screening before selection and any repeat',
        'unknown': 'preserve full baseline entries and reserves; no fingerprint/alias retry',
        'qwen_r2': False, 'glm': False}


def directory(run):
    run = active_path(run)
    return run / SEGMENT


def binding(e, q, run, frozen):
    run = active_path(run)
    r.require(q is not None and e.get('run') == run_identity(run)
              and e.get('fingerprint') == r.digest(q['body'])
              and e.get('model_id') == q['body']['model']
              and e.get('phase') == q['phase']
              and e.get('frozen_sha256') == frozen,
              'Ledger entry is not bound to the original frozen request.')


def response_label(raw, q, c):
    value, issues = r.parse(raw, q, c)
    return (value['label'] if isinstance(value, dict)
            and value.get('label') in c['labels'][q['task']]
            and not (set(issues) - WARNINGS) else None)


def baseline_observations(run, c, requests, baseline):
    """Pin saved evidence as well as ledger; no reference labels or R2 selection input."""
    run = active_path(run)
    by_id = {q['id']: q for q in requests}
    observations, files = {}, {}
    for e in baseline:
        if e['status'] != 'returned':
            continue
        rid = e['request_id']
        # All returned baseline artifacts are pinned, including historical GLM.
        for folder in ('raw', 'usage', 'parsed'):
            name = f'{folder}/{rid}.json'
            files[name] = r.sha(run / name)
        q = by_id[rid]
        if q['round'] == 1 and q['alias'] in {'qwen', 'deepseek'}:
            observations[rid] = (response_label(r.read(run / 'raw' / (rid + '.json')), q, c)
                                 if e.get('usage_valid') is True else None)
    return observations, files


def make_manifest(run, c, requests, baseline):
    run = active_path(run)
    frozen = r.sha(run / 'frozen.json')
    r.require(len(baseline) == 256 and Counter(e['status'] for e in baseline)
              == Counter({'returned': 254, 'submitted': 1, 'unknown': 1}),
              'Expected original 256-entry baseline (254 returned and two preserved unresolved).')
    by_id = {q['id']: q for q in requests}
    r.require(len({e['request_id'] for e in baseline}) == len(baseline),
              'Duplicate baseline request IDs.')
    for e in baseline:
        binding(e, by_id.get(e['request_id']), run, frozen)
    unresolved = {e['request_id']: e for e in baseline if e['status'] in r.QUARANTINE}
    r.require({k: e['status'] for k, e in unresolved.items()} == UNRESOLVED,
              'Historical unresolved requests/statuses changed.')
    # Budget uses every entry, including BOTH full unknown reserves, not returned-only cost.
    ids = {e['request_id'] for e in baseline}
    screening = [q for q in requests if q['phase'] == 'remaining' and q['task'] == 'ToxiCN'
                 and q['alias'] in {'qwen', 'deepseek'} and q['round'] == 1 and q['id'] not in ids]
    candidates = [q for q in requests if q['phase'] == 'remaining' and q['task'] == 'ToxiCN'
                  and q['alias'] == 'deepseek' and q['round'] == 2 and q['id'] not in ids]
    r.require(len(screening) == 29 and Counter(q['alias'] for q in screening)
              == Counter({'qwen': 14, 'deepseek': 15}) and len(candidates) == 15,
              'Expected 29 original R1 requests and 15 eligible DeepSeek R2 candidates.')
    allowed = screening + candidates
    r.require(not any(r.quarantined(baseline, q) for q in allowed),
              'Candidate fingerprint is historically quarantined; no alias retry.')
    observations, files = baseline_observations(run, c, requests, baseline)
    return {'format_version': SEGMENT, 'authorization': QUOTE,
            'run': run_identity(run), 'phase': 'remaining', 'execution_segment': SEGMENT,
            'frozen_sha256': frozen, 'hold_sha256': r.sha(run / 'execution-hold.json'),
            'requests_sha256': r.sha(run / 'requests.json'),
            'baseline_entries': baseline, 'baseline_entries_digest': r.digest(baseline),
            'preserved_unresolved': {rid: r.digest(e) for rid, e in unresolved.items()},
            'baseline_r1_labels': observations, 'baseline_artifact_hashes': files,
            'rules': RULE, 'screening_ids': [q['id'] for q in screening],
            'repeat_candidate_priority': [q['id'] for q in candidates],
            'request_body_digests': {q['id']: r.digest(q['body']) for q in allowed},
            'stage_limit_cny': c['limits']['stage_cny'],
            'budget_note': 'Original full global entries and two unresolved reserves; no new authorization. '
                           'Public-rate estimate and operational reserve, NOT a provider hard cost guarantee.'}


def prepare(run):
    run = active_path(run)
    c, requests = r.package(run)
    with r.locked(c['global_ledger']):
        state = r.ledger(c)
        manifest = make_manifest(run, c, requests, state['entries'])
        r.budget(state['entries'], 'remaining', Decimal(0), c)
        out = directory(run)
        # Exclusive directory: never replace a pre-existing manifest, even after partial preparation.
        try:
            out.mkdir()
        except FileExistsError:
            raise r.CheckFailure('Adaptive directory already exists; never replace its manifest.') from None
        r.atomic(out / 'manifest.json', manifest)
        r.atomic(out / 'manifest-seal.json', {'sha256': r.sha(out / 'manifest.json')})
    return {'prepared': True, 'network': False, 'screening_calls': 29,
            'repeat_candidates': 15, 'controls_max': 4, 'directory': str(out)}


def load_checked(run):
    run = active_path(run)
    c, requests = r.package(run)
    out = directory(run)
    manifest = r.read(out / 'manifest.json')
    seal = r.sha(out / 'manifest.json')
    r.require(r.read(out / 'manifest-seal.json') == {'sha256': seal}, 'Manifest seal mismatch.')
    r.require(manifest == make_manifest(run, c, requests, manifest['baseline_entries']),
              'Manifest/rules/baseline artifacts/hold/frozen material changed.')
    return c, requests, manifest, seal


def new_ok(e):
    return (e.get('status') == 'returned' and e.get('usage_valid') is True
            and not (set(e.get('issues', [])) - WARNINGS))


def observed_labels(run, c, requests, manifest, entries):
    """ONLY R1 artifacts are read here; never read a repeat outcome for selection."""
    run = active_path(run)
    labels = dict(manifest['baseline_r1_labels'])
    by_id = {q['id']: q for q in requests}
    for e in entries[256:]:
        if e.get('adaptive_stage') != 'screening' or not new_ok(e):
            continue
        q = by_id[e['request_id']]
        raw = r.read(run / 'raw' / (q['id'] + '.json'))
        r.require(r.digest(raw) == e.get('response_digest'), 'Screening response audit mismatch.')
        labels[q['id']] = response_label(raw, q, c)
    return labels


def selection(run, c, requests, manifest, seal, entries):
    run = active_path(run)
    r.require([e['request_id'] for e in entries[256:] if e.get('adaptive_stage') == 'screening']
              == manifest['screening_ids'], 'Screening barrier incomplete; cannot select repeat.')
    labels = observed_labels(run, c, requests, manifest, entries)
    by_id = {q['id']: q for q in requests}
    rows, selected, controls = [], [], 0
    for priority, rid in enumerate(manifest['repeat_candidate_priority']):
        q = by_id[rid]
        cid = q['case_id']
        a, b = (labels.get(f'{cid}--{alias}--r1') for alias in ('qwen', 'deepseek'))
        kind = 'uncomparable' if a is None or b is None else 'disagreement' if a != b else 'agreement'
        chosen = kind == 'disagreement' or (kind == 'agreement' and controls < 4)
        if kind == 'agreement' and chosen:
            controls += 1
        if chosen:
            selected.append(rid)
        rows.append({'case_id': cid, 'request_id': rid, 'priority': priority,
                     'r1_labels': {'qwen': a, 'deepseek': b}, 'classification': kind,
                     'selected': chosen, 'role': ('control' if kind == 'agreement' else kind) if chosen else None})
    return {'format_version': SEGMENT + '-selection', 'manifest_sha256': seal,
            'screening_entry_digests': {e['request_id']: r.digest(e) for e in entries[256:]
                                        if e.get('adaptive_stage') == 'screening'},
            'rule': RULE, 'rows': rows, 'selected_request_ids': selected,
            'note': 'Selection uses R1 only. Conditional selected-sample proportions are not population rates.'}


def validate_state(run, c, requests, manifest, seal, state, allow_failure=False):
    run = active_path(run)
    entries = state['entries']
    r.require(len(entries) >= 256 and r.digest(entries[:256]) == manifest['baseline_entries_digest'],
              'Full baseline entries changed, including historical unknown reserves.')
    by_id = {q['id']: q for q in requests}
    r.require(len({e['request_id'] for e in entries}) == len(entries), 'Duplicate request IDs; no retry.')
    tail = entries[256:]
    screen, repeat = [], []
    for e in tail:
        binding(e, by_id.get(e['request_id']), run, manifest['frozen_sha256'])
        r.require(e.get('execution_segment') == SEGMENT and e.get('adaptive_manifest_sha256') == seal
                  and e.get('phase') == 'remaining', 'Unexpected post-baseline entry/segment.')
        if not allow_failure:
            r.require(new_ok(e), 'New segment failure/unknown: automatic restart forbidden.')
        stage = e.get('adaptive_stage')
        r.require(stage in {'screening', 'repeat'}, 'Invalid adaptive stage.')
        r.require(stage != 'screening' or not repeat, 'Screening cannot follow repeat.')
        (screen if stage == 'screening' else repeat).append(e)
        if new_ok(e):
            for folder, field in [('raw', 'response_digest'), ('usage', 'usage_digest'), ('parsed', 'parsed_digest')]:
                r.require(r.digest(r.read(run / folder / (e['request_id'] + '.json'))) == e.get(field),
                          'New segment artifact digest mismatch.')
    r.require([e['request_id'] for e in screen] == manifest['screening_ids'][:len(screen)],
              'Screening order/request mismatch.')
    audit_path = directory(run) / 'selection.json'
    if audit_path.exists():
        expected = selection(run, c, requests, manifest, seal, entries)
        r.require(r.read(audit_path) == expected, 'Dynamic selection audit changed; no reselection.')
        r.require([e['request_id'] for e in repeat] == expected['selected_request_ids'][:len(repeat)],
                  'Repeat order/request mismatch.')
        r.require(all(e.get('selection_digest') == r.digest(expected) for e in repeat),
                  'Repeat selection binding mismatch.')
    else:
        r.require(not repeat, 'Repeat attempted without durable selection audit.')


def guard(run, manifest_sha, expected_entries):
    run = active_path(run)
    c, requests, manifest, seal = load_checked(run)
    r.require(seal == manifest_sha, 'Manifest changed during execution.')
    state = r.ledger(c)
    r.require(state['entries'] == expected_entries, 'Global entries changed outside this invocation.')
    validate_state(run, c, requests, manifest, seal, state)
    return c, requests, manifest, state


def stopped(run):
    run = active_path(run)
    return (run / 'stop-after-current.json').exists()


def submit(run, c, q, state, seal, stage, audit, key):
    run = active_path(run)
    entries = state['entries']
    r.require(not r.attempted(entries, run, q) and not r.quarantined(entries, q),
              'Attempted or quarantined fingerprint; no retry or alias replacement.')
    model = next(m for m in c['models'] if m['alias'] == q['alias'])
    r.require(q['phase'] == 'remaining' and q['task'] == 'ToxiCN'
              and (q['alias'] in {'qwen', 'deepseek'} and q['round'] == 1 if stage == 'screening'
                   else q['alias'] == 'deepseek' and q['round'] == 2)
              and q['body']['max_tokens'] == 2048, 'Only original screening/DeepSeek repeat allowed.')
    amount = r.reserve(q, model)
    r.budget(entries, 'remaining', amount, c)
    if stopped(run):
        return key, False
    if key is None:
        key = r.secret(c)  # Only explicit run reaches this, after lock and all offline validation.
    # Revalidate AFTER credential read too: stop/hold/manifest changes cannot sneak in here.
    guard(run, seal, entries)
    if stopped(run):
        return key, False
    e = {'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY',
         'run': run_identity(run), 'request_id': q['id'], 'fingerprint': r.digest(q['body']),
         'model_id': model['id'], 'phase': 'remaining', 'status': 'submitted',
         'reserve_cny': str(amount), 'cost_cny': None, 'submitted_at_utc': r.utcnow(),
         'returned_at_utc': None, 'failed_at_utc': None,
         'frozen_sha256': r.sha(run / 'frozen.json'), 'valid': False, 'usage_valid': False,
         'execution_segment': SEGMENT, 'adaptive_stage': stage, 'adaptive_manifest_sha256': seal}
    if audit is not None:
        e['selection_digest'] = r.digest(audit)
    entries.append(e)
    r.atomic(Path(c['global_ledger']), state)  # Durable submitted + full reserve BEFORE POST.
    try:
        raw = r.http_json(q['body'], key)
    except r.NetworkFailure as exc:
        e.update(status='explicit_failed' if exc.metadata.get('http_status') in r.EXPLICIT else 'unknown',
                 issues=['transport_failure'], failed_at_utc=r.utcnow())
        if exc.metadata.get('http_status') is not None:
            e['returned_at_utc'] = e['failed_at_utc']
        r.atomic(run / 'errors' / (q['id'] + '.json'), exc.metadata)
        r.atomic(Path(c['global_ledger']), state)
        raise r.CheckFailure('New HTTP/transport failure: stopped, no retry.') from None
    e['returned_at_utc'] = r.utcnow()
    r.atomic(Path(c['global_ledger']), state)  # Persist receipt while still quarantined.
    raw = r.clean(raw)
    usage = raw.get('usage') if isinstance(raw, dict) else None
    value, issues = r.parse(raw, q, c)
    parsed = {'value': value, 'issues': issues}
    for folder, payload, field in [('raw', raw, 'response_digest'), ('usage', usage, 'usage_digest'),
                                   ('parsed', parsed, 'parsed_digest')]:
        r.atomic(run / folder / (q['id'] + '.json'), payload)
        e[field] = r.digest(payload)
    issues = list(issues)  # Keep parser-only issues in parsed artifact; audit anomalies in ledger.
    try:
        charge = r.cost(usage, model)
    except r.CheckFailure:
        e.update(status='unknown', issues=issues + ['missing_usage'])
    else:
        details = usage.get('completion_tokens_details')
        reasoning = details.get('reasoning_tokens') if isinstance(details, dict) else None
        if type(reasoning) is not int or reasoning != 0:
            issues.append('reasoning_tokens_not_explicit_int_zero')
        if usage['completion_tokens'] > 2048 or usage['completion_tokens'] > model['max_billable_tokens']:
            issues.append('completion_cap_exceeded')
        if charge > amount:
            issues.append('reserve_exceeded')
        e.update(status='returned', cost_cny=str(charge), usage_valid=True, issues=issues, valid=not issues)
    e['updated_at_utc'] = r.utcnow()
    if not new_ok(e):
        e['failed_at_utc'] = e['updated_at_utc']
    r.atomic(Path(c['global_ledger']), state)
    r.require(new_ok(e), 'New validation/usage anomaly: stopped, restart forbidden.')
    r.budget(entries, 'remaining', Decimal(0), c)
    return key, True


def execute(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load_checked(run)
        state = r.ledger(c)
        validate_state(run, c, requests, manifest, seal, state)
        r.budget(state['entries'], 'remaining', Decimal(0), c)
        r.require(r.read(run / 'preflight.json')['frozen_sha256'] == manifest['frozen_sha256'],
                  'Original preflight missing/stale.')
        by_id = {q['id']: q for q in requests}
        key = None
        for rid in manifest['screening_ids']:
            if stopped(run):
                return {'stopped': True, 'network_calls_this_run': 'see ledger'}
            if r.attempted(state['entries'], run, by_id[rid]):
                continue
            c, requests, manifest, state = guard(run, seal, state['entries'])
            key, sent = submit(run, c, by_id[rid], state, seal, 'screening', None, key)
            if not sent:
                return {'stopped': True}
        if stopped(run):
            return {'stopped': True}
        c, requests, manifest, state = guard(run, seal, state['entries'])
        audit = selection(run, c, requests, manifest, seal, state['entries'])
        audit_path = directory(run) / 'selection.json'
        if not audit_path.exists():
            r.atomic(audit_path, audit)  # Separate dynamic audit; NEVER change manifest.
        r.require(r.read(audit_path) == audit, 'Selection changed.')
        for rid in audit['selected_request_ids']:
            if stopped(run):
                return {'stopped': True}
            if r.attempted(state['entries'], run, by_id[rid]):
                continue
            c, requests, manifest, state = guard(run, seal, state['entries'])
            key, sent = submit(run, c, by_id[rid], state, seal, 'repeat', audit, key)
            if not sent:
                return {'stopped': True}
        return {'complete': True, 'screening_calls': 29, 'repeat_calls': len(audit['selected_request_ids']),
                'distinct_screened_questions': len({by_id[x]['case_id'] for x in manifest['screening_ids']})}


def rate(n, d):
    return {'numerator': n, 'denominator': d, 'rate': n / d if d else None}


def summarize(run, c, requests, manifest, entries, labels, selected=None, case_ids=None):
    """Aggregate only: do not expose case texts, IDs or labels in reports."""
    run = active_path(run)
    cases = {x['id']: x for x in r.read(run / 'cases.json')}
    by_id = {q['id']: q for q in requests}
    rows = []
    for sampling in ('random', 'boundary'):
        group = [x for x in cases.values() if x['task'] == 'ToxiCN' and x['sampling_type'] == sampling
                 and (case_ids is None or x['id'] in case_ids)]
        paired = [(labels.get(f'{x["id"]}--qwen--r1'), labels.get(f'{x["id"]}--deepseek--r1')) for x in group]
        paired = [(a, b) for a, b in paired if a is not None and b is not None]
        row = {'sampling': sampling, 'distinct_questions': len(group),
               'r1_disagreement': rate(sum(a != b for a, b in paired), len(paired)),
               'r1_uncomparable_questions': len(group) - len(paired)}
        if selected is not None:
            for role in ('disagreement', 'control'):
                chosen = [x for x in selected['rows'] if x['selected'] and x['role'] == role
                          and cases[x['case_id']]['sampling_type'] == sampling]
                pairs = []
                for x in chosen:
                    e = next((e for e in entries[256:] if e['request_id'] == x['request_id'] and new_ok(e)), None)
                    if e:
                        q = by_id[x['request_id']]
                        b = response_label(r.read(run / 'raw' / (q['id'] + '.json')), q, c)
                        if b is not None:
                            pairs.append((x['r1_labels']['deepseek'], b))
                row[role] = {'selected_questions': len(chosen),
                             'selected_ds_r1_r2_change': rate(sum(a != b for a, b in pairs), len(pairs))}
        rows.append(row)
    return rows


def report(run):
    run = active_path(run)
    c, _ = r.package(run)
    with r.locked(c['global_ledger']):
        c, requests, manifest, seal = load_checked(run)
        state = r.ledger(c)
        # Report may diagnose a failed segment, but never permit its restart.
        validate_state(run, c, requests, manifest, seal, state, allow_failure=True)
        entries = state['entries']
        tail = entries[256:]
        labels = observed_labels(run, c, requests, manifest, entries)
        path = directory(run) / 'selection.json'
        audit = r.read(path) if path.exists() else None
        by_id = {q['id']: q for q in requests}
        stage_calls = {stage: sum(e.get('adaptive_stage') == stage for e in tail) for stage in ('screening', 'repeat')}
        result = {'segment': SEGMENT, 'network': False, 'manifest_sha256': seal,
                  'baseline_entries_digest': manifest['baseline_entries_digest'],
                  'preserved_unresolved_digests': manifest['preserved_unresolved'],
                  'baseline': {'calls': 256, 'statuses': dict(Counter(e['status'] for e in entries[:256])),
                               'distinct_questions': len({by_id[e['request_id']]['case_id'] for e in entries[:256]}),
                               'toxicn_r1_strata': summarize(run, c, requests, manifest, entries[:256], manifest['baseline_r1_labels'])},
                  'stage_calls': stage_calls, 'new_calls': len(tail),
                  'new_distinct_questions': len({by_id[e['request_id']]['case_id'] for e in tail}),
                  'new_statuses': dict(Counter(e['status'] for e in tail)),
                  'new_issues': dict(Counter(i for e in tail for i in e.get('issues', []))),
                  'restart_blocked_by_new_failure': any(not new_ok(e) for e in tail),
                  'screening_complete': stage_calls['screening'] == len(manifest['screening_ids']) and all(new_ok(e) for e in tail if e['adaptive_stage'] == 'screening'),
                  'selection_saved': audit is not None,
                  'selected_repeat_questions': len(audit['selected_request_ids']) if audit else None,
                  'prospective_new_screening_strata': summarize(
                      run, c, requests, manifest, entries, labels, audit,
                      case_ids={by_id[rid]['case_id'] for rid in manifest['screening_ids']}),
                  'cumulative_toxicn_r1_and_selected_repeat_strata': summarize(run, c, requests, manifest, entries, labels, audit),
                  'global_exposure_cny': str(sum((r.exposure(e) for e in entries), Decimal(0))),
                  'unresolved_reserve_cny': str(sum((r.number(e['reserve_cny']) for e in entries if e.get('cost_cny') is None), Decimal(0))),
                  'stage_limit_cny': c['limits']['stage_cny'], 'hold_preserved': True,
                  'interpretation': 'Selected DeepSeek R1-R2 change is conditional on R1 selection, NOT a population rate. '
                                    'random and boundary are separate; repeats are not independent questions. '
                                    'Empty/illegal/missing R1 is not agreement. Evidence warnings are retained. '
                                    'Operational reserves/public-rate estimates are not settled bills or hard cost guarantees.'}
        r.atomic(directory(run) / 'report.json', result)
        lines = ['# Adaptive disagreement experiment', '',
                 '离线报告；GLM hold和两条历史未知完整保留；无Qwen R2、无重试。',
                 f'基线调用 {256}；本段调用 {len(tail)}；本段不同题目 {result["new_distinct_questions"]}。',
                 f'筛查调用 {stage_calls["screening"]}/29；复测调用 {stage_calls["repeat"]}；选择审计已保存 {audit is not None}。',
                 f'全账本管理敞口 CNY {result["global_exposure_cny"]}；未决完整预留 CNY {result["unresolved_reserve_cny"]}；原阶段上限 CNY {c["limits"]["stage_cny"]}。',
                 f'本段异常禁止重启 {result["restart_blocked_by_new_failure"]}。', '',
                 '下列每行分别为 random / boundary 层；合法可比R1作分母，空答/非法/缺失不算一致。',
                 'DeepSeek R1-R2变化仅为选中后的条件比例，不是总体比例；重复不是独立新题。',
                 '费用是公开费率估计及管理预留，不是实扣或硬费用保证。病例文本与逐题答案不展示，以保留审核。', '']
        for stage, rows in [('baseline (cumulative 30 ToxiCN diagnostic questions)', result['baseline']['toxicn_r1_strata']),
                            ('prospective new screening cohort (15 questions, at most 14 comparable)', result['prospective_new_screening_strata']),
                            ('cumulative ToxiCN / selected repeat', result['cumulative_toxicn_r1_and_selected_repeat_strata'])]:
            lines.append('## ' + stage)
            for row in rows:
                stat = row['r1_disagreement']
                lines.append(f'- {row["sampling"]} R1分歧 {stat["numerator"]}/{stat["denominator"]}；不可比 {row["r1_uncomparable_questions"]}。')
                for role in ('disagreement', 'control'):
                    if role in row:
                        stat = row[role]['selected_ds_r1_r2_change']
                        lines.append(f'  - {role} 选中 {row[role]["selected_questions"]}题；DS R1-R2变化 {stat["numerator"]}/{stat["denominator"]}（条件比例）。')
        # atomic() also provides fsync+replace for markdown, via a temporary JSON-free writer below.
        write_markdown(directory(run) / 'report.md', '\n'.join(lines) + '\n')
    return result


def write_markdown(path, text):
    import os
    import tempfile
    fd, name = tempfile.mkstemp(prefix='.adaptive-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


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
        p.exit(2, 'Stopped: local material or I/O failure; inspect locally, never auto-retry.\n')


if __name__ == '__main__':
    main()
