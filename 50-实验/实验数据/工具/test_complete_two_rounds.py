"""Synthetic files and mocked transport only; never production writes or keys."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('complete', Path(__file__).with_name('complete_two_rounds.py'))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)


def synthetic_config(run):
    stamp = x.r.utcnow()
    return {'global_ledger': str(run/'ledger.json'), 'provider': 'siliconflow', 'currency': 'CNY',
            'pricing_checked_at': stamp, 'pricing_confirmed': True,
            'reasoning_billing_confirmed': True, 'currency_confirmed': True,
            'reserves_confirmed': True, 'models_confirmed': True,
            'limits': {'stage_cny': '50', 'stop_cny': '450'},
            'fx': {'confirmed': True, 'cny_per_usd': '7', 'source': 'synthetic', 'checked_at': stamp},
            'labels': {'ToxiCN': ['有毒', '无毒']},
            'models': [{'alias': 'qwen', 'id': 'synthetic/qwen',
                        'parameters': {'max_tokens': 2048, 'enable_thinking': False},
                        'billing_bound_type': 'reasoning', 'billing_bounds_confirmed': True,
                        'billing_bounds_source': 'synthetic', 'max_reasoning_tokens': 0,
                        'max_billable_tokens': 2048, 'per_call_reserve_cny': '1',
                        'rates': dict.fromkeys(('input', 'output', 'cache_read', 'cache_write'), '1')}]}


class CompletionTests(unittest.TestCase):
    def test_select_blocks_cross_case_truncation_fingerprint(self):
        cases = [{'id': 'new', 'sampling_type': 'random'}]
        sources, entries = {}, []
        for alias in x.ALIASES:
            q = {'id': f'new--{alias}--r1', 'case_id': 'new', 'alias': alias,
                 'round': 1, 'body': {'model': alias, 'messages': ['same text']}}
            sources[q['id']] = (q, Path('.'))
            entries.append({'request_id': q['id'], 'status': 'returned', 'usage_valid': True,
                            'issues': [], 'fingerprint': x.r.digest(q['body'])})
        entries.insert(0, dict(entries[0], request_id='old--qwen--r1',
                               issues=['truncation', 'invalid_json']))
        before = copy.deepcopy((sources, entries))
        jobs, blocked = x.select(cases, sources, entries)
        self.assertEqual([q['alias'] for q in jobs], ['deepseek', 'kimi'])
        self.assertEqual([b['alias'] for b in blocked], ['qwen'])
        self.assertEqual((sources, entries), before)

    def test_submit_blocks_cross_case_truncation_before_reservation(self):
        q = {'id': 'new--qwen--r2', 'alias': 'qwen', 'body': {'model': 'qwen'}}
        state = {'entries': [{'request_id': 'old--qwen--r1', 'status': 'returned',
                             'usage_valid': True, 'issues': ['truncation'],
                             'fingerprint': x.r.digest(q['body'])}]}
        before = copy.deepcopy(state)
        with patch.object(x.r, 'reserve', side_effect=AssertionError('Truncated body reached reservation')) as reserve:
            with self.assertRaises(x.r.CheckFailure):
                x.submit(Path('synthetic'), {'models': [{'alias': 'qwen'}]}, q, state, 'seal', 'synthetic-key')
            reserve.assert_not_called()
        self.assertEqual(state, before)

    def test_detects_reasoning_inside_json_encoded_content(self):
        for extra in ({'reasoning_content': 'SYNTHETIC_SECRET'},
                      {'extra': [{'reasoning_content': 'SYNTHETIC_SECRET'}]},
                      {'reasoning_content': ''}):
            with self.subTest(extra=extra):
                raw = {'choices': [{'message': {'content': json.dumps(dict(label='无毒', **extra))}}]}
                self.assertTrue(x.has_reasoning(raw))

    def test_submit_never_persists_json_encoded_reasoning(self):
        for extra in ({'reasoning_content': 'SYNTHETIC_SECRET'},
                      {'extra': [{'reasoning_content': 'SYNTHETIC_SECRET'}]}):
            with self.subTest(extra=extra), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                c = synthetic_config(run)
                q = {'id': 'new--qwen--r2', 'alias': 'qwen', 'task': 'ToxiCN', 'text': '原文',
                     'body': {'model': 'synthetic/qwen'}}
                state = {'entries': []}
                answer = dict(label='无毒', target='无', reason='说明', evidence=['原文'], **extra)
                raw = {'model': 'synthetic/qwen',
                       'usage': {'prompt_tokens': 1, 'completion_tokens': 1, 'total_tokens': 2,
                                 'completion_tokens_details': {'reasoning_tokens': 0}},
                       'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(answer)}}]}
                before = copy.deepcopy(raw)
                with patch.object(x, 'guard'), patch.object(x, 'stopped', return_value=False), \
                     patch.object(x.r, 'sha', return_value='synthetic'), \
                     patch.object(x.r, 'http_json', return_value=raw):
                    with self.assertRaises(x.r.CheckFailure):
                        x.submit(run, c, q, state, 'seal', 'synthetic-key')
                for kind in ('raw', 'usage', 'parsed'):
                    payload = x.r.read(x.out(run)/kind/(q['id']+'.json'))
                    saved = json.dumps(payload['value'] if kind == 'parsed' else payload)
                    self.assertNotIn('reasoning_content', saved)
                    self.assertNotIn('SYNTHETIC_SECRET', saved)
                saved_raw = x.r.read(x.out(run)/'raw'/(q['id']+'.json'))
                self.assertEqual(json.loads(saved_raw['choices'][0]['message']['content'])['label'], '无毒')
                parsed = x.r.read(x.out(run)/'parsed'/(q['id']+'.json'))
                self.assertEqual(parsed['value']['reason'], '说明')
                self.assertIn('unexpected_reasoning_content', state['entries'][0]['issues'])
                self.assertFalse(x.acceptable(state['entries'][0]))
                self.assertEqual(raw, before)

    def test_only_missing_rounds_and_no_failed_or_unknown_body_retry(self):
        cases = [{'id': str(i), 'sampling_type': 'random'} for i in range(4)]
        sources, entries = {}, []
        for case in cases:
            for alias in x.ALIASES:
                for n in (1, 2):
                    q = {'id': f'{case["id"]}--{alias}--r{n}', 'case_id': case['id'],
                         'alias': alias, 'round': n, 'body': {'model': alias, 'messages': [case['id']]}}
                    sources[q['id']] = (q, Path('.'))
                e = {'request_id': f'{case["id"]}--{alias}--r1', 'status': 'returned',
                     'fingerprint': x.r.digest(q['body']), 'usage_valid': True, 'issues': []}
                entries.append(e)
        entries.append(dict(entries[0], request_id='0--qwen--r2'))
        entries[3].update(status='unknown')
        entries[6].update(issues=['truncation'])
        before = copy.deepcopy((sources, entries))
        jobs, blocked = x.select(cases, sources, entries)
        ids = [q['id'] for q in jobs]
        self.assertEqual(len(jobs), 9)
        self.assertNotIn('0--qwen--r2', ids)
        self.assertNotIn('1--qwen--r2', ids)
        self.assertNotIn('2--qwen--r2', ids)
        self.assertEqual(len(blocked), 2)
        self.assertEqual((sources, entries), before)

    def test_network_sees_durable_reservation_and_failure_blocks_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            c = {'global_ledger': str(run/'ledger.json'), 'models': [{'alias':'qwen'}]}
            q = {'id':'one--qwen--r2','alias':'qwen','body':{'model':'qwen'}}
            manifest = {'baseline_entries': [], 'jobs':[q]}
            state = {'entries':[]}
            x.r.atomic(Path(c['global_ledger']), state)
            def fail(body, key):
                saved = x.r.read(Path(c['global_ledger']))['entries']
                self.assertEqual(saved[-1]['status'], 'submitted')
                self.assertEqual(saved[-1]['reserve_cny'], '1')
                raise x.r.NetworkFailure({'type':'timeout','http_status':None})
            with patch.object(x,'guard',return_value=(c, manifest, state)), \
                 patch.object(x.r,'reserve',return_value=x.r.number(1)), \
                 patch.object(x.r,'budget'), patch.object(x.r,'sha',return_value='frozen'), \
                 patch.object(x.r,'http_json',side_effect=fail) as http:
                with self.assertRaises(x.r.CheckFailure):
                    x.submit(run,c,q,state,'seal','synthetic-key')
                self.assertEqual(x.r.read(Path(c['global_ledger']))['entries'][0]['status'], 'unknown')
                with self.assertRaises(x.r.CheckFailure):
                    x.check_tail(manifest,state)
                self.assertEqual(http.call_count,1)

    def test_tail_rejects_changed_history_wrong_order_and_anomaly(self):
        baseline = [{'request_id':'old','status':'unknown','reserve_cny':'3'}]
        m = {'baseline_entries':baseline,'jobs':[{'id':'new','body':{'model':'qwen'}}]}
        x.check_tail(m,{'entries':copy.deepcopy(baseline)})
        for tail in ([{'request_id':'other','status':'returned','issues':[]}],
                     [{'request_id':'new','status':'unknown','issues':[]}],
                     [{'request_id':'new','status':'returned','usage_valid':True,'issues':['truncation']} ]):
            with self.subTest(tail=tail), self.assertRaises(x.r.CheckFailure):
                x.check_tail(m,{'entries':copy.deepcopy(baseline)+tail})
        changed=copy.deepcopy(baseline); changed[0]['reserve_cny']='0'
        with self.assertRaises(x.r.CheckFailure):
            x.check_tail(m,{'entries':changed})

    def test_successful_execution_preserves_inputs_and_never_resends(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            c = synthetic_config(run)
            q = {'id':'case--qwen--r2','case_id':'case','alias':'qwen','round':2,
                 'task':'ToxiCN','text':'原文','phase':'remaining',
                 'body':dict(c['models'][0]['parameters'],model=c['models'][0]['id'],messages=[{'role':'user','content':'原文'}])}
            state = {'schema_version':1,'scope':x.r.SCOPE,'provider':'siliconflow','currency':'CNY','entries':[]}
            x.r.atomic(Path(c['global_ledger']),state)
            x.r.atomic(run/'frozen.json',{'synthetic':True})
            m = {'baseline_entries':[], 'baseline_metadata':{k:v for k,v in state.items() if k!='entries'},
                 'jobs':[q], 'config':c,'pins':{'frozen.json':x.r.sha(run/'frozen.json')}}
            x.r.atomic(x.out(run)/'manifest.json',m)
            x.r.atomic(x.out(run)/'requests.json',[q])
            x.r.atomic(x.out(run)/'seal.json',{'manifest_digest':x.r.digest(m),'requests_digest':x.r.digest([q])})
            def respond(body,key):
                self.assertEqual(x.r.ledger(c)['entries'][0]['status'],'submitted')
                return {'model':q['body']['model'], 'usage':{'prompt_tokens':10,'completion_tokens':10,'total_tokens':20,
                        'completion_tokens_details':{'reasoning_tokens':0}},
                        'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'label':'无毒','target':'无','evidence':['原文'],'reason':'说明'})}}]}
            with patch.object(x.r,'secret',return_value='synthetic-key'), patch.object(x.r,'http_json',side_effect=respond) as http:
                self.assertTrue(x.execute(run)['complete'])
                self.assertTrue(x.execute(run)['complete'])
                self.assertEqual(http.call_count,1)
                q2=copy.deepcopy(q)
                q2['id']='case--qwen--default'
                q2['body'].pop('max_tokens')
                raw={'model':q['body']['model'],'usage':{'prompt_tokens':10,'completion_tokens':3000,'total_tokens':3010,
                     'completion_tokens_details':{'reasoning_tokens':0}},'choices':[{'finish_reason':'stop',
                     'message':{'content':json.dumps({'label':'无毒','target':'无','reason':'说明','evidence':['原文']})}}]}
                with patch.object(x,'guard'), patch.object(x.r,'http_json',return_value=raw):
                    self.assertTrue(x.acceptable(x.submit(run,c,q2,state,'seal','synthetic-key')))
                x.r.atomic(run/'frozen.json',{'tampered':True})
                with self.assertRaises(x.r.CheckFailure):
                    x.execute(run)
                self.assertEqual(http.call_count,1)

    def test_kimi_alias_is_exact_and_reasoning_is_rejected(self):
        q={'alias':'kimi','body':{'model':'Pro/moonshotai/Kimi-K2.6'},'task':'ToxiCN','text':'原文'}
        raw={'model':'moonshotai/Kimi-K2.6','choices':[{'finish_reason':'stop','message':{'content':json.dumps({'label':'无毒','reason':'说明','target':'无','evidence':['原文']})}}]}
        c={'labels':{'ToxiCN':['有毒','无毒']}}
        self.assertEqual(x.parse(raw,q,c)[1],[])
        raw['model']='another/Kimi'; self.assertIn('model_mismatch',x.parse(raw,q,c)[1])
        self.assertTrue(x.has_reasoning({'choices':[{'message':{'reasoning_content':'hidden'}}]}))


if __name__ == '__main__':
    unittest.main()
