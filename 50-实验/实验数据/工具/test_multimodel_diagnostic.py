"""Offline/mock-only regression tests; never access real credentials or network."""
import copy
import io
import sys
import importlib.util
import json
import socket
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

spec = importlib.util.spec_from_file_location('multimodel', Path(__file__).with_name('multimodel_diagnostic.py'))
d = importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'
        self.run.mkdir()
        self.global_path = Path(self.tmp.name) / 'global.json'
        d.atomic(self.global_path, {'schema_version': 1, 'scope': d.SCOPE, 'entries': [],
                                   'provider': 'siliconflow', 'currency': 'CNY',
                                   'legacy_unreconciled': [{'status': 'unknown', 'reserve_cny': '999'}]})
        self.c = {'schema_version': 1, 'endpoint': d.ENDPOINT,
                  'provider': 'siliconflow', 'currency': 'CNY', 'currency_confirmed': True,
                  'reserves_confirmed': True, 'models_confirmed': True,
                  'limits': {'stage_cny': 50, 'stop_cny': 450},
                  'fx': {'cny_per_usd': '7', 'confirmed': True, 'source': 'MOCK reference FX only',
                         'checked_at': datetime.now(timezone.utc).isoformat()},
                  'secret_file': '%LOCALAPPDATA%/HAIscope/secrets/providers.json',
                  'global_ledger': str(self.global_path), 'pricing_checked_at': datetime.now(timezone.utc).isoformat(),
                  'pricing_confirmed': True, 'reasoning_billing_confirmed': True,
                  'labels': {'SocialTC': [f'L{i}' for i in range(15)], 'ToxiCN': ['有毒', '无毒']},
                  'models': [{'alias': f'm{i}', 'id': f'provider/model{i}',
                              'parameters': {'temperature': 0, 'max_tokens': 2048,
                                             'response_format': {'type': 'json_object'}},
                              'billing_bounds_confirmed': True, 'billing_bound_type': 'reasoning',
                              'billing_bounds_source': 'MOCK official hard reasoning limit',
                              'max_reasoning_tokens': 4096,
                              'max_billable_tokens': 6144, 'per_call_reserve_cny': '.01',
                              'rates': {'input': '1', 'output': '2', 'cache_read': '.1', 'cache_write': '1.5'}}
                             for i in range(3)]}
        self.save_config()
        cases = [{'id': f'{task}{i}', 'task': task, 'text': f'本条原文测试{i}',
                  'sampling_type': 'sanity' if i < 3 else 'random' if i < 20 else 'boundary'}
                 for task in d.TASKS for i in range(33)]
        d.atomic(self.run / 'cases.json', cases)
        (self.run / 'guides').mkdir()
        for task in d.TASKS:
            (self.run / 'guides' / (task + '.md')).write_text('本任务分类指南', encoding='utf-8')
        d.atomic(self.run / 'references.json', {'DO_NOT_SEND_REFERENCE_MARKER': 'secret reference labels'})
        # Fail loudly if ANY test forgets to mock the transport or credential reader.
        self.original_secret = d.secret
        self.network = patch.object(d, 'http_json', side_effect=AssertionError('Unexpected HTTP')).start()
        self.key = patch.object(d, 'secret', side_effect=AssertionError('Unexpected credential read')).start()
        self.addCleanup(patch.stopall)
        d.prepare(self.run)

    def save_config(self):
        d.atomic(self.run / 'configuration' / 'frozen-models.json', self.c)

    def prepared(self):
        d.preflight(self.run)
        self.key.side_effect = None
        self.key.return_value = 'mock-only-key'

    def raw(self, body):
        task = 'ToxiCN' if '有毒' in body['messages'][0]['content'] else 'SocialTC'
        return {'model': body['model'], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10,
                'total_tokens': 30, 'completion_tokens_details': {'reasoning_tokens': 6}},
                'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant',
                'reasoning_content': 'hidden-not-to-save', 'content': json.dumps({
                'label': '有毒' if task == 'ToxiCN' else 'L0', 'evidence': ['本条原文'],
                'target': '无', 'reason': '简短依据'}, ensure_ascii=False)}}]}

    def entry(self, status='unknown'):
        r = d.read(self.run / 'requests.json')[0]
        return {'run': str(self.run.resolve()), 'request_id': r['id'], 'phase': 'sanity',
                'provider': 'siliconflow', 'currency': 'CNY',
                'fingerprint': d.digest(r['body']), 'status': status, 'reserve_cny': '.01',
                'cost_cny': None}

    def test_prepare_counts_materials_and_refs(self):
        reqs = d.read(self.run / 'requests.json')
        self.assertEqual(len(reqs), 378)
        self.assertEqual(sum(r['phase'] == 'sanity' for r in reqs), 18)
        self.assertEqual(sum(r['phase'] == 'first10' for r in reqs), 120)
        self.assertEqual(sum(r['phase'] == 'remaining' for r in reqs), 240)
        self.assertNotIn('DO_NOT_SEND_REFERENCE_MARKER', json.dumps(reqs))
        self.assertEqual(reqs[0]['body']['messages'], reqs[1]['body']['messages'])
        d.status(self.run)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_references_rejected_in_cases(self):
        cases = d.read(self.run / 'cases.json')
        cases[0]['references'] = 'never'
        d.atomic(self.run / 'cases.json', cases)
        with self.assertRaises(d.CheckFailure):
            d.prepare(self.run, refreeze=True)

    def test_hash_mutations_and_refreeze(self):
        for path in ['configuration/frozen-models.json', 'cases.json', 'guides/SocialTC.md',
                     'guides/ToxiCN.md', 'requests.json']:
            with self.subTest(path=path):
                p = self.run / path
                before = p.read_bytes()
                p.write_bytes(before + b' ')
                with self.assertRaises(d.CheckFailure):
                    d.status(self.run)
                p.write_bytes(before)
        (self.run / 'guides/SocialTC.md').write_text('显式修改', encoding='utf-8')
        with self.assertRaises(d.CheckFailure):
            d.prepare(self.run)
        d.prepare(self.run, refreeze=True)

    def test_per_model_thinking_parameters_allowed(self):
        self.c['models'][1]['parameters']['enable_thinking'] = True
        self.save_config()
        d.prepare(self.run, refreeze=True)
        self.assertNotEqual(d.read(self.run / 'requests.json')[0]['body'],
                            d.read(self.run / 'requests.json')[1]['body'])

    def test_unknown_never_reissued_even_new_alias(self):
        r = d.read(self.run / 'requests.json')[0]
        e = self.entry()
        renamed = dict(r, id='new-id', alias='new-alias')
        self.assertTrue(d.quarantined([e], renamed))
        state = d.read(self.global_path)
        state['entries'].append(e)
        d.atomic(self.global_path, state)
        self.prepared()
        with self.assertRaises(d.CheckFailure):
            d.sanity(self.run)
        self.network.assert_not_called()
        with self.assertRaises(d.CheckFailure):
            d.prepare(self.run, refreeze=True)

    def test_timeout_durable_before_post_no_retry(self):
        self.prepared()
        def post(body, key):
            e = d.read(self.global_path)['entries'][-1]
            self.assertEqual(e['status'], 'submitted')
            self.assertGreater(d.number(e['reserve_cny']), 0)
            raise d.NetworkFailure({'http_status': None, 'type': 'timeout'})
        self.network.side_effect = post
        with self.assertRaises(d.CheckFailure):
            d.sanity(self.run)
        self.assertEqual(d.read(self.global_path)['entries'][0]['status'], 'unknown')
        with self.assertRaises(d.CheckFailure):
            d.sanity(self.run)
        self.assertEqual(self.network.call_count, 1)

    def test_explicit_failure_never_retried(self):
        self.prepared()
        for code in d.EXPLICIT:
            with self.subTest(code=code):
                state = d.read(self.global_path)
                state['entries'] = []
                d.atomic(self.global_path, state)
                self.network.reset_mock()
                self.network.side_effect = d.NetworkFailure({'http_status': code})
                with self.assertRaises(d.CheckFailure):
                    d.sanity(self.run)
                self.assertEqual(d.read(self.global_path)['entries'][0]['status'], 'explicit_failed')
                with self.assertRaises(d.CheckFailure):
                    d.sanity(self.run)
                self.assertEqual(self.network.call_count, 1)

    def test_combined_stage_and_global_budget(self):
        d.budget([], 'sanity', Decimal('50'), self.c)
        for entries, amount in [([dict(self.entry(), reserve_cny='49.99')], '.02'),
                                ([dict(self.entry(), phase='first10', reserve_cny='49.99')], '.02'),
                                ([dict(self.entry(), phase='other', reserve_cny='449.99')], '.02'),
                                ([dict(self.entry(), phase='other', reserve_cny='450')], '0')]:
            with self.assertRaises(d.CheckFailure):
                d.budget(entries, 'sanity', Decimal(amount), self.c)
        # A lower reference FX always tightens limits; CNY is never treated as USD.
        lower = copy.deepcopy(self.c)
        lower['fx']['cny_per_usd'] = '4'
        with self.assertRaises(d.CheckFailure):
            d.budget([], 'sanity', Decimal('40.01'), lower)
        with self.assertRaises(d.CheckFailure):
            d.budget([dict(self.entry(), phase='other', reserve_cny='360')], 'sanity', Decimal('0'), lower)
        self.assertEqual(d.status(self.run)['global_exposure_cny'], '0')  # Legacy never added.

    def test_invalid_evidence_labels_fields_and_finish(self):
        r = d.read(self.run / 'requests.json')[0]
        raw = self.raw(r['body'])
        value = json.loads(raw['choices'][0]['message']['content'])
        value.update(label='ILLEGAL', evidence=['编造的引文'])
        raw['choices'][0]['message']['content'] = json.dumps(value)
        self.assertEqual(set(d.parse(raw, r, self.c)[1]), {'illegal_label', 'non_verbatim_evidence'})
        raw['choices'][0]['finish_reason'] = 'length'
        self.assertIn('truncation', d.parse(raw, r, self.c)[1])
        raw['choices'][0]['message']['refusal'] = 'declined'
        self.assertIn('refusal', d.parse(raw, r, self.c)[1])
        raw['choices'][0]['message']['content'] = 'not JSON'
        self.assertIn('invalid_json', d.parse(raw, r, self.c)[1])
        tox = next(x for x in d.read(self.run / 'requests.json') if x['task'] == 'ToxiCN')
        raw = self.raw(tox['body'])
        value = json.loads(raw['choices'][0]['message']['content'])
        del value['target']
        raw['choices'][0]['message']['content'] = json.dumps(value)
        self.assertIn('missing_fields', d.parse(raw, tox, self.c)[1])

    def test_usage_no_reasoning_double_count_cache_write_rate(self):
        model = self.c['models'][0]
        usage = self.raw({'model': model['id'], 'messages': [{'content': ''}]})['usage']
        self.assertEqual(d.cost(usage, model), Decimal('0.00005'))
        with self.assertRaises(d.CheckFailure):
            d.cost({}, model)

    def test_sanity_success_gate_and_no_reissue(self):
        self.prepared()
        self.network.side_effect = lambda body, key: self.raw(body)
        result = d.sanity(self.run)
        self.assertEqual(self.network.call_count, 18)
        self.assertTrue(result['first10_allowed'])
        self.assertFalse(result['remaining_allowed'])
        d.sanity(self.run)
        self.assertEqual(self.network.call_count, 18)
        raw = next((self.run / 'raw').glob('*.json')).read_text(encoding='utf-8')
        self.assertNotIn('reasoning_content', raw)
        self.assertNotIn('hidden-not-to-save', raw)
        usage = d.read(next((self.run / 'usage').glob('*.json')))
        self.assertEqual(usage['completion_tokens_details']['reasoning_tokens'], 6)
        self.assertEqual(d.read(self.global_path)['legacy_unreconciled'][0]['reserve_cny'], '999')

    def test_sanity_bad_output_or_missing_usage_stops(self):
        for problem in ['usage', 'evidence']:
            with self.subTest(problem=problem):
                state = d.read(self.global_path)
                state['entries'] = []
                d.atomic(self.global_path, state)
                self.prepared()
                self.network.reset_mock()
                def invalid(body, key):
                    raw = self.raw(body)
                    if problem == 'usage':
                        raw.pop('usage')
                    else:
                        value = json.loads(raw['choices'][0]['message']['content'])
                        value['evidence'] = ['不存在']
                        raw['choices'][0]['message']['content'] = json.dumps(value)
                    return raw
                self.network.side_effect = invalid
                with self.assertRaises(d.CheckFailure):
                    d.sanity(self.run)
                self.assertEqual(self.network.call_count, 1)
                self.assertFalse(d.status(self.run)['first10_allowed'])

    def test_preflight_review_age_no_key(self):
        for field, value in [('pricing_confirmed', False), ('reasoning_billing_confirmed', False),
                             ('currency_confirmed', False), ('reserves_confirmed', False),
                             ('models_confirmed', False),
                             ('pricing_checked_at', (datetime.now(timezone.utc) - timedelta(days=8)).isoformat())]:
            with self.subTest(field=field):
                original = self.c[field]
                self.c[field] = value
                self.save_config()
                d.prepare(self.run, refreeze=True)
                with self.assertRaises(d.CheckFailure):
                    d.preflight(self.run)
                self.c[field] = original
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_missing_or_insufficient_billing_hard_bound_blocks(self):
        original = copy.deepcopy(self.c['models'][0])
        for updates in [{'billing_bounds_confirmed': False}, {'billing_bounds_source': ''},
                        {'max_reasoning_tokens': None}, {'max_reasoning_tokens': True},
                        {'max_billable_tokens': 2048}, {'billing_bound_type': 'guessed'},
                        {'parameters': dict(original['parameters'], enable_thinking=False),
                         'max_reasoning_tokens': None}]:
            with self.subTest(updates=updates):
                self.c['models'][0] = dict(original, **updates)
                self.save_config()
                d.prepare(self.run, refreeze=True)  # Offline packaging permitted, never inference.
                with self.assertRaises(d.CheckFailure):
                    d.preflight(self.run)
                with self.assertRaises(d.CheckFailure):
                    d.sanity(self.run)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_reasoning_and_full_context_reserve(self):
        model = self.c['models'][0]
        r = d.read(self.run / 'requests.json')[0]
        self.assertEqual(d.billing_bound(model), 6144)
        self.assertGreater(d.reserve(r, model),
                           Decimal(model['parameters']['max_tokens']) * d.number(model['rates']['output']) / 1000000)
        model.update(billing_bound_type='context', max_context_tokens=65536, max_billable_tokens=65536)
        model.pop('max_reasoning_tokens')
        with self.assertRaises(d.CheckFailure):
            d.billing_bound(model)  # Published context number alone does not bound thinking/output.
        model['billing_context_includes_output_and_thinking_confirmed'] = True
        self.assertEqual(d.billing_bound(model), 65536)
        self.assertGreaterEqual(d.reserve(r, model), Decimal(65536) * 2 / 1000000)
        model['max_billable_tokens'] = 65535
        with self.assertRaises(d.CheckFailure):
            d.billing_bound(model)

    def test_explicit_response_format_and_no_ignored_parameters(self):
        reqs = d.read(self.run / 'requests.json')
        self.assertTrue(all(r['body']['response_format'] == {'type': 'json_object'} for r in reqs))
        base = dict(self.c['models'][0]['parameters'])
        for parameters in [dict(base, unknown_silent_flag=True),
                           dict(base, response_format={'type': 'text'})]:
            self.c['models'][0]['parameters'] = parameters
            self.save_config()
            with self.assertRaises(d.CheckFailure):
                d.prepare(self.run, refreeze=True)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def seed_passed_phases(self, phases):
        state = d.read(self.global_path)
        state['entries'] = [dict(self.entry('returned'), request_id=r['id'], phase=r['phase'],
                                 fingerprint=d.digest(r['body']), valid=True, usage_valid=True,
                                 cost_cny='0.00005', frozen_sha256=d.sha(self.run / 'frozen.json'),
                                 submitted_at_utc=d.utcnow(), returned_at_utc=d.utcnow())
                            for r in d.read(self.run / 'requests.json') if r['phase'] in phases]
        d.atomic(self.global_path, state)

    def test_diagnostic_prior_phase_gates_before_key(self):
        d.preflight(self.run)
        for phase in ['first10', 'remaining']:
            with self.assertRaises(d.CheckFailure):
                d.execute(self.run, phase)
        self.seed_passed_phases({'sanity'})
        with self.assertRaises(d.CheckFailure):
            d.execute(self.run, 'remaining')
        self.network.assert_not_called()
        self.key.assert_not_called()

    @patch.object(d.os, 'fsync')  # Keep 378-call mock fast; durable submit is separately exercised unmocked.
    def test_full_diagnostic_pipeline_and_audit_timestamps(self, _fsync):
        self.prepared()
        def post(body, key):
            entry = d.read(self.global_path)['entries'][-1]
            self.assertEqual(entry['status'], 'submitted')
            self.assertIsNone(entry['returned_at_utc'])
            self.assertIsNone(entry['failed_at_utc'])
            self.assertIsNotNone(datetime.fromisoformat(entry['submitted_at_utc']).tzinfo)
            return self.raw(body)
        self.network.side_effect = post
        d.sanity(self.run)
        self.assertEqual(self.network.call_count, 18)
        d.execute(self.run, 'first10')
        self.assertEqual(self.network.call_count, 138)
        self.assertTrue(d.status(self.run)['remaining_allowed'])
        d.execute(self.run, 'remaining')
        self.assertEqual(self.network.call_count, 378)
        state = d.read(self.global_path)
        self.assertEqual(sum(e['phase'] == 'first10' for e in state['entries']), 120)
        self.assertEqual(sum(e['phase'] == 'remaining' for e in state['entries']), 240)
        for e in state['entries']:
            self.assertEqual(e['status'], 'returned')
            self.assertIsNone(e['failed_at_utc'])
            submitted = datetime.fromisoformat(e['submitted_at_utc'])
            returned = datetime.fromisoformat(e['returned_at_utc'])
            updated = datetime.fromisoformat(e['updated_at_utc'])
            self.assertLessEqual(submitted, returned)
            self.assertLessEqual(returned, updated)
        for phase in ['sanity', 'first10', 'remaining']:
            d.execute(self.run, phase)
        self.assertEqual(self.network.call_count, 378)  # No repeated attempts on resume.
        self.assertEqual(d.status(self.run)['pending_never_attempted'], 0)

    @patch.object(d.os, 'fsync')
    def test_diagnostic_pause_resume_preserves_gates(self, _fsync):
        self.prepared()
        self.seed_passed_phases({'sanity'})
        self.network.side_effect = lambda body, key: self.raw(body)
        d.execute(self.run, 'first10', paused=['m1'])
        self.assertEqual(self.network.call_count, 80)
        self.assertFalse(d.status(self.run)['remaining_allowed'])
        with self.assertRaises(d.CheckFailure):
            d.execute(self.run, 'remaining')
        self.assertEqual(self.network.call_count, 80)
        d.execute(self.run, 'first10')
        self.assertEqual(self.network.call_count, 120)
        self.assertTrue(d.status(self.run)['remaining_allowed'])

    def test_diagnostic_unknown_explicit_and_invalid_output_stop(self):
        self.prepared()
        for phase in ['first10', 'remaining']:
            for problem in ['timeout', 'explicit', 'usage', 'evidence']:
                with self.subTest(phase=phase, problem=problem):
                    self.seed_passed_phases({'sanity'} if phase == 'first10' else {'sanity', 'first10'})
                    self.network.reset_mock()
                    def post(body, key):
                        if problem in {'timeout', 'explicit'}:
                            raise d.NetworkFailure({'http_status': None if problem == 'timeout' else 400})
                        raw = self.raw(body)
                        if problem == 'usage':
                            raw.pop('usage')
                        else:
                            raw['choices'][0]['message']['content'] = json.dumps({
                                'label': 'L0', 'reason': 'test', 'evidence': ['NOT_IN_TEXT']})
                        return raw
                    self.network.side_effect = post
                    with self.assertRaises(d.CheckFailure):
                        d.execute(self.run, phase)
                    e = d.read(self.global_path)['entries'][-1]
                    self.assertEqual(self.network.call_count, 1)
                    self.assertIsNotNone(e['submitted_at_utc'])
                    self.assertIsNotNone(e['failed_at_utc'])
                    self.assertEqual(e['returned_at_utc'] is None, problem == 'timeout')
                    expected = 'unknown' if problem in {'timeout', 'usage'} else 'explicit_failed' if problem == 'explicit' else 'returned'
                    self.assertEqual(e['status'], expected)
                    with self.assertRaises(d.CheckFailure):
                        d.execute(self.run, phase)
                    self.assertEqual(self.network.call_count, 1)

    def test_diagnostic_review_and_budget_block_before_key(self):
        d.preflight(self.run)
        self.seed_passed_phases({'sanity'})
        state = d.read(self.global_path)
        state['entries'].append(dict(self.entry(), run='other-run', phase='first10', reserve_cny='50'))
        d.atomic(self.global_path, state)
        with self.assertRaises(d.CheckFailure):
            d.execute(self.run, 'first10')
        self.network.assert_not_called()
        self.key.assert_not_called()
        self.c['models'][0]['billing_bounds_confirmed'] = False
        self.save_config()
        for phase in ['first10', 'remaining']:
            with self.assertRaises(d.CheckFailure):
                d.execute(self.run, phase)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_cli_diagnostic_commands_use_shared_execute(self):
        for phase in ['first10', 'remaining']:
            with patch.object(sys, 'argv', ['runner', '--run', str(self.run), phase,
                                           '--pause', 'm1', '--resolved-ip', '1.2.3.4']), \
                    patch.object(d, 'execute', return_value={'mock': True}) as execute, \
                    patch.object(sys, 'stdout', new_callable=io.StringIO):
                d.main()
                execute.assert_called_once_with(self.run.resolve(), phase, ['m1'], '1.2.3.4')

    def test_case_metadata_stays_local(self):
        cases = d.read(self.run / 'cases.json')
        cases[0]['source_index'] = 123
        cases[0]['metadata'] = {'marker': 'LOCAL_METADATA_NOT_IN_PROMPT', 'source': 'dataset'}
        d.atomic(self.run / 'cases.json', cases)
        d.prepare(self.run, refreeze=True)
        requests = d.read(self.run / 'requests.json')
        self.assertNotIn('LOCAL_METADATA_NOT_IN_PROMPT', json.dumps(requests))
        for forbidden in ['refs', 'reference', 'references', 'References']:
            cases[0][forbidden] = 'not allowed'
            d.atomic(self.run / 'cases.json', cases)
            with self.assertRaises(d.CheckFailure):
                d.prepare(self.run, refreeze=True)
            del cases[0][forbidden]

    def test_fx_review_blocks_network_and_key(self):
        original = copy.deepcopy(self.c['fx'])
        for value in [{}, dict(original, confirmed=False), dict(original, cny_per_usd=0),
                      dict(original, source=''), dict(original, checked_at=
                      (datetime.now(timezone.utc) - timedelta(days=8)).isoformat())]:
            with self.subTest(fx=value):
                self.c['fx'] = value
                self.save_config()
                d.prepare(self.run, refreeze=True)
                with self.assertRaises(d.CheckFailure):
                    d.preflight(self.run)
                with self.assertRaises(d.CheckFailure):
                    d.sanity(self.run)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_provider_currency_and_reserve_are_not_implicit(self):
        for field, value in [('provider', 'novita'), ('endpoint', 'https://example.com'),
                             ('currency', 'USD')]:
            original = self.c[field]
            self.c[field] = value
            self.save_config()
            with self.assertRaises(d.CheckFailure):
                d.config(self.run)
            self.c[field] = original
        self.c['models'][0]['per_call_reserve_cny'] = 0
        self.save_config()
        with self.assertRaises(d.CheckFailure):
            d.config(self.run)
        self.network.assert_not_called()
        self.key.assert_not_called()

    def test_secret_accessor_uses_only_siliconflow_mock_data(self):
        # Exercise the accessor with a stubbed JSON reader, never a real providers file.
        fake = {'providers': {'siliconflow': {'api_key': 'mock-siliconflow-only'},
                              'novita': {'api_key': 'mock-never-use'}}}
        with patch.dict(d.os.environ, {'LOCALAPPDATA': str(self.run)}), \
                patch.object(d, 'read', return_value=fake) as reader:
            # Bypass only the credential mock, with every JSON read still stubbed.
            self.assertEqual(self.original_secret(self.c), 'mock-siliconflow-only')
            self.assertEqual(reader.call_args.args[0], self.run / 'HAIscope/secrets/providers.json')

    def test_lock_not_auto_removed(self):
        lock = Path(str(self.global_path) + '.lock')
        lock.write_text('existing-lock', encoding='ascii')
        with self.assertRaises(d.CheckFailure):
            d.preflight(self.run)
        self.assertTrue(lock.exists())

    def test_safe_error_and_fixed_dns(self):
        exc = HTTPError(d.ENDPOINT, 401, 'body-may-contain-secret',
                        {'x-request-id': 'safe-id', 'request-id': 'key-value'}, None)
        metadata = d.safe_error(exc, 401, exc.headers, 'key-value')
        self.assertEqual(metadata['provider_request_id'], 'safe-id')
        self.assertNotIn('secret', json.dumps(metadata))
        original = socket.getaddrinfo
        with patch.object(socket, 'getaddrinfo', return_value=[]) as resolver:
            with d.resolved_dns('1.2.3.4'):
                socket.getaddrinfo('api.siliconflow.cn', 443)
                resolver.assert_called_with('1.2.3.4', 443)
        self.assertIs(socket.getaddrinfo, original)


if __name__ == '__main__':
    unittest.main()
