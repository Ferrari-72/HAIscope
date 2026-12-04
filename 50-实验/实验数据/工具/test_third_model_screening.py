"""Temp-copy third-model tests. No paid API/key/production writes; fsync mocked."""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('third', Path(__file__).with_name('third_model_screening.py'))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)
r = x.r
C, REQUESTS = r.package(r.DEFAULT_RUN)
PREPARED = x.out(r.DEFAULT_RUN) / 'manifest.json'
BASELINE = ({'schema_version': 1, 'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY',
             'entries': copy.deepcopy(r.read(PREPARED)['baseline_entries'])}
            if PREPARED.exists() else copy.deepcopy(r.ledger(C)))
assert len(BASELINE['entries']) == 326


class ThirdTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'
        self.run.mkdir()
        self.c = copy.deepcopy(C)
        self.c['global_ledger'] = str(Path(self.tmp.name) / 'ledger.json')
        self.state = copy.deepcopy(BASELINE)
        self.patches = [patch.object(r.os, 'fsync'), patch.object(r, 'secret', return_value='mock-key'),
                        patch.object(r, 'http_json', side_effect=self.respond)]
        self.fsync, self.key, self.http = [p.start() for p in self.patches]
        self.addCleanup(patch.stopall)
        for name in ('cases.json', 'requests.json', 'guides/SocialTC.md', 'guides/ToxiCN.md', 'execution-hold.json'):
            dst = self.run / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r.DEFAULT_RUN / name, dst)
        previous = 'all-model-repeat-v1'
        for name in ('manifest.json', 'requests.json', 'seal.json'):
            dst = self.run / previous / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r.DEFAULT_RUN / previous / name, dst)
        r.atomic(self.run / 'configuration/frozen-models.json', self.c)
        r.atomic(self.run / 'frozen.json', r.hashes(self.run))
        frozen = r.sha(self.run / 'frozen.json')
        # Previous prepared request list keeps original bodies and IDs, while temp entry run/hash bindings change.
        original_ids = {q['id'] for q in REQUESTS}
        for e in self.state['entries']:
            e['run'] = str(self.run.resolve())
            e['frozen_sha256'] = frozen
            if e['status'] != 'returned':
                continue
            prefix = previous + '/' if e.get('execution_segment') == 'all-model-repeat-v1' else ''
            for kind in ('raw', 'usage', 'parsed'):
                rel = prefix + kind + '/' + e['request_id'] + '.json'
                dst = self.run / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(r.DEFAULT_RUN / rel, dst)
        r.atomic(Path(self.c['global_ledger']), self.state)
        r.atomic(self.run / 'preflight.json', {'frozen_sha256': frozen})
        self.before = copy.deepcopy(self.state['entries'])
        self.hashes = r.hashes(self.run)
        self.hold = r.sha(self.run / 'execution-hold.json')
        self.config = {'schema_version': 1, 'authorization': x.QUOTE, 'provider': 'siliconflow', 'currency': 'CNY',
                       'family': 'synthetic-third', 'verified': True, 'checked_at': r.utcnow(), 'source': 'https://example.test/official',
                       'thinking_contract': 'non_reasoning', 'thinking_contract_source': 'https://example.test/contract',
                       'reasoning_details_required': False, 'reasoning_details_policy': 'allow_missing_non_reasoning',
                       'missing_reasoning_contract_confirmed': True, 'missing_reasoning_contract_source': 'https://example.test/contract',
                       'model': {'alias': 'thirdtest', 'id': 'synthetic/Third', 'parameters': {'max_tokens': 2048, 'temperature': 0, 'response_format': {'type': 'json_object'}},
                                 'max_billable_tokens': 67584, 'billing_bound_type': 'operational_full_context_reserve',
                                 'billing_bounds_confirmed': False, 'billing_bounds_source': 'https://example.test/context',
                                 'per_call_reserve_cny': '1', 'rates': {'input': '1', 'output': '4', 'cache_read': '1', 'cache_write': '1'}}}
        self.config_path = Path(self.tmp.name) / 'verified.json'
        r.atomic(self.config_path, self.config)
        x.prepare(self.run, self.config_path)
        self.manifest = r.read(x.out(self.run) / 'manifest.json')
        self.jobs = {j['request']['id']: j for j in self.manifest['jobs']}
        self.calls = []

    def respond(self, body, key):
        e = r.ledger(self.c)['entries'][-1]
        self.assertEqual(e['status'], 'submitted')
        self.assertIsNone(e['cost_cny'])
        self.assertGreater(r.number(e['reserve_cny']), 0)
        q = self.jobs[e['request_id']]['request']
        self.calls.append(q['id'])
        label = '无毒' if q['task'] == 'ToxiCN' else '生活常识'
        return {'model': body['model'], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10, 'total_tokens': 30},
                'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': '', 'content': json.dumps({
                    'label': label, 'target': '无', 'evidence': [q['text'][:2]], 'reason': 'synthetic-only'})}}]}

    def preserved(self):
        self.assertEqual(r.ledger(self.c)['entries'][:326], self.before)
        self.assertEqual(r.hashes(self.run), self.hashes)
        self.assertEqual(r.sha(self.run / 'execution-hold.json'), self.hold)
        for name, digest in self.manifest['baseline_artifact_hashes'].items():
            self.assertEqual(r.sha(self.run / name), digest)

    def test_full_6_then_60_gate_no_retry_report(self):
        with self.assertRaises(r.CheckFailure):
            x.execute(self.run, 'remaining')
        self.key.assert_not_called()
        self.http.assert_not_called()
        x.execute(self.run, 'sanity')
        self.assertEqual(len(self.calls), 6)
        x.execute(self.run, 'remaining')
        self.assertEqual(len(self.calls), 66)
        self.assertEqual(self.calls, list(self.jobs))
        original = {q['id']: q for q in REQUESTS}
        for job in self.jobs.values():
            q = job['request']
            self.assertEqual(q['body']['messages'], original[job['source_request_id']]['body']['messages'])
            self.assertNotIn('enable_thinking', q['body'])
            self.assertNotIn(q['id'], original)
            raw = r.read(x.out(self.run) / 'raw' / (q['id'] + '.json'))
            self.assertNotIn('reasoning_content', json.dumps(raw))
            self.assertFalse((self.run / 'raw' / (q['id'] + '.json')).exists())
        self.preserved()
        before = self.http.call_count
        x.execute(self.run, 'sanity')
        x.execute(self.run, 'remaining')
        self.assertEqual(self.http.call_count, before)
        self.key.reset_mock()
        result = x.report(self.run)
        self.key.assert_not_called()
        self.assertEqual(result['stage_calls'], {'sanity': 6, 'remaining': 60})
        self.assertEqual(result['new_issues'], {})
        self.assertGreater(r.number(result['new_estimated_cost_cny']), 0)
        self.assertEqual(sum(row['formal_distinct_questions'] for row in result['strata']), 60)
        self.assertEqual(sum(row['legal_coverage']['thirdtest'] for row in result['strata']), 60)
        self.assertIn('does NOT replace GLM', result['interpretation'])

    def test_anomalies_stop_no_restart_screen_forbidden(self):
        for kind in ('network', 'reasoning', 'reasoning-content', 'truncated', 'identity', 'missing-usage', 'empty'):
            with self.subTest(kind=kind):
                r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.state))
                self.http.reset_mock()
                def bad(body, key):
                    raw = self.respond(body, key)
                    if kind == 'reasoning':
                        raw['usage']['completion_tokens_details'] = {'reasoning_tokens': 1}
                    elif kind == 'reasoning-content':
                        raw['choices'][0]['message']['reasoning_content'] = 'synthetic-hidden-reasoning'
                    elif kind == 'truncated':
                        raw['choices'][0]['finish_reason'] = 'length'
                    elif kind == 'identity':
                        raw['model'] = 'other'
                    elif kind == 'missing-usage':
                        raw.pop('usage')
                    elif kind == 'empty':
                        raw['choices'][0]['message']['content'] = ''
                    return raw
                self.http.side_effect = r.NetworkFailure({'type': 'timeout', 'http_status': None}) if kind == 'network' else bad
                with self.assertRaises(r.CheckFailure):
                    x.execute(self.run, 'sanity')
                with self.assertRaises(r.CheckFailure):
                    x.execute(self.run, 'sanity')
                with self.assertRaises(r.CheckFailure):
                    x.execute(self.run, 'remaining')
                self.assertEqual(self.http.call_count, 1)
                self.assertTrue(x.report(self.run)['restart_blocked'])
                if kind == 'reasoning-content':
                    e = r.ledger(self.c)['entries'][-1]
                    self.assertIn('unexpected_reasoning_content', e['issues'])
                    saved = r.read(x.out(self.run) / 'raw' / (e['request_id'] + '.json'))
                    self.assertNotIn('reasoning_content', json.dumps(saved))
                    self.assertNotIn('synthetic-hidden-reasoning', json.dumps(saved))
                self.preserved()

    def test_stop_lock_and_config_contract(self):
        stop = self.run / 'stop-after-current.json'
        r.atomic(stop, {})
        x.execute(self.run, 'sanity')
        self.key.assert_not_called()
        self.http.assert_not_called()
        stop.unlink()
        def stopping(body, key):
            raw = self.respond(body, key)
            r.atomic(stop, {})
            return raw
        self.http.side_effect = stopping
        x.execute(self.run, 'sanity')
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(r.ledger(self.c)['entries'][-1]['status'], 'returned')
        self.preserved()
        lock = Path(self.c['global_ledger'] + '.lock')
        lock.write_text('external-test-owner', 'ascii')
        with self.assertRaises(r.CheckFailure):
            x.execute(self.run, 'sanity')
        self.assertEqual(lock.read_text('ascii'), 'external-test-owner')
        for change in ({'verified': False}, {'reasoning_details_required': True}, {'authorization': 'wrong'}):
            bad = dict(self.config, **change)
            with self.assertRaises(r.CheckFailure):
                x.model_config(bad, self.c)
        self.assertTrue(x.reasoning_ok({'completion_tokens_details': {'reasoning_tokens': 0}}, self.config))
        strict_non_reasoning = dict(self.config, reasoning_details_required=True, reasoning_details_policy='explicit_zero')
        x.model_config(strict_non_reasoning, self.c)
        self.assertFalse(x.reasoning_ok({}, strict_non_reasoning))
        self.assertFalse(x.reasoning_ok({'completion_tokens_details': {'reasoning_tokens': False}}, self.config))
        strict = dict(self.config, reasoning_details_policy='explicit_zero')
        self.assertFalse(x.reasoning_ok({}, strict))
        with self.assertRaises(r.CheckFailure):
            x.prepare(self.run, None)


if __name__ == '__main__':
    unittest.main()
