"""Isolated temp copies only. Credentials/HTTP are mocks; fsync is mocked for speed.
Production uses the original durable atomic/lock/fsync, not the test shortcut.
"""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('adaptive', Path(__file__).with_name('adaptive_disagreement_experiment.py'))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
r = a.r


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.run = root / 'run'
        self.run.mkdir()
        source = r.DEFAULT_RUN
        c, _ = r.package(source)
        c = copy.deepcopy(c)
        # Use the immutable prepared baseline when production has advanced; never read its live ledger.
        prepared = source / a.SEGMENT / 'manifest.json'
        state = ({'schema_version': 1, 'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY',
                  'entries': copy.deepcopy(r.read(prepared)['baseline_entries'])}
                 if prepared.exists() else copy.deepcopy(r.ledger(c)))
        self.c = c
        c['global_ledger'] = str(root / 'ledger.json')
        self.patches = [patch.object(r.os, 'fsync'),
                        patch.object(r, 'secret', return_value='mock-only-not-a-real-key'),
                        patch.object(r, 'http_json', side_effect=self.respond)]
        self.fsync, self.key, self.http = [p.start() for p in self.patches]
        self.addCleanup(patch.stopall)
        for name in ('cases.json', 'guides/SocialTC.md', 'guides/ToxiCN.md', 'requests.json', 'execution-hold.json'):
            dst = self.run / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / name, dst)
        r.atomic(self.run / 'configuration/frozen-models.json', c)
        r.atomic(self.run / 'frozen.json', r.hashes(self.run))
        frozen = r.sha(self.run / 'frozen.json')
        for e in state['entries']:
            e['run'] = str(self.run.resolve())
            e['frozen_sha256'] = frozen
            if e['status'] == 'returned':
                for folder in ('raw', 'usage', 'parsed'):
                    dst = self.run / folder / (e['request_id'] + '.json')
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source / folder / dst.name, dst)
        r.atomic(Path(c['global_ledger']), state)
        r.atomic(self.run / 'preflight.json', {'frozen_sha256': frozen})
        self.before = copy.deepcopy(state['entries'])
        self.original_hashes = r.hashes(self.run)
        self.hold = r.sha(self.run / 'execution-hold.json')
        self.requests = r.package(self.run)[1]
        self.by_id = {q['id']: q for q in self.requests}
        self.calls = []
        self.disagree_cases = set()
        self.repeat_changed_cases = set()
        self.evidence_warning = False
        a.prepare(self.run)
        self.manifest_path = self.run / a.SEGMENT / 'manifest.json'
        self.manifest = r.read(self.manifest_path)
        self.manifest_hash = r.sha(self.manifest_path)

    def respond(self, body, key):
        entries = r.ledger(self.c)['entries']
        e = entries[-1]
        # Prove durable reservation existed in on-disk ledger before EVERY mock POST.
        self.assertEqual(e['status'], 'submitted')
        self.assertIsNone(e['cost_cny'])
        self.assertGreater(r.number(e['reserve_cny']), 0)
        self.assertEqual(e['fingerprint'], r.digest(body))
        q = self.by_id[e['request_id']]
        self.assertEqual(body, q['body'])
        self.calls.append(q['id'])
        label = '有毒' if q['alias'] == 'deepseek' and q['case_id'] in self.disagree_cases else '无毒'
        if q['round'] == 2 and q['case_id'] in self.repeat_changed_cases:
            label = '无毒' if label == '有毒' else '有毒'
        return {'model': body['model'], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10,
                'total_tokens': 30, 'completion_tokens_details': {'reasoning_tokens': 0}},
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({
                    'label': label, 'target': '无', 'evidence': ['not-verbatim'] if self.evidence_warning else [q['text'][:2]],
                    'reason': 'mock'})}}]}

    def assert_preserved(self):
        self.assertEqual(r.ledger(self.c)['entries'][:256], self.before)
        self.assertEqual(r.hashes(self.run), self.original_hashes)
        self.assertEqual(r.sha(self.run / 'execution-hold.json'), self.hold)
        self.assertEqual(r.sha(self.manifest_path), self.manifest_hash)
        self.assertFalse(any('glm' in rid or '--qwen--r2' in rid for rid in self.calls))
        self.assertFalse(set(self.calls) & set(a.UNRESOLVED))

    def test_complete_screen_then_select_repeat_and_report_no_retry(self):
        candidates = [self.by_id[rid] for rid in self.manifest['repeat_candidate_priority']]
        comparable = [q for q in candidates if q['case_id'] != 'ToxiCN-train-1106']
        self.disagree_cases = {q['case_id'] for q in comparable[:3]}
        self.repeat_changed_cases = {comparable[0]['case_id']}
        self.evidence_warning = True
        result = a.execute(self.run)
        self.assertTrue(result['complete'])
        self.assertEqual(self.calls[:29], self.manifest['screening_ids'])
        self.assertEqual(len(self.calls), 36)  # 29 R1 + 3 disagreements + 4 controls.
        audit = r.read(self.run / a.SEGMENT / 'selection.json')
        self.assertEqual(self.calls[29:], audit['selected_request_ids'])
        controls = [x for x in audit['rows'] if x['role'] == 'control']
        expected = [q['id'] for q in comparable if q['case_id'] not in self.disagree_cases][:4]
        self.assertEqual([x['request_id'] for x in controls], expected)
        unknown_case = next(x for x in audit['rows'] if x['case_id'] == 'ToxiCN-train-1106')
        self.assertEqual(unknown_case['classification'], 'uncomparable')
        self.assertFalse(unknown_case['selected'])
        self.assertIn('ToxiCN-train-1106--deepseek--r1', self.calls)
        self.assertNotIn('ToxiCN-train-1106--deepseek--r2', self.calls)
        self.assertTrue(all(new['issues'] == ['non_verbatim_evidence'] for new in r.ledger(self.c)['entries'][256:]))
        self.assert_preserved()
        before = self.http.call_count
        a.execute(self.run)
        self.assertEqual(self.http.call_count, before)
        self.key.reset_mock()
        result = a.report(self.run)
        self.key.assert_not_called()
        self.assertEqual(result['stage_calls'], {'screening': 29, 'repeat': 7})
        self.assertEqual(result['new_distinct_questions'], 15)
        prospective = result['prospective_new_screening_strata']
        self.assertEqual(sum(row['distinct_questions'] for row in prospective), 15)
        self.assertEqual(sum(row['r1_disagreement']['denominator'] for row in prospective), 14)
        self.assertEqual(sum(row['r1_disagreement']['numerator'] for row in prospective), 3)
        self.assertEqual(sum(row.get('disagreement', {}).get('selected_ds_r1_r2_change', {}).get('numerator', 0)
                             for row in result['cumulative_toxicn_r1_and_selected_repeat_strata']), 1)
        self.assertGreater(r.number(result['unresolved_reserve_cny']), 12)
        self.assertTrue((self.run / a.SEGMENT / 'report.md').exists())
        self.assertNotIn('case_id', json.dumps(result))

    def test_fewer_than_four_controls(self):
        self.disagree_cases = {self.by_id[rid]['case_id'] for rid in self.manifest['repeat_candidate_priority']}
        a.execute(self.run)
        audit = r.read(self.run / a.SEGMENT / 'selection.json')
        self.assertEqual(len(audit['selected_request_ids']), 14)
        self.assertFalse(any(x['role'] == 'control' for x in audit['rows']))
        self.assert_preserved()

    def test_stop_before_key_and_after_current_durable_then_resume(self):
        stop = self.run / 'stop-after-current.json'
        r.atomic(stop, {'stop': True})
        a.execute(self.run)
        self.key.assert_not_called()
        self.http.assert_not_called()
        stop.unlink()  # Only synthetic stop, never an execution lock.
        def stopping(body, key):
            raw = self.respond(body, key)
            r.atomic(stop, {'stop': True})
            return raw
        self.http.side_effect = stopping
        a.execute(self.run)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(r.ledger(self.c)['entries'][-1]['status'], 'returned')
        self.assertFalse((self.run / a.SEGMENT / 'selection.json').exists())
        self.assert_preserved()
        stop.unlink()
        self.http.side_effect = self.respond
        a.execute(self.run)
        self.assertEqual(self.calls[:29], self.manifest['screening_ids'])
        self.assertEqual(len(set(self.calls)), len(self.calls))

    def test_network_unknown_blocks_restart_and_reports(self):
        self.http.side_effect = r.NetworkFailure({'type': 'timeout', 'http_status': None, 'timeout': True})
        for _ in range(2):
            with self.assertRaises(r.CheckFailure):
                a.execute(self.run)
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(r.ledger(self.c)['entries'][-1]['status'], 'unknown')
        self.assertTrue(a.report(self.run)['restart_blocked_by_new_failure'])
        self.assert_preserved()

    def test_anomalies_stop_and_block_restart(self):
        # Each anomaly has its own isolated ledger suffix; historical entries never change.
        def mutate(raw, kind):
            if kind == 'reasoning-positive':
                raw['usage']['completion_tokens_details']['reasoning_tokens'] = 1
            elif kind == 'reasoning-bool':
                raw['usage']['completion_tokens_details']['reasoning_tokens'] = False
            elif kind == 'reasoning-missing':
                raw['usage'].pop('completion_tokens_details')
            elif kind == 'over-2048':
                raw['usage']['completion_tokens'] = 2049
                raw['usage']['total_tokens'] = 2069
            elif kind == 'missing-usage':
                raw.pop('usage')
            elif kind == 'model':
                raw['model'] = 'different-model'
            elif kind == 'truncation':
                raw['choices'][0]['finish_reason'] = 'length'
            elif kind == 'illegal-label':
                raw['choices'][0]['message']['content'] = '{"label":"invalid"}'
            elif kind == 'empty':
                raw['choices'][0]['message']['content'] = ''
            return raw
        for kind in ['reasoning-positive', 'reasoning-bool', 'reasoning-missing', 'over-2048',
                     'missing-usage', 'model', 'truncation', 'illegal-label', 'empty']:
            with self.subTest(kind=kind):
                state = r.ledger(self.c)
                state['entries'] = copy.deepcopy(self.before)
                r.atomic(Path(self.c['global_ledger']), state)
                self.http.reset_mock()
                self.http.side_effect = lambda body, key: mutate(self.respond(body, key), kind)
                with self.assertRaises(r.CheckFailure):
                    a.execute(self.run)
                with self.assertRaises(r.CheckFailure):
                    a.execute(self.run)
                self.assertEqual(self.http.call_count, 1)
                self.assertTrue(a.report(self.run)['restart_blocked_by_new_failure'])
                self.assert_preserved()

    def test_manifest_and_hold_tampering_prevent_key(self):
        manifest = copy.deepcopy(self.manifest)
        manifest['rules']['qwen_r2'] = True
        r.atomic(self.manifest_path, manifest)
        with self.assertRaises(r.CheckFailure):
            a.execute(self.run)
        r.atomic(self.manifest_path, self.manifest)
        hold = self.run / 'execution-hold.json'
        original = hold.read_bytes()
        r.atomic(hold, {'active': False})
        with self.assertRaises(r.CheckFailure):
            a.execute(self.run)
        hold.write_bytes(original)
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_baseline_unknown_digest_and_original_request_binding(self):
        state = r.ledger(self.c)
        e = next(e for e in state['entries'] if e['request_id'] in a.UNRESOLVED)
        e['reserve_cny'] = '0'
        r.atomic(Path(self.c['global_ledger']), state)
        with self.assertRaises(r.CheckFailure):
            a.execute(self.run)
        broken = copy.deepcopy(self.before)
        broken[0]['fingerprint'] = 'unbound'
        with self.assertRaises(r.CheckFailure):
            a.make_manifest(self.run, self.c, self.requests, broken)
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_lock_exclusive_prepare_and_offline_report(self):
        with self.assertRaises(r.CheckFailure):
            a.prepare(self.run)
        a.report(self.run)
        lock = Path(self.c['global_ledger'] + '.lock')
        lock.write_text('synthetic-external-owner', 'ascii')
        for command in (a.prepare, a.execute, a.report):
            with self.assertRaises(r.CheckFailure):
                command(self.run)
        self.assertEqual(lock.read_text('ascii'), 'synthetic-external-owner')
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_unknown_fingerprint_alias_guard_and_full_budget(self):
        unknown = next(e for e in self.before if e['request_id'] == 'ToxiCN-train-1106--qwen--r1')
        q = copy.deepcopy(self.by_id[unknown['request_id']])
        q['id'] = 'alias-retry'
        q['alias'] = 'new-alias'
        self.assertTrue(r.quarantined(self.before, q))
        self.assertGreater(sum((r.exposure(e) for e in self.before), r.Decimal(0)), 12)
        with patch.object(r, 'budget', side_effect=r.CheckFailure('synthetic budget stop')) as budget:
            with self.assertRaises(r.CheckFailure):
                a.execute(self.run)
            self.assertEqual(budget.call_args.args[0], self.before)
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_rechecks_manifest_hold_and_stop_after_key_before_post(self):
        hold = self.run / 'execution-hold.json'
        original = hold.read_bytes()
        def changed_hold(c):
            r.atomic(hold, {'active': False})
            return 'mock-key'
        self.key.side_effect = changed_hold
        with self.assertRaises(r.CheckFailure):
            a.execute(self.run)
        self.http.assert_not_called()
        self.assertEqual(r.ledger(self.c)['entries'], self.before)
        hold.write_bytes(original)
        def stop_during_key(c):
            r.atomic(self.run / 'stop-after-current.json', {'stop': True})
            return 'mock-key'
        self.key.side_effect = stop_during_key
        a.execute(self.run)
        self.http.assert_not_called()
        self.assertEqual(r.ledger(self.c)['entries'], self.before)

    def test_selection_illegal_or_missing_r1_never_agreement_and_r2_irrelevant(self):
        # Direct synthetic selection snapshot, no network: missing/illegal inputs cannot become controls.
        fake = copy.deepcopy(self.before)
        for rid in self.manifest['screening_ids']:
            q = self.by_id[rid]
            e = {'request_id': rid, 'adaptive_stage': 'screening', 'status': 'returned',
                 'usage_valid': True, 'issues': [], 'response_digest': 'unused'}
            fake.append(e)
        labels = {f'{self.by_id[rid]["case_id"]}--{alias}--r1': '无毒'
                  for rid in self.manifest['repeat_candidate_priority'] for alias in ('qwen', 'deepseek')}
        first = self.by_id[self.manifest['repeat_candidate_priority'][0]]['case_id']
        labels[f'{first}--qwen--r1'] = None
        with patch.object(a, 'observed_labels', return_value=labels):
            audit1 = a.selection(self.run, self.c, self.requests, self.manifest, self.manifest_hash, fake)
            # An existing R2 file cannot affect the predetermined control selection.
            r.atomic(self.run / 'raw' / (self.manifest['repeat_candidate_priority'][1] + '.json'), {'malicious_r2': True})
            audit2 = a.selection(self.run, self.c, self.requests, self.manifest, self.manifest_hash, fake)
        self.assertEqual(audit1, audit2)
        self.assertFalse(audit1['rows'][0]['selected'])
        self.assertEqual(len(audit1['selected_request_ids']), 4)
        self.http.assert_not_called()


if __name__ == '__main__':
    unittest.main()
