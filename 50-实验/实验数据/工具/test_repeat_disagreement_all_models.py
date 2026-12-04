"""Temp-copy integration tests; no real key/HTTP or production writes. fsync mocked."""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('repeat', Path(__file__).with_name('repeat_disagreement_all_models.py'))
x = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x)
r = x.r
# Immutable prepared baseline avoids racing a later production run. Fallback is
# one read-only initial snapshot, used only before real preparation exists.
C, REQUESTS = r.package(r.DEFAULT_RUN)
PREPARED = x.out(r.DEFAULT_RUN) / 'manifest.json'
BASELINE = ({'schema_version': 1, 'scope': r.SCOPE, 'provider': 'siliconflow', 'currency': 'CNY',
             'entries': copy.deepcopy(r.read(PREPARED)['baseline_entries'])}
            if PREPARED.exists() else copy.deepcopy(r.ledger(C)))
assert len(BASELINE['entries']) == 292


class RepeatTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.run = root / 'run'
        self.run.mkdir()
        self.c = copy.deepcopy(C)
        self.c['global_ledger'] = str(root / 'ledger.json')
        self.state = copy.deepcopy(BASELINE)
        self.patches = [patch.object(r.os, 'fsync'), patch.object(r, 'secret', return_value='mock-key'),
                        patch.object(r, 'http_json', side_effect=self.respond)]
        self.fsync, self.key, self.http = [p.start() for p in self.patches]
        self.addCleanup(patch.stopall)
        for name in ('cases.json', 'requests.json', 'guides/SocialTC.md', 'guides/ToxiCN.md', 'execution-hold.json'):
            dst = self.run / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r.DEFAULT_RUN / name, dst)
        r.atomic(self.run / 'configuration/frozen-models.json', self.c)
        r.atomic(self.run / 'frozen.json', r.hashes(self.run))
        frozen = r.sha(self.run / 'frozen.json')
        for e in self.state['entries']:
            e['run'] = str(self.run.resolve())
            e['frozen_sha256'] = frozen
            if e['status'] == 'returned':
                for folder in ('raw', 'usage', 'parsed'):
                    dst = self.run / folder / (e['request_id'] + '.json')
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(r.DEFAULT_RUN / folder / dst.name, dst)
        r.atomic(Path(self.c['global_ledger']), self.state)
        r.atomic(self.run / 'preflight.json', {'frozen_sha256': frozen})
        self.before = copy.deepcopy(self.state['entries'])
        self.hashes = r.hashes(self.run)
        self.hold = r.sha(self.run / 'execution-hold.json')
        x.prepare(self.run)
        self.manifest = r.read(x.out(self.run) / 'manifest.json')
        self.jobs = {j['request']['id']: j for j in self.manifest['jobs']}
        self.calls = []

    def respond(self, body, key):
        e = r.ledger(self.c)['entries'][-1]
        self.assertEqual(e['status'], 'submitted')
        self.assertGreater(r.number(e['reserve_cny']), 0)
        self.assertIsNone(e['cost_cny'])
        job = self.jobs[e['request_id']]
        q = job['request']
        self.assertEqual(q['body'], body)
        self.assertIn(q['alias'], x.ALIASES)
        self.calls.append(q['id'])
        return {'model': body['model'], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10,
                'total_tokens': 30, 'completion_tokens_details': {'reasoning_tokens': 0}},
                'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': 'never save this',
                    'content': json.dumps(job['comparison_baseline']['value'], ensure_ascii=False)}}]}

    def preserved(self):
        self.assertEqual(r.ledger(self.c)['entries'][:292], self.before)
        self.assertEqual(r.hashes(self.run), self.hashes)
        self.assertEqual(r.sha(self.run / 'execution-hold.json'), self.hold)
        for name, digest in self.manifest['baseline_artifact_hashes'].items():
            self.assertEqual(r.sha(self.run / name), digest)

    def test_full_flow_latest_baseline_report_and_no_retry(self):
        self.key.assert_not_called()
        self.http.assert_not_called()
        result = x.execute(self.run)
        self.assertTrue(result['complete'])
        expected = {f'ToxiCN-train-{n}' for n in ('0198', '7053', '4476', '1974', '2896', '5455', '9147', '3161')}
        expected |= {f'SocialTC-{n}' for n in ('0371', '0495', '0088', '0694', '1423', '0760', '0675', '0119', '0379')}
        self.assertEqual({z['case_id'] for z in self.manifest['selected_cases']}, expected)
        self.assertEqual(sum(z['r1_disagreement_subset'] for z in self.manifest['selected_cases']), 15)
        self.assertEqual(len(self.jobs), 34)
        self.assertEqual(sum(j['request']['alias'] == 'qwen' and j['request']['round'] == 2 for j in self.jobs.values()), 3)
        self.assertEqual(sum(j['request']['alias'] == 'qwen' and j['request']['round'] == 3 for j in self.jobs.values()), 14)
        self.assertEqual(sum(j['request']['alias'] == 'deepseek' and j['request']['round'] == 3 for j in self.jobs.values()), 17)
        self.assertEqual(self.calls, list(self.jobs))
        self.assertEqual(len(self.jobs), 2 * len(self.manifest['selected_cases']))
        for job in self.jobs.values():
            q = job['request']
            self.assertGreaterEqual(q['round'], 2)
            self.assertEqual(q['phase'], 'remaining')
            originals = [z for z in REQUESTS if z['case_id'] == q['case_id'] and z['alias'] == q['alias']]
            self.assertTrue(any(z['body'] == q['body'] for z in originals))
            labels = [z for z in self.manifest['baseline_legal_observations'].values()
                      if z['request_id'].startswith(q['case_id'] + '--' + q['alias'] + '--')]
            self.assertEqual(job['comparison_baseline']['round'], max(z['round'] for z in labels))
            raw = r.read(x.out(self.run) / 'raw' / (q['id'] + '.json'))
            self.assertNotIn('reasoning_content', json.dumps(raw))
            if q['round'] >= 3:
                self.assertFalse((self.run / 'raw' / (q['id'] + '.json')).exists())
        self.preserved()
        before = self.http.call_count
        x.execute(self.run)
        self.assertEqual(self.http.call_count, before)
        self.key.reset_mock()
        report = x.report(self.run)
        self.key.assert_not_called()
        self.assertEqual(report['new_calls'], len(self.jobs))
        self.assertTrue(all(s['selected_self_label_change'][alias]['numerator'] == 0
                            for s in report['strata'] for alias in x.ALIASES))
        self.assertEqual(report['global_statuses']['submitted'], 1)
        self.assertEqual(report['global_statuses']['unknown'], 1)
        self.assertTrue((x.out(self.run) / 'paired-review.json').exists())

    def test_quarantine_cases_excluded_and_glm_forbidden(self):
        chosen = {z['case_id'] for z in self.manifest['selected_cases']}
        self.assertNotIn('SocialTC-1345', chosen)
        self.assertNotIn('ToxiCN-train-1106', chosen)
        for job in self.jobs.values():
            self.assertFalse(r.quarantined(self.before, job['request']))
            self.assertNotEqual(job['request']['alias'], 'glm')
        # Same-body alias retry is forbidden even with a new request ID.
        q = copy.deepcopy(next(q for q in REQUESTS if q['id'] == 'ToxiCN-train-1106--qwen--r1'))
        q.update(id='synthetic-alias', alias='newalias')
        self.assertTrue(r.quarantined(self.before, q))
        m = copy.deepcopy(self.manifest)
        m['jobs'][0]['request']['alias'] = 'glm'
        r.atomic(x.out(self.run) / 'manifest.json', m)
        with self.assertRaises(r.CheckFailure):
            x.execute(self.run)
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_stop_finishes_current_and_resume_no_duplicate(self):
        stop = self.run / 'stop-after-current.json'
        r.atomic(stop, {})
        x.execute(self.run)
        self.key.assert_not_called()
        self.http.assert_not_called()
        stop.unlink()
        def stopping(body, key):
            raw = self.respond(body, key)
            r.atomic(stop, {})
            return raw
        self.http.side_effect = stopping
        x.execute(self.run)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(r.ledger(self.c)['entries'][-1]['status'], 'returned')
        self.preserved()
        stop.unlink()
        self.http.side_effect = self.respond
        x.execute(self.run)
        self.assertEqual(self.calls, list(self.jobs))

    def test_failures_block_restart_and_baseline_unchanged(self):
        def bad(body, key):
            raw = self.respond(body, key)
            raw['usage']['completion_tokens_details']['reasoning_tokens'] = True
            return raw
        for kind in ('network', 'parameter'):
            with self.subTest(kind=kind):
                r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.state))
                self.http.reset_mock()
                self.http.side_effect = (r.NetworkFailure({'type': 'timeout', 'http_status': None})
                                         if kind == 'network' else bad)
                for _ in range(2):
                    with self.assertRaises(r.CheckFailure):
                        x.execute(self.run)
                self.assertEqual(self.http.call_count, 1)
                self.assertTrue(x.report(self.run)['restart_blocked'])
                self.preserved()

    def test_lock_and_baseline_digest(self):
        changed = copy.deepcopy(self.state)
        changed['entries'][0]['reserve_cny'] = '0'
        r.atomic(Path(self.c['global_ledger']), changed)
        with self.assertRaises(r.CheckFailure):
            x.execute(self.run)
        lock = Path(self.c['global_ledger'] + '.lock')
        lock.write_text('external-test-owner', 'ascii')
        with self.assertRaises(r.CheckFailure):
            x.execute(self.run)
        self.assertEqual(lock.read_text('ascii'), 'external-test-owner')
        self.key.assert_not_called()
        self.http.assert_not_called()


if __name__ == '__main__':
    unittest.main()
