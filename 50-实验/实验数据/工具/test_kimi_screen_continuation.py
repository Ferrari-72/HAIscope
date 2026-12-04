"""Isolated compact history; no production prepare/run, credentials or HTTP.
Only fixture hashes are stat-cached; all 358 request/ledger bindings remain checked.
"""
import copy
import importlib.util
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


m = module('continuation_test', 'kimi_screen_continuation.py')
r = m.r
fixture = module('continuation_fixture', 'test_kimi_model_screening.py')


class ContinuationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old = fixture.KimiTests
        old.setUpClass()
        cls.addClassCleanup(old.doClassCleanups)
        cls.run_dir = old.run_dir
        cls.c = old.c
        # Reuse compact 327-entry setup, then preserve real old Kimi outcomes.
        state = copy.deepcopy(old.before)
        prior_tail = r.read(m.out(r.DEFAULT_RUN) / 'manifest.json')['baseline_entries'][327:358]
        frozen = r.sha(cls.run_dir / 'frozen.json')
        seal = r.sha(m.k.out(cls.run_dir) / 'manifest.json')
        for original in prior_tail:
            e = copy.deepcopy(original)
            e.update(run=str(cls.run_dir.resolve()), frozen_sha256=frozen, manifest_sha256=seal)
            state['entries'].append(e)
            for kind in ('raw', 'usage', 'parsed'):
                src = m.k.out(r.DEFAULT_RUN) / kind / (e['request_id'] + '.json')
                dst = m.k.out(cls.run_dir) / kind / src.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
        r.atomic(Path(cls.c['global_ledger']), state)
        cls.before = copy.deepcopy(state)
        cache = {}
        real_sha = r.sha
        def cached_sha(path):
            path = Path(path)
            st = path.stat()
            key = (str(path), st.st_mtime_ns, st.st_size)
            if key not in cache:
                cache[key] = real_sha(path)
            return cache[key]
        for runner in (r, m.k.r, m.k.old.r):
            patch.object(runner, 'sha', side_effect=cached_sha).start()
        patch.object(r.os, 'fsync').start()
        cls.prepared = m.prepare(cls.run_dir)
        cls.manifest = r.read(m.out(cls.run_dir) / 'manifest.json')
        cls.jobs = {j['request']['id']: j for j in cls.manifest['jobs']}
        cls.frozen = r.hashes(cls.run_dir)
        cls.pins = {name: r.sha(cls.run_dir / name) for name in cls.manifest['baseline_artifact_hashes']}

    def setUp(self):
        r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
        for name in ('raw', 'usage', 'parsed', 'errors'):
            shutil.rmtree(m.out(self.run_dir) / name, ignore_errors=True)
        key_patch = patch.object(r, 'secret', return_value='mock-only')
        http_patch = patch.object(r, 'http_json', side_effect=self.respond)
        self.key, self.http = key_patch.start(), http_patch.start()
        self.addCleanup(key_patch.stop)
        self.addCleanup(http_patch.stop)

    def respond(self, body, key):
        state = r.ledger(self.c)
        e = state['entries'][-1]
        self.assertEqual(e['status'], 'submitted')
        self.assertIsNone(e['cost_cny'])
        self.assertGreater(r.number(e['reserve_cny']), 0)
        q = self.jobs[e['request_id']]['request']
        self.assertEqual(body, q['body'])
        return fixture.KimiTests.response(q, m.k.RESPONSE_MODEL_IDS[1])

    def preserved(self):
        self.assertEqual(r.ledger(self.c)['entries'][:358], self.before['entries'])
        self.assertEqual(r.hashes(self.run_dir), self.frozen)
        for name, digest in self.pins.items():
            self.assertEqual(r.sha(self.run_dir / name), digest)

    def test_01_prepare_source_first_one(self):
        self.assertEqual(self.prepared['sanity_calls'], 0)
        self.assertEqual(len(self.jobs), 35)
        self.assertEqual(self.manifest['authorization'], '继续测')
        self.assertEqual(self.manifest['source_authorization'], m.k.QUOTE)
        prior = r.read(m.k.out(self.run_dir) / 'manifest.json')
        attempted = {e['request_id'] for e in self.before['entries']}
        self.assertEqual(self.manifest['jobs'], [j for j in prior['jobs'] if j['request']['phase'] == 'remaining' and j['request']['id'] not in attempted])
        self.assertNotIn('SocialTC-0072--kimi--r1', self.jobs)
        self.assertEqual(m.k.x.BASELINE_COUNT, 327)
        with self.assertRaises(r.CheckFailure):
            m.execute(self.run_dir, 'sanity')
        self.key.assert_not_called()
        m.execute(self.run_dir, limit=1)
        m.execute(self.run_dir, limit=1)
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(r.ledger(self.c)['entries'][-1]['request_id'], 'SocialTC-0546--kimi--r1')
        self.preserved()
        print('CONTINUATION_PREPARE_SOURCE_FIRST_ONE_OK', flush=True)

    def test_02_anomalies_tamper_budget_lock(self):
        for kind in ('network', 'reasoning', 'missing-reasoning', 'reasoning-content', 'truncation', 'identity', 'missing-usage', 'invalid-json'):
            with self.subTest(kind=kind):
                r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
                self.http.reset_mock()
                def bad(body, key):
                    raw = self.respond(body, key)
                    if kind == 'reasoning':
                        raw['usage']['completion_tokens_details']['reasoning_tokens'] = 1
                    elif kind == 'missing-reasoning':
                        raw['usage'].pop('completion_tokens_details')
                    elif kind == 'reasoning-content':
                        raw['choices'][0]['message']['reasoning_content'] = 'never-persist'
                    elif kind == 'truncation':
                        raw['choices'][0]['finish_reason'] = 'length'
                    elif kind == 'identity':
                        raw['model'] = 'other'
                    elif kind == 'missing-usage':
                        raw.pop('usage')
                    elif kind == 'invalid-json':
                        raw['choices'][0]['message']['content'] = '{'
                    return raw
                self.http.side_effect = r.NetworkFailure({'type': 'timeout', 'http_status': None}) if kind == 'network' else bad
                for _ in range(2):
                    with self.assertRaises(r.CheckFailure):
                        m.execute(self.run_dir)
                self.assertEqual(self.http.call_count, 1)
                self.assertTrue(m.report(self.run_dir)['restart_blocked'])
                self.preserved()
        r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
        self.http.reset_mock()
        for name in ('execution-hold.json', 'kimi-model-screen-v1/manifest.json',
                     'kimi-model-screen-v1/raw/SocialTC-0072--kimi--r1.json',
                     'kimi-model-screen-v1/usage/SocialTC-0072--kimi--r1.json',
                     'kimi-model-screen-v1/parsed/SocialTC-0072--kimi--r1.json',
                     'third-model-screen-v1/seal.json', 'guides/SocialTC.md'):
            path = self.run_dir / name
            saved = path.read_bytes()
            try:
                r.atomic(path, {'tampered': True})
                with self.assertRaises((r.CheckFailure, m.k.r.CheckFailure, m.k.old.r.CheckFailure)):
                    m.execute(self.run_dir)
            finally:
                path.write_bytes(saved)
        changed = copy.deepcopy(self.before)
        changed['entries'][0]['cost_cny'] = '1000'
        r.atomic(Path(self.c['global_ledger']), changed)
        with self.assertRaises(r.CheckFailure):
            m.execute(self.run_dir)
        r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
        with patch.object(r, 'budget', side_effect=r.CheckFailure('test budget blocked')):
            with self.assertRaises(r.CheckFailure):
                m.execute(self.run_dir)
        with r.locked(self.c['global_ledger']):
            with self.assertRaises(r.CheckFailure):
                m.execute(self.run_dir)
        self.http.assert_not_called()
        self.preserved()
        print('CONTINUATION_ANOMALIES_BINDINGS_BUDGET_LOCK_OK', flush=True)

    def test_03_full_35_once(self):
        m.execute(self.run_dir)
        self.assertEqual(self.http.call_count, 35)
        m.execute(self.run_dir)
        self.assertEqual(self.http.call_count, 35)
        self.key.reset_mock()
        result = m.report(self.run_dir)
        self.key.assert_not_called()
        self.assertEqual(result['new_calls'], 35)
        self.assertEqual(result['kimi_calls'], 66)
        self.assertEqual(result['new_issues'], {})
        self.assertFalse(result['restart_blocked'])
        self.assertTrue(result['original_segment_restart_blocked'])
        self.assertEqual(sum(row['formal_distinct_questions'] for row in result['strata']), 60)
        self.assertEqual(sum(row['legal_coverage']['kimi'] for row in result['strata']), 59)
        pairs = r.read(m.out(self.run_dir) / 'paired-review.json')['pairs']
        self.assertEqual(len(pairs), 60)
        self.assertNotIn('kimi', next(v for v in pairs if v['case_id'] == 'SocialTC-0072')['answers'])
        self.preserved()
        print('CONTINUATION_FULL_35_MOCK_OK', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
