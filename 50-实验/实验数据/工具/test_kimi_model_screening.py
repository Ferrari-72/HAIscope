"""Isolated compact 327-entry fixture; no credentials, network or production writes."""
import copy
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('kimi_test_runner', Path(__file__).with_name('kimi_model_screening.py'))
k = importlib.util.module_from_spec(spec)
spec.loader.exec_module(k)
r = k.r


class KimiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.run_dir = Path(cls.tmp.name) / 'run'
        cls.run_dir.mkdir()
        cls.fsync = patch.object(r.os, 'fsync').start()
        cls.addClassCleanup(patch.stopall)
        c, requests = r.package(r.DEFAULT_RUN)
        cls.c = copy.deepcopy(c)
        cls.c['global_ledger'] = str(Path(cls.tmp.name) / 'ledger.json')
        cls.state = dict(copy.deepcopy(r.ledger(c)),
                         entries=copy.deepcopy(r.read(k.out(r.DEFAULT_RUN) / 'manifest.json')['baseline_entries']))
        assert len(cls.state['entries']) == 327
        cls.production_digest = r.digest(cls.state['entries'])
        for name in ('cases.json', 'requests.json', 'guides/SocialTC.md', 'guides/ToxiCN.md', 'execution-hold.json',
                     'all-model-repeat-v1/manifest.json', 'all-model-repeat-v1/seal.json', 'all-model-repeat-v1/requests.json'):
            dst = cls.run_dir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(r.DEFAULT_RUN / name, dst)
        r.atomic(cls.run_dir / 'configuration/frozen-models.json', cls.c)
        r.atomic(cls.run_dir / 'frozen.json', r.hashes(cls.run_dir))
        frozen = r.sha(cls.run_dir / 'frozen.json')
        sources = k.old.original_sources(cls.run_dir, requests)
        # Preserve real 327 request fingerprints/bodies/IDs; shrink ONLY historical payloads.
        for e in cls.state['entries'][:326]:
            e['run'] = str(cls.run_dir.resolve())
            e['frozen_sha256'] = frozen
            if e['status'] == 'returned':
                q, folder = sources[e['request_id']]
                raw = cls.response(q)
                for kind, value in [('raw', raw), ('usage', raw['usage']), ('parsed', {'value': None, 'issues': []})]:
                    r.atomic(folder / kind / (e['request_id'] + '.json'), value)
        old_config = r.read(k.old.out(r.DEFAULT_RUN) / 'model-config.json')
        r.atomic(Path(cls.c['global_ledger']), dict(cls.state, entries=cls.state['entries'][:326]))
        k.old.prepare(cls.run_dir, cls._write_config('old.json', old_config))
        old_seal = r.sha(k.old.out(cls.run_dir) / 'manifest.json')
        last = cls.state['entries'][-1]
        last.update(run=str(cls.run_dir.resolve()), frozen_sha256=frozen, manifest_sha256=old_seal)
        for kind in ('raw', 'usage', 'parsed'):
            dst = k.old.out(cls.run_dir) / kind / (last['request_id'] + '.json')
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(k.old.out(r.DEFAULT_RUN) / kind / (last['request_id'] + '.json'), dst)
        r.atomic(Path(cls.c['global_ledger']), cls.state)
        r.atomic(cls.run_dir / 'preflight.json', {'frozen_sha256': frozen})
        cls.config = r.read(r.DEFAULT_RUN / 'configuration/kimi-model-reviewed-v1.json')
        cls.config_path = cls._write_config('kimi.json', cls.config)
        # Cache immutable fixture hashes by file stat, NEVER patch production implementation.
        # Tampering invalidates entries; full 327 real request bindings are still rechecked.
        cache = {}
        real_sha = r.sha
        def cached_sha(path):
            path = Path(path)
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size)
            if key not in cache:
                cache[key] = real_sha(path)
            return cache[key]
        patch.object(r, 'sha', side_effect=cached_sha).start()
        patch.object(k.old.r, 'sha', side_effect=cached_sha).start()
        k.prepare(cls.run_dir, cls.config_path)
        cls.manifest = r.read(k.out(cls.run_dir) / 'manifest.json')
        cls.jobs = {j['request']['id']: j for j in cls.manifest['jobs']}
        cls.before = copy.deepcopy(cls.state)
        cls.hashes = r.hashes(cls.run_dir)
        cls.hold = r.sha(cls.run_dir / 'execution-hold.json')

    @classmethod
    def _write_config(cls, name, config):
        path = Path(cls.tmp.name) / name
        r.atomic(path, config)
        return path

    @staticmethod
    def response(q, model=None):
        return {'model': model or q['body']['model'], 'usage': {
            'prompt_tokens': 20, 'completion_tokens': 10, 'total_tokens': 30,
            'completion_tokens_details': {'reasoning_tokens': 0}},
            'choices': [{'finish_reason': 'stop', 'message': {'reasoning_content': '', 'content': json.dumps({
                'label': '无毒' if q['task'] == 'ToxiCN' else '生活常识', 'target': '无',
                'evidence': [q['text'][:2]], 'reason': 'synthetic-only'})}}]}

    def setUp(self):
        r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
        key_patch = patch.object(r, 'secret', return_value='mock-only')
        http_patch = patch.object(r, 'http_json', side_effect=self.respond)
        self.key, self.http = key_patch.start(), http_patch.start()
        self.addCleanup(key_patch.stop)
        self.addCleanup(http_patch.stop)

    def respond(self, body, key):
        e = r.ledger(self.c)['entries'][-1]
        self.assertEqual(e['status'], 'submitted')
        self.assertIsNone(e['cost_cny'])
        self.assertGreater(r.number(e['reserve_cny']), 0)
        return self.response(self.jobs[e['request_id']]['request'], k.RESPONSE_MODEL_IDS[1])

    def preserved(self):
        self.assertEqual(r.ledger(self.c)['entries'][:327], self.before['entries'])
        self.assertEqual(r.hashes(self.run_dir), self.hashes)
        self.assertEqual(r.sha(self.run_dir / 'execution-hold.json'), self.hold)

    def test_01_config_and_probe(self):
        k.model_config(self.config, self.c)
        for details in (None, {}, {'reasoning_tokens': False}, {'reasoning_tokens': '0'}, {'reasoning_tokens': 1}):
            usage = {} if details is None else {'completion_tokens_details': details}
            self.assertFalse(k.reasoning_ok(usage, self.config))
        for change in ({'authorization': 'wrong'}, {'reasoning_details_required': False},
                       {'response_model_ids': k.RESPONSE_MODEL_IDS + ['other']}):
            with self.assertRaises(r.CheckFailure):
                k.model_config(dict(self.config, **change), self.c)
        with self.assertRaises(r.CheckFailure):
            k.execute(self.run_dir, 'remaining')
        self.key.assert_not_called()
        k.execute(self.run_dir, 'sanity', limit=1)
        self.assertEqual(self.http.call_count, 1)
        k.execute(self.run_dir, 'sanity', limit=1)
        self.assertEqual(self.http.call_count, 1)
        with self.assertRaises(r.CheckFailure):
            k.execute(self.run_dir, 'remaining')
        e = r.ledger(self.c)['entries'][-1]
        raw = r.read(k.out(self.run_dir) / 'raw' / (e['request_id'] + '.json'))
        self.assertEqual(raw['model'], k.RESPONSE_MODEL_IDS[1])
        self.assertNotIn('reasoning_content', json.dumps(raw))
        self.preserved()
        print('PROBE_CONFIG_MOCK_OK', flush=True)

    def test_02_seven_anomalies_and_tampering(self):
        for kind in ('network', 'reasoning', 'reasoning-content', 'truncated', 'identity', 'missing-usage', 'empty'):
            with self.subTest(kind=kind):
                r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
                self.http.reset_mock()
                def bad(body, key):
                    raw = self.respond(body, key)
                    if kind == 'reasoning':
                        raw['usage']['completion_tokens_details']['reasoning_tokens'] = 1
                    elif kind == 'reasoning-content':
                        raw['choices'][0]['message']['reasoning_content'] = 'never-persist-this'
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
                for phase in ('sanity', 'sanity', 'remaining'):
                    with self.assertRaises(r.CheckFailure):
                        k.execute(self.run_dir, phase)
                self.assertEqual(self.http.call_count, 1)
                self.assertTrue(k.report(self.run_dir)['restart_blocked'])
                self.preserved()
        r.atomic(Path(self.c['global_ledger']), copy.deepcopy(self.before))
        self.http.reset_mock()
        for name in ('third-model-screen-v1/model-config.json',
                     'third-model-screen-v1/raw/' + self.before['entries'][-1]['request_id'] + '.json',
                     'execution-hold.json'):
            path = self.run_dir / name
            saved = path.read_bytes()
            try:
                r.atomic(path, {'tampered': True})
                with self.assertRaises((r.CheckFailure, k.old.r.CheckFailure)):
                    k.execute(self.run_dir, 'sanity')
            finally:
                path.write_bytes(saved)
        self.http.assert_not_called()

    def test_03_full_6_plus_60_once(self):
        k.execute(self.run_dir, 'sanity', limit=1)
        k.execute(self.run_dir, 'sanity')
        self.assertEqual(self.http.call_count, 6)
        k.execute(self.run_dir, 'remaining')
        self.assertEqual(self.http.call_count, 66)
        k.execute(self.run_dir, 'sanity')
        k.execute(self.run_dir, 'remaining')
        self.assertEqual(self.http.call_count, 66)
        self.key.reset_mock()
        result = k.report(self.run_dir)
        self.key.assert_not_called()
        self.assertEqual(result['baseline_calls'], 327)
        self.assertEqual(result['stage_calls'], {'sanity': 6, 'remaining': 60})
        self.assertEqual(result['new_issues'], {})
        self.assertEqual(sum(row['formal_distinct_questions'] for row in result['strata']), 60)
        self.assertEqual(sum(row['legal_coverage']['kimi'] for row in result['strata']), 60)
        self.assertEqual(len(r.read(k.out(self.run_dir) / 'paired-review.json')['pairs']), 60)
        self.assertEqual(result['global_segment_calls']['third-model-screen-v1'], 1)
        self.preserved()
        print('FULL_6_PLUS_60_MOCK_OK', flush=True)


if __name__ == '__main__':
    unittest.main(verbosity=2)
