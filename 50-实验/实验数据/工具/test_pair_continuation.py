"""Isolated pair-continuation tests. No real credentials, network or ledger writes."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('runner', Path(__file__).with_name('multimodel_diagnostic.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class PairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name) / 'run'
        self.run.mkdir()
        source = r.DEFAULT_RUN
        self.c, self.requests = r.package(source)
        self.c = copy.deepcopy(self.c)
        ledger = copy.deepcopy(r.ledger(self.c))
        historical_plan = r.pair_continuation(source, self.c, self.requests)
        baseline_count = historical_plan['baseline_ledger_entries']
        self.assertEqual(baseline_count, 191)
        # This scenario starts before the 124 historical continuation calls,
        # not at the current production ledger tail. Verify the sealed prefix
        # before rebinding only the isolated fixture's run/frozen identity.
        ledger['entries'] = ledger['entries'][:baseline_count]
        self.assertEqual(len(ledger['entries']), baseline_count)
        self.assertEqual(r.digest(ledger['entries']), historical_plan['baseline_entries_digest'])
        self.assertEqual({e['request_id']: r.digest(e) for e in ledger['entries']
                          if e['status'] in r.QUARANTINE}, historical_plan['preserved_unresolved'])
        self.c['global_ledger'] = str(Path(self.tmp.name) / 'ledger.json')
        for name in ('cases.json', 'guides/SocialTC.md', 'guides/ToxiCN.md', 'requests.json',
                     'execution-hold.json', 'pair-continuation-v1.json'):
            p = self.run / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes((source / name).read_bytes())
        self.fast = patch.object(r.os, 'fsync').start()
        self.addCleanup(patch.stopall)
        r.atomic(self.run / 'configuration/frozen-models.json', self.c)
        r.atomic(self.run / 'frozen.json', r.hashes(self.run))
        for e in ledger['entries']:
            e['run'] = str(self.run.resolve())
            e['frozen_sha256'] = r.sha(self.run / 'frozen.json')
        r.atomic(Path(self.c['global_ledger']), ledger)
        plan = r.read(self.run / 'pair-continuation-v1.json')
        plan['frozen_sha256'] = r.sha(self.run / 'frozen.json')
        plan['hold_sha256'] = r.sha(self.run / 'execution-hold.json')
        plan['baseline_entries_digest'] = r.digest(ledger['entries'])
        plan['preserved_unresolved'] = {e['request_id']: r.digest(e) for e in ledger['entries'] if e['status'] == 'submitted'}
        r.atomic(self.run / 'pair-continuation-v1.json', plan)
        r.atomic(self.run / 'preflight.json', {'frozen_sha256': r.sha(self.run / 'frozen.json')})
        self.key = patch.object(r, 'secret', return_value='synthetic-test-key').start()
        self.http = patch.object(r, 'http_json', side_effect=self.raw).start()
        self.plan = plan
        self.before = copy.deepcopy(ledger['entries'])

    def raw(self, body, key):
        task = 'ToxiCN' if '0 = non-toxic' in body['messages'][0]['content'] else 'SocialTC'
        return {'model': body['model'], 'usage': {'prompt_tokens': 20, 'completion_tokens': 10,
                'total_tokens': 30, 'completion_tokens_details': {'reasoning_tokens': 0}},
                'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps({
                'label': '无毒' if task == 'ToxiCN' else '生活常识', 'target': '无',
                'evidence': [body['messages'][1]['content'][:3]], 'reason': '合成测试'}, ensure_ascii=False)}}]}

    def execute(self):
        return r.execute(self.run, 'remaining', ['glm'], pair_only=True)

    def test_124_requests_unchanged_unknown_preserved_and_no_retry(self):
        self.execute()
        state = r.ledger(self.c)
        self.assertEqual(state['entries'][:191], self.before)
        self.assertEqual(len(state['entries']), 315)
        self.assertEqual(self.http.call_count, 124)
        self.assertEqual([e['request_id'] for e in state['entries'][191:]], self.plan['request_ids'])
        self.assertTrue(all(e['execution_segment'] == 'pair-continuation-v1' for e in state['entries'][191:]))
        self.execute()
        self.assertEqual(self.http.call_count, 124)

    def test_reasoning_anomaly_stops_and_cannot_restart(self):
        def bad(body, key):
            raw = self.raw(body, key)
            raw['usage']['completion_tokens_details']['reasoning_tokens'] = 1
            return raw
        self.http.side_effect = bad
        with self.assertRaises(r.CheckFailure):
            self.execute()
        self.assertEqual(self.http.call_count, 1)
        with self.assertRaises(r.CheckFailure):
            self.execute()
        self.assertEqual(self.http.call_count, 1)

    def test_new_network_unknown_stops_and_cannot_restart(self):
        self.http.side_effect = r.NetworkFailure({'type': 'timeout', 'http_status': None, 'timeout': True})
        with self.assertRaises(r.CheckFailure):
            self.execute()
        with self.assertRaises(r.CheckFailure):
            self.execute()
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(r.ledger(self.c)['entries'][:191], self.before)

    def test_stop_mark_never_reads_key(self):
        r.atomic(self.run / 'stop-after-current.json', {'stop': True})
        self.execute()
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_hold_still_blocks_original_executor(self):
        with self.assertRaises(r.CheckFailure):
            r.execute(self.run, 'remaining', ['glm'])
        self.key.assert_not_called()
        self.http.assert_not_called()

    def test_manifest_cannot_select_glm(self):
        plan = copy.deepcopy(self.plan)
        plan['request_ids'][0] = next(q['id'] for q in self.requests if q['phase'] == 'remaining' and q['alias'] == 'glm')
        r.atomic(self.run / 'pair-continuation-v1.json', plan)
        with self.assertRaises(r.CheckFailure):
            self.execute()
        self.key.assert_not_called()
        self.http.assert_not_called()


if __name__ == '__main__':
    unittest.main()
