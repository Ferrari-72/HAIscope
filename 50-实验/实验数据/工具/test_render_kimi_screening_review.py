"""Temporary synthetic formatting and old/new-source binding checks; no API or production writes."""
import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('kimi_review', Path(__file__).with_name('render_kimi_screening_review.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ReviewTests(unittest.TestCase):
    def test_synthetic_sixty_failed_kimi_and_missing_qwen(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / 'guides').mkdir()
            for task in ('SocialTC', 'ToxiCN'):
                (run / 'guides' / (task + '.md')).write_text('SYNTHETIC_GUIDE', encoding='utf-8')
            cases = [{'id': 'SocialTC-0072' if i == 0 else f'synthetic-{i}',
                      'task': 'SocialTC' if i < 30 else 'ToxiCN',
                      'sampling_type': 'random' if i % 30 < 10 else 'boundary', 'text': '合成测试文本'}
                     for i in range(60)]
            requests = []
            formal = []
            entries = []
            pairs = []
            value = {'label': 'SYNTHETIC_LABEL', 'reason': 'SYNTHETIC_REASON', 'evidence': ['合成'], 'target': '无'}
            payloads = {}
            for i, case in enumerate(cases):
                answers = {}
                for alias in ('qwen', 'deepseek', 'kimi'):
                    rid = f'{case["id"]}--{alias}--r1'
                    q = {'id': rid, 'case_id': case['id'], 'phase': 'remaining', 'alias': alias, 'task': case['task']}
                    if alias == 'kimi':
                        formal.append({'request': q})
                    else:
                        requests.append(q)
                    failed = (i == 0 and alias == 'kimi') or (i == 1 and alias == 'qwen')
                    segment = m.k.SEGMENT if alias == 'kimi' and i >= 25 else m.k.k.SEGMENT if alias == 'kimi' else 'original'
                    e = {'request_id': rid, 'status': 'returned', 'usage_valid': True,
                         'issues': ['truncation', 'invalid_json'] if failed else [], 'execution_segment': segment}
                    entries.append(e)
                    folder = (m.k.out(run) if i >= 25 else m.k.k.out(run)) if alias == 'kimi' else run
                    payloads[folder / 'raw' / (rid + '.json')] = {'synthetic': True, 'failed': failed, 'value': value}
                    if not failed:
                        answers[alias] = value
                pairs.append({'case_id': case['id'], 'answers': answers})
            new = [e for e in entries if e['execution_segment'] == m.k.SEGMENT]
            state = {'entries': [e for e in entries if e not in new] +
                     [{'request_id': f'padding-{i}'} for i in range(358 - (len(entries) - len(new)))] + new}
            report = {'new_calls': 35, 'kimi_calls': 66, 'new_statuses': {'returned': 35},
                      'stage_calls': {'remaining': 35}, 'baseline_entries_digest': 'synthetic-digest'}
            data = {'status': 'unreviewed', 'pairs': pairs}
            def read(path):
                if path == m.k.out(run) / 'report.json':
                    return report
                if path == m.k.out(run) / 'paired-review.json':
                    return data
                if path == m.k.k.out(run) / 'manifest.json':
                    return {'jobs': formal}
                if path == run / 'cases.json':
                    return cases
                if path == run / 'requests.json':
                    return requests
                if path in payloads:
                    return payloads[path]
                raise AssertionError('Unexpected file access: ' + str(path))
            def parse(raw, request, c):
                return (None, ['invalid_json']) if raw['failed'] else (raw['value'], [])
            manifest = {'jobs': formal[25:], 'baseline_entries_digest': 'synthetic-digest'}
            config = {'labels': {task: ['SYNTHETIC_LABEL'] for task in ('SocialTC', 'ToxiCN')}}
            with patch.object(m.k, 'load', return_value=(config, [], manifest, 'synthetic-seal')), \
                    patch.object(m.r, 'ledger', return_value=state), \
                    patch.object(m.k, 'validate') as validate, patch.object(m.r, 'read', side_effect=read), \
                    patch.object(m.r, 'parse', side_effect=parse), \
                    patch.object(m.r, 'secret', side_effect=AssertionError('no keys')) as secret, \
                    patch.object(m.r, 'http_json', side_effect=AssertionError('no HTTP')) as http:
                documents, count = m.build(run)
                validate.assert_called_once_with(run, manifest, 'synthetic-seal', state, diagnostic=True)
                self.assertEqual(len(documents), 4)
                self.assertEqual(count, 178)
                for name in ('01-原文与指南-先判断.md', '02-人工记录空表.md'):
                    self.assertNotIn('SYNTHETIC_LABEL', documents[name])
                    self.assertNotIn('SYNTHETIC_REASON', documents[name])
                self.assertIn('SYNTHETIC_GUIDE', documents['01-原文与指南-先判断.md'])
                after = documents['03-三模型答案对照-判断后读.md']
                self.assertEqual(after.count('SYNTHETIC_LABEL'), 178)
                self.assertEqual(after.count('无可比合法标签'), 2)
                self.assertIn('truncation, invalid_json', after)
                self.assertIn('一轮Kimi不能评价其自身稳定性', after)
                self.assertEqual(documents['02-人工记录空表.md'].count('|synthetic-'), 59)
                self.assertIn('|SocialTC-0072|', documents['02-人工记录空表.md'])
                # Reject forged saved answers rather than filling the failed original response.
                saved = copy.deepcopy(data)
                data['pairs'][0]['answers']['kimi'] = value
                with self.assertRaises(m.r.CheckFailure):
                    m.build(run)
                data.clear()
                data.update(saved)
                data['pairs'][0] = copy.deepcopy(data['pairs'][1])
                with self.assertRaises(m.r.CheckFailure):
                    m.build(run)
                secret.assert_not_called()
                http.assert_not_called()


if __name__ == '__main__':
    unittest.main()
