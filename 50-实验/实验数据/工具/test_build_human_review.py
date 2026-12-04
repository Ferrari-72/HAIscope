"""Synthetic local reader checks; no production files, credentials or HTTP."""
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('reader_under_test', Path(__file__).with_name('build_human_review.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ReaderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        self.entries = []
        cases = []; pairs = []; repeats = []; requests = []
        for i in range(18):
            cid = f'fixture-{i:02d}'
            cases.append({'id': cid, 'task': 'ToxiCN', 'sampling_type': 'random', 'text': f'ORIGINAL_{i}'})
            answers = {}
            for alias in ('qwen', 'deepseek', 'kimi'):
                value = {'label': 'A' if alias == 'qwen' else 'B', 'reason': 'ANSWER_ONLY', 'evidence': ['EVIDENCE_ONLY']}
                answers[alias] = value
                rid = f'{cid}--{alias}--r1'
                self.entries.append({'request_id': rid, 'status': 'returned', 'usage_valid': True})
                if alias == 'kimi':
                    continue
                rid2 = f'{cid}--{alias}--r2'
                self.entries.append({'request_id': rid2, 'status': 'returned', 'usage_valid': True,
                                     'execution_segment': 'all-model-repeat-v1' if i == 0 else 'adaptive-disagreement-v1'})
                requests.append({'id': rid2})
                folder = self.run / 'all-model-repeat-v1' if i == 0 else self.run
                self.save(folder / 'raw' / (rid2 + '.json'), value)
                repeats.append({'case_id': cid, 'model': alias, 'new_request_id': rid2,
                                'before': {'round': 1, 'request_id': rid, 'value': value}, 'after': {'value': value}})
            pairs.append({'case_id': cid, 'answers': answers})
        self.save(self.run / 'cases.json', cases)
        self.save(self.run / 'user-exposure.json', {'records': [{'case_id': 'fixture-00'}]})
        self.save(self.run / 'requests.json', requests)
        self.save(self.run / 'kimi-screen-continuation-v1/paired-review.json', {'pairs': pairs})
        self.save(self.run / 'all-model-repeat-v1/paired-review.json', {'pairs': repeats})
        renderer = types.SimpleNamespace(build=lambda run: None,
            r=types.SimpleNamespace(config=lambda run: {}, ledger=lambda c: {'entries': self.entries},
                                    parse=lambda raw, q, c: (raw, [])),
            k=types.SimpleNamespace(a=types.SimpleNamespace(response_label=lambda raw, q, c: raw['label'])))
        loader = types.SimpleNamespace(create_module=lambda spec: renderer, exec_module=lambda module: None)
        fake_spec = importlib.util.spec_from_loader('fixture_renderer', loader)
        self.load_patch = patch.object(m.importlib.util, 'spec_from_file_location', return_value=fake_spec)
        self.load_patch.start()
        self.addCleanup(self.load_patch.stop)

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    def test_first_read_isolated_and_one_record_per_case(self):
        docs, ids = m.build(self.run)
        self.assertEqual(len(ids), 18)
        first = docs['原文与指南.md']
        self.assertNotIn('ANSWER_ONLY', first)
        self.assertNotIn('EVIDENCE_ONLY', first)
        self.assertIn('已有答案暴露记录', first)
        self.assertEqual(docs['人工记录.md'].count('### 揭示前'), 18)
        self.assertNotIn('- [x]', docs['人工记录.md'])

    def test_each_answer_once_without_repeated_original(self):
        docs, _ = m.build(self.run)
        answers = docs['完整逐次答案.md']
        self.assertNotIn('ORIGINAL_', answers)
        for entry in self.entries:
            self.assertEqual(answers.count('`' + entry['request_id'] + '`'), 1)
        compact = docs['答案对照.md']
        self.assertNotIn('EVIDENCE_ONLY', compact)
        self.assertNotIn('请求：', compact)
        self.assertEqual(compact.count('ANSWER_ONLY'), 54)
        self.assertEqual(compact.count('本题完整逐次答案与证据'), 18)
        self.assertLess(len(compact), len(answers))

    def test_new_storage_links_and_default(self):
        self.assertEqual(m.DEFAULT_RUN, m._paths.PHYSICAL_ROOT / m.RUN_NAME)
        self.assertEqual(m.BASE, '50-实验/实验数据/' + m.RUN_NAME)
        docs, _ = m.build(self.run)
        self.assertIn('[[50-实验/实验数据/', docs['原文与指南.md'])
        self.assertIn('[[50-实验/人工审核/人工记录|', docs['原文与指南.md'])
        for text in docs.values():
            self.assertNotIn('70-实验数据/', text)

    def test_old_storage_rejected_before_io(self):
        for root in (m._paths.LEGACY_ROOT, m._paths.OLD_PHYSICAL_ROOT):
            with self.subTest(root=root), patch.object(Path, 'read_text', side_effect=AssertionError('Old I/O')):
                with self.assertRaises(ValueError):
                    m.build(root / m.RUN_NAME)

    def test_selected_count_mismatch_rejected(self):
        path = self.run / 'kimi-screen-continuation-v1/paired-review.json'
        pairs = m.read(path)['pairs']
        pairs[0]['answers'].pop('kimi')
        self.save(path, {'pairs': pairs})
        with self.assertRaises(AssertionError):
            m.build(self.run)


if __name__ == '__main__':
    unittest.main()
