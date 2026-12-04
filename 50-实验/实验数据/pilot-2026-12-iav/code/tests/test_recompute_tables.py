from collections import Counter
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from recompute import (
    ASK_ERRORS, ASK_GROUPS, ASK_METHODS, D9_PROXY_MODEL, PROXY_MODEL, TRIAGE_CELLS, XING_PROXY_MODEL,
    SocialAnnotationProvenance, asking_reason_prompt, asking_rows, check_stage_access, compare_cells, deletion_leak, deletion_windows,
    e2e_test_pool, oracle_cell, response_strings, table2_rows, triage_table, w2_xing_route,
)


class RecomputeTablesTests(unittest.TestCase):
    def test_w2_stage_streams_trial_order_and_acceptance_reference_sequence(self):
        start = datetime(2026, 12, 3, tzinfo=timezone.utc)
        end = start + timedelta(seconds=8)
        with TemporaryDirectory() as temporary:
            trials = Path(temporary) / 'trials.jsonl'
            log = Path(temporary) / 'ref_access.jsonl'
            trial_rows = [
                {'type': 'detection', 'method': 'random', 'selected': ['socialtc-1']},
                {'type': 'estimation', 'prefix': ['socialtc-2'], 'audit': {'S2': ['socialtc-3']}},
            ]
            trials.write_text(''.join(json.dumps(row) + '\n' for row in trial_rows), encoding='utf-8')
            access = [
                (1, '_random_outcomes', 'socialtc-1'),
                (2, '_audit_outcomes', 'socialtc-2'),
                (3, '_audit_outcomes', 'socialtc-3'),
                (5, '_audit_outcomes', 'toxicn-1'),
                (9, 'verify_case', 'socialtc-2'),
                (10, 'verify_case', 'socialtc-1'),
            ]

            def write_log():
                rows = ({'caller': f'__main__.{caller}', 'purpose': 'iav_verify', 'item_id': item,
                         'time': (start + timedelta(seconds=second)).isoformat()}
                        for second, caller, item in access)
                log.write_text(''.join(json.dumps(row) + '\n' for row in rows) + '{"unfinished":',
                               encoding='utf-8')

            def check():
                return check_stage_access(log, trials, start, end, ['socialtc-2', 'socialtc-1'])

            write_log()
            self.assertEqual(check(), (3, 2))
            access[1] = (2, '_audit_outcomes', 'socialtc-4')
            write_log()
            with self.assertRaisesRegex(ValueError, 'reference order differs at read 2'):
                check()

    def test_table7_excludes_only_the_fixed_sessions_candidate(self):
        all_test = set(range(100))
        audits = {('selected', 'A'): list(range(40)), ('selected', 'B'): list(range(20, 60)),
                  ('other', 'A'): list(range(60, 100)), ('other', 'B'): list(range(40, 80))}
        pool, budget = e2e_test_pool(all_test, {1, 61, 'dev'}, 'selected', audits)
        self.assertEqual(pool, set(range(60, 100)) - {61})
        self.assertEqual(budget, 40)
        self.assertEqual(e2e_test_pool(all_test, {61, 'dev'}, 'none', audits), (all_test - {61}, 0))
        with self.assertRaisesRegex(ValueError, 'two complete'):
            e2e_test_pool(all_test, set(), 'selected', audits | {('selected', 'A'): [1] * 40})

    def test_reason_leak_exemption_uses_only_the_trusted_guide_field(self):
        exact = 'removed'
        windows, deleted = deletion_windows('removed|abcdefgh', exact)
        fields = {'guide': 'abcdefgh', 'text': 'sample', 'label': 'label'}
        prompt, leaked = asking_reason_prompt('<{guide}> {text}:{label}', fields, exact, windows, deleted)
        self.assertEqual(prompt, '<abcdefgh> sample:label')
        self.assertFalse(leaked)
        self.assertTrue(asking_reason_prompt('<{guide}> {text}', fields | {'text': 'abcdefgh'},
                                             exact, windows, deleted)[1])
        self.assertTrue(asking_reason_prompt('ab{guide}{text}', fields | {'guide': 'cdefgh', 'text': ''},
                                             exact, windows, deleted)[1])
        self.assertTrue(asking_reason_prompt('<{guide}>', fields | {'guide': 'removed'},
                                             exact, windows, deleted)[1])
        payload = json.loads(r'{"ok":[{"\u0061bcdefgh": 1}]}')
        self.assertTrue(any(deletion_leak(value, exact, windows, deleted) for value in response_strings(payload)))

    def test_w2_xing_route_requires_complete_ordered_manifest(self):
        revisions = [f'W2-candidate-{i}' for i in range(7)]
        manifest = {'W2': {'revisions': [{'revision_id': revision} for revision in revisions]}}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertFalse(w2_xing_route(root, manifest))
            marker = root / 'runs/proxy_routes/W2.json'
            marker.parent.mkdir(parents=True)
            route = {'world': 'W2', 'route': 'xing', 'model': XING_PROXY_MODEL, 'split': 'test',
                     'versions': ['G-2', *revisions]}
            marker.write_text(json.dumps(route), encoding='utf-8')
            self.assertTrue(w2_xing_route(root, manifest))
            for changed in ({'model': PROXY_MODEL}, {'split': 'dev'}, {'extra': True},
                            {'versions': ['G-2', *reversed(revisions)]}):
                marker.write_text(json.dumps(route | changed), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'invalid W2 PROXY route'):
                    w2_xing_route(root, manifest)

    def test_d9_oracle_coverage_and_proxy_route(self):
        oracle, test = {'dev', 'test'}, {'test'}
        for world, version, agent, rep, expected, model in (
            ('W1', 'candidate', 'A', 0, oracle, None),
            ('W3', 'candidate', 'B', 0, test, None),
            ('W1', 'G-1', 'PROXY', 0, test, D9_PROXY_MODEL),
            ('W3', 'candidate', 'PROXY', 0, test, D9_PROXY_MODEL),
            ('W2', 'G-2', 'PROXY', 0, oracle, None),
            ('W2', 'candidate', 'PROXY', 0, test, None),
            ('W2', 'candidate', 'B', 0, oracle, None),
            ('W2', 'candidate', 'B', 1, test, None),
        ):
            with self.subTest(world=world, version=version, agent=agent, rep=rep):
                with patch('recompute.annotation_cell') as read:
                    oracle_cell('.', world, version, agent, rep, oracle, test, 'guide', 'provenance')
                    read.assert_called_once_with('.', 'socialtc', version, agent, rep, 'oracle', expected,
                                                 'guide', provenance='provenance', expected_model=model)
        with self.assertRaisesRegex(ValueError, 'unexpected oracle repeat'):
            oracle_cell('.', 'W1', 'candidate', 'A', 1, oracle, test, 'guide', 'provenance')

    def test_table2_rows_count_individual_coverage_and_shared_changes(self):
        pool = {'dev', 'shared', 'different', 'b_only'}
        references = dict.fromkeys(pool, 'ok')
        old = {agent: dict.fromkeys(pool, 'bad') for agent in ('A', 'B')}
        after = {'A': {'dev': 'ok', 'shared': 'ok', 'different': 'new', 'b_only': 'bad'},
                 'B': {'shared': 'ok', 'different': 'bad', 'b_only': 'ok'}}
        registered = {agent: {'dev', 'shared'} for agent in ('A', 'B')}
        rows = table2_rows('W1', 'candidate', {'ok'}, pool, pool - {'dev'}, registered, old, after, {}, references)
        self.assertEqual([row[3] for row in rows], ['2/2 (100.00%)', '1/1 (100.00%)'])
        self.assertEqual([row[6] for row in rows], ['1/3 (33.33%)'] * 2)
        self.assertEqual([row[7] for row in rows], ['—', '—'])
        self.assertEqual([row[8:] for row in rows], [(2, 0), (2, 0)])

    def test_oracle_requires_requested_pro_model_and_raw_annotation(self):
        from hai.prompts import SYSTEM_ANNOTATE, USER_ANNOTATE

        scope = ['annotate', 'socialtc', 'candidate', 'item', 0, 'oracle', 0]
        guide_text = '## 类别定义\n#### label\n'
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            guide = root / 'candidate.md'
            guide.write_bytes(guide_text.encode('utf-8'))
            path = root / 'runs/ann/socialtc/candidate/PROXY/rep0-oracle.jsonl'
            path.parent.mkdir(parents=True)
            ledger = {}

            def write_response(model, raw, ledger_fields, *, paid_scope=True, xing=False):
                cell = 'oracle-xing' if xing else 'oracle'
                response_path = path.with_name(f'rep0-{cell}.jsonl')
                response_path.with_suffix('.guide.sha256').write_text(sha256(guide.read_bytes()).hexdigest())
                request_scope = [*scope[:5], cell, 1 if xing else 0]
                if paid_scope and model != PROXY_MODEL:
                    request_scope.append(model)
                request = {
                    'model': model, 'system': SYSTEM_ANNOTATE.replace('{exec_config}\n', '').replace(
                        '{guide}', guide_text).replace('{labels}', 'label'),
                    'user': USER_ANNOTATE.format(hint='', text='sample'), 'json_mode': True,
                    'logprobs': False, 'max_tokens': 300, 'cache_scope': json.dumps(request_scope, separators=(',', ':')),
                }
                digest = sha256(json.dumps(request, sort_keys=True, ensure_ascii=False,
                                           separators=(',', ':')).encode('utf-8')).hexdigest()
                cache = root / 'runs/cache' / digest[:2] / f'{digest}.json'
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(raw), encoding='utf-8')
                response_path.write_text(json.dumps({'item_id': 'item', 'agent': 'PROXY', 'version_id': 'candidate',
                                                     'rep': 0, 'cell': cell, 'request_hash': digest, 'label': 'label',
                                                     'rule': None, 'reason': None, 'valid': True}) + '\n', encoding='utf-8')
                ledger[digest] = {'request_hash': digest, 'model': model, 'cache_scope': request['cache_scope'],
                                  **ledger_fields}
                (root / 'runs/ledger.jsonl').write_text(''.join(json.dumps(entry) + '\n' for entry in ledger.values()),
                                                       encoding='utf-8')

            def read(world, *, xing_w2=False):
                provenance = SocialAnnotationProvenance(root, {'item': {'text': 'sample'}})
                return oracle_cell(root, world, 'candidate', 'PROXY', 0, {'item', 'dev'}, {'item'}, guide, provenance,
                                   xing_w2=xing_w2)

            response = {'choices': [{'message': {'content': '{"label":"label"}'}}]}
            write_response(PROXY_MODEL, {'model': PROXY_MODEL, **response}, {})
            self.assertEqual(read('W2'), {'item': 'label'})
            with self.assertRaises(FileNotFoundError):
                read('W2', xing_w2=True)
            write_response(PROXY_MODEL, {'model': PROXY_MODEL, **response}, {}, xing=True)
            with self.assertRaisesRegex(ValueError, 'does not bind annotation to XingChenAGI/'):
                read('W2', xing_w2=True)
            write_response(XING_PROXY_MODEL, {'model': XING_PROXY_MODEL, **response}, {}, xing=True)
            self.assertEqual(read('W2', xing_w2=True), {'item': 'label'})
            self.assertEqual(read('W2'), {'item': 'label'})
            with self.assertRaisesRegex(ValueError, 'does not bind annotation to Pro/'):
                read('W1')
            write_response(D9_PROXY_MODEL, {'model': D9_PROXY_MODEL, **response}, {})
            self.assertEqual(read('W1'), {'item': 'label'})
            write_response(D9_PROXY_MODEL, {'model': D9_PROXY_MODEL, **response}, {}, paid_scope=False)
            with self.assertRaisesRegex(ValueError, 'does not bind annotation to Pro/'):
                read('W1')
            write_response(D9_PROXY_MODEL, {'http_status': 451, 'body': {'code': 20021}},
                           {'http_status': 451, 'provider_code': 20021, 'usage_reported': False})
            with self.assertRaisesRegex(ValueError, 'raw annotation differs'):
                read('W3')

    def test_asking_aggregates_every_session_and_rejects_altered_trace(self):
        items = {'d': {'split': 'dev'}, 't': {'split': 'test'}}
        references = {'d': 'a', 't': 'a'}
        roles = {f'{group}-{width}': f'{group}-{width}'
                 for group in ASK_GROUPS for width in ('broad', 'medium', 'narrow')}
        predictions = {revision: {'A': {'d': 'a', 't': 'a'}, 'B': {'t': 'a'}} for revision in roles}
        old = {agent: {'d': 'a', 't': 'b'} for agent in ('A', 'B')}
        record = {'boundaries': {}, 'oracle': {'groups': {}}, 'trials': []}
        for group in ASK_GROUPS:
            revisions = [revision for revision in roles if revision.startswith(group)]
            record['boundaries'][group] = {'eligible': [], 'missing_prediction': [], 'dev_count': 1}
            record['oracle']['groups'][group] = {
                'net': dict.fromkeys(revisions, 2), 'invalid': dict.fromkeys(revisions, 0),
                'correct': sorted(revisions), 'tie_count': 3,
            }
            for method, noise, seed in product(ASK_METHODS, ASK_ERRORS, range(100)):
                record['trials'].append({
                    'group': group, 'method': method, 'eps_true': noise, 'eps_m': 0 if method == 'hard' else 0.1,
                    'seed': seed, 'answers': [], 'stopped_by': 'no_boundary', 'chosen': min(revisions),
                    'posterior': dict.fromkeys([*revisions, 'none'], 0.25),
                })

        def summarize():
            return asking_rows('W1', record, roles, predictions, old, items, {'feedback_ids': []},
                               references, ('a', 'b'), {})

        rows, boundaries, accuracy = summarize()
        self.assertEqual((len(rows), len(boundaries), len(accuracy)), (18, 2, 18))
        self.assertEqual([row[-1] for row in boundaries], [3, 3])
        for row in rows:
            self.assertEqual(row[4:], ('0.00', 0, '100.00%', '0.00%', '0.00%', '0.00%', '100.00%', 0, 0))
        record['trials'][0]['chosen'] = 'none'
        with self.assertRaisesRegex(ValueError, 'asking replay differs'):
            summarize()

    def test_triage_counts_invalid_votes_and_compares_actual_cells(self):
        entries = [('T-seed-1', 'seed', ['x'], Counter(TRIAGE_CELLS),
                    Counter({'R': 1}), 0, 'unresolved', None,
                    {('x', 'A'): 'execution', ('x', 'B'): None}, {})]
        rows, summaries = triage_table(((entries, (8,)),))[0]
        self.assertEqual(len(rows), 25)
        self.assertEqual(rows[0][-4:], ('unresolved', 'invalid', '—', 'invalid'))
        self.assertIn(('invalid', 0, 0, 0, 1, 0, 0), rows[1:7])
        self.assertIn('准确率 0/1 (0.0%)。行是真值，列是分流结果。', summaries)
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / 'table5_triage.md'
            text = '| 组 | 来源 |\n| --- | --- |\n| ' + ' | '.join(rows[0]) + ' |\n'
            path.write_text(text, encoding='utf-8')
            self.assertEqual(compare_cells(path, rows[:1]), [])
            path.write_text(text.replace('1/2', '2/2', 1), encoding='utf-8')
            self.assertEqual(len(compare_cells(path, rows[:1])), 1)
