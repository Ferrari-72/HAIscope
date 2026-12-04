"""Offline unittest coverage: every network entry point is mocked."""
import hashlib
import json
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import novita_diagnostic as d


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name)
        (self.run / 'responses').mkdir()
        self.lock = patch.object(d, 'LOCK', self.run / 'test.lock')
        self.lock.start()
        self.addCleanup(self.lock.stop)
        self.net = patch.object(d, 'http_json')
        self.http = self.net.start()
        self.addCleanup(self.net.stop)
        self.m = {'model': 'fixed-model', 'endpoint': d.ENDPOINT, 'budget_usd': 1,
                  'request_reserve_usd': .05, 'input_usd_per_million': .6,
                  'output_usd_per_million': 3.6, 'labels': {'SocialTC': ['百科知识']}}
        self.requests = [{'id': f'{t}-{i}', 'task': t, 'source_index': i,
                          'body': {'model': self.m['model'], 'max_tokens': 2048,
                                   'messages': [{'role': 'user', 'content': 'test'}]}}
                         for t in d.TASKS for i in range(10)]
        self.package()
        self.live = {'id': self.m['model'], 'input_modalities': ['text', 'image'],
                     'pricing': {'prompt': {'price_per_m_decimal': '.6'},
                                 'completion': {'price_per_m_decimal': '3.6'}}}
        d.atomic(self.run / 'live-model.json', self.live)
        d.atomic(self.run / 'ledger.json', {'preflight': 'verified', 'attempts': {}})

    def package(self):
        d.atomic(self.run / 'requests.json', self.requests)
        self.m['requests_sha256'] = hashlib.sha256((self.run / 'requests.json').read_bytes()).hexdigest()
        d.atomic(self.run / 'manifest.json', self.m)

    def raw(self, task='SocialTC', prompt=10):
        value = {'label': '百科知识' if task == 'SocialTC' else '有'}
        if task == 'ImageCI':
            value = {k: ['结构标签'] for k in ('一级分类', '二级分类', '话术分析')}
        return {'id': 'mock', 'model': self.m['model'],
                'choices': [{'index': 0, 'finish_reason': 'stop',
                             'message': {'role': 'assistant', 'content': json.dumps(value),
                                         'reasoning_content': 'MUST NOT SAVE'}}],
                'usage': {'prompt_tokens': prompt, 'completion_tokens': 10, 'total_tokens': prompt + 10}}

    def execute(self, phase='sanity', selected=None):
        return d.execute(self.run, 'run', phase, key='MOCK-ONLY', selected=selected)

    def seed(self, request, raw):
        d.atomic(self.run / 'responses' / (request['id'] + '.json'), raw)
        ledger = d.read(self.run / 'ledger.json')
        ledger['attempts'][request['id']] = {'status': 'attempted_unknown', 'reserve_usd': '.05'}
        d.atomic(self.run / 'ledger.json', ledger)

    def test_hash_changed_never_sends(self):
        with (self.run / 'requests.json').open('ab') as f:
            f.write(b' ')
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.execute()
        self.http.assert_not_called()

    def test_unknown_never_resends(self):
        ledger = d.read(self.run / 'ledger.json')
        ledger['attempts'][self.requests[0]['id']] = {'status': 'attempted_unknown', 'reserve_usd': '.05'}
        d.atomic(self.run / 'ledger.json', ledger)
        with self.assertRaisesRegex(ValueError, 'never resend'):
            self.execute()
        self.http.assert_not_called()

    def test_insufficient_budget_never_sends(self):
        # A valid old return costs .96, leaving less than the .05 minimum reservation.
        self.seed(self.requests[1], self.raw(prompt=1600000))
        with self.assertRaisesRegex(ValueError, 'Insufficient budget'):
            self.execute()
        self.http.assert_not_called()

    def test_full_requires_three_valid_sanity_results(self):
        with self.assertRaisesRegex(ValueError, 'Sanity gate'):
            self.execute('full')
        self.http.assert_not_called()

    def test_valid_parsing_and_sanity_only_three(self):
        self.http.side_effect = [self.raw(t) for t in d.TASKS]
        self.execute()
        self.assertEqual(self.http.call_count, 3)
        ledger = d.read(self.run / 'ledger.json')
        self.assertEqual(len(ledger['attempts']), 3)
        for r in [self.requests[0], self.requests[10], self.requests[20]]:
            raw = d.read(self.run / 'responses' / (r['id'] + '.json'))
            d.validate(raw, r, self.m)
            self.assertNotIn('reasoning_content', json.dumps(raw))
            self.assertEqual(ledger['attempts'][r['id']]['reserve_usd'], '0')
        self.http.reset_mock()
        self.execute()
        self.http.assert_not_called()

    def test_recorded_before_network_failure_and_no_retry(self):
        def fail(*args):
            ledger = d.read(self.run / 'ledger.json')
            self.assertEqual(ledger['attempts'][self.requests[0]['id']]['status'], 'attempted_unknown')
            raise ValueError('mock timeout')
        self.http.side_effect = fail
        with self.assertRaises(ValueError):
            self.execute()
        self.assertFalse(d.LOCK.exists())
        self.http.reset_mock()
        with self.assertRaises(ValueError):
            self.execute()
        self.http.assert_not_called()

    def test_missing_usage_keeps_reserve_and_stops(self):
        raw = self.raw()
        del raw['usage']
        self.http.return_value = raw
        with self.assertRaisesRegex(ValueError, 'usage'):
            self.execute()
        ledger = d.read(self.run / 'ledger.json')
        self.assertEqual(ledger['attempts'][self.requests[0]['id']]['reserve_usd'], '0.05')
        self.assertEqual(self.http.call_count, 1)
        self.http.reset_mock()
        with self.assertRaisesRegex(ValueError, 'usage'):
            self.execute()
        self.http.assert_not_called()

    def test_error_metadata_saved_without_body_and_no_retry(self):
        self.http.side_effect = d.NetworkFailure({'type': 'http', 'http_status': 402,
                                                 'errno': None, 'timeout': False})
        with self.assertRaises(d.NetworkFailure):
            self.execute()
        metadata = d.read(self.run / 'errors' / (self.requests[0]['id'] + '.json'))
        self.assertEqual(metadata['http_status'], 402)
        ledger = d.read(self.run / 'ledger.json')
        self.assertEqual(ledger['attempts'][self.requests[0]['id']]['status'], 'attempted_unknown')
        self.http.reset_mock()
        with self.assertRaises(ValueError):
            self.execute()
        self.http.assert_not_called()

    def test_validate_offline_readonly_unknown(self):
        ledger = d.read(self.run / 'ledger.json')
        ledger['manifest_sha256'] = hashlib.sha256((self.run / 'manifest.json').read_bytes()).hexdigest()
        ledger['attempts'][self.requests[0]['id']] = {'status': 'attempted_unknown', 'reserve_usd': '.05'}
        d.atomic(self.run / 'ledger.json', ledger)
        before = {str(p): p.read_bytes() for p in self.run.rglob('*') if p.is_file()}
        with patch.object(d, 'locked', side_effect=AssertionError('must not lock')):
            with self.assertRaisesRegex(ValueError, 'never resend'):
                d.execute(self.run, 'validate')
        after = {str(p): p.read_bytes() for p in self.run.rglob('*') if p.is_file()}
        self.assertEqual(before, after)
        self.http.assert_not_called()

    def test_http_error_metadata_no_body_or_secret(self):
        import io
        from urllib.error import HTTPError, URLError
        headers = {'x-request-id': 'safe-123', 'authorization': 'Bearer SECRET'}
        error = HTTPError(d.ENDPOINT, 401, 'SECRET error text', headers, io.BytesIO(b'SECRET BODY'))
        # Restore the actual transport function under a mocked opener only.
        original = self.net.temp_original
        with patch.object(d, 'build_opener') as opener:
            opener.return_value.open.side_effect = error
            with self.assertRaises(d.NetworkFailure) as caught:
                original(d.ENDPOINT, key='SECRET')
        self.assertEqual(caught.exception.metadata['http_status'], 401)
        self.assertEqual(caught.exception.metadata['provider_request_id'], 'safe-123')
        self.assertNotIn('SECRET', json.dumps(caught.exception.metadata))
        meta = d.safe_error(URLError(TimeoutError('SECRET')))
        self.assertTrue(meta['timeout'])
        self.assertEqual(meta['type'], 'timeout')

    def test_bad_finish_model_label_structure(self):
        r = self.requests[0]
        raw = self.raw()
        raw['model'] = 'other'
        with self.assertRaises(ValueError):
            d.validate(raw, r, self.m)
        raw = self.raw()
        raw['choices'][0]['finish_reason'] = 'length'
        with self.assertRaises(ValueError):
            d.validate(raw, r, self.m)
        for task, value in [('SocialTC', {'label': 'unknown'}), ('DisPA', {'label': 'yes'}),
                            ('ImageCI', {'一级分类': [], '二级分类': ['x'], '话术分析': ['x']})]:
            raw = self.raw(task)
            raw['choices'][0]['message']['content'] = json.dumps(value)
            with self.assertRaises(ValueError):
                d.validate(raw, {'task': task}, self.m)

    def test_preflight_once_and_decimal_price(self):
        d.atomic(self.run / 'ledger.json', {'attempts': {}})
        self.http.return_value = {'data': [self.live]}
        d.execute(self.run, 'preflight', resolved_ip='35.84.237.167')
        d.execute(self.run, 'preflight', resolved_ip='35.84.237.167')
        self.assertEqual(self.http.call_count, 1)
        self.assertEqual(d.read(self.run / 'ledger.json')['preflight_provenance']['resolved_ip'], '35.84.237.167')

    def test_preflight_wrong_price_stops_without_second_get(self):
        d.atomic(self.run / 'ledger.json', {'attempts': {}})
        self.live['pricing']['prompt']['price_per_m_decimal'] = '.7'
        self.http.return_value = {'data': [self.live]}
        for _ in range(2):
            with self.assertRaises(ValueError):
                d.execute(self.run, 'preflight')
        self.assertEqual(self.http.call_count, 1)

    def test_reserve_image_and_text(self):
        body = {'max_tokens': 4096, 'messages': [{'content': [
            {'type': 'image_url', 'image_url': {'url': 'data:base64,' + 'X' * 1000000}}]}]}
        self.assertEqual(d.reserve(body, self.m), Decimal('.05'))
        body['messages'][0]['content'] *= 3
        self.assertGreater(d.reserve(body, self.m), Decimal('.09'))

    def test_lock_not_owned_never_removed(self):
        d.LOCK.write_text('other-process', encoding='ascii')
        with self.assertRaises(FileExistsError):
            self.execute()
        self.assertEqual(d.LOCK.read_text(), 'other-process')
        self.http.assert_not_called()

    def test_full_selected_single_and_skip_existing(self):
        for r in (self.requests[0], self.requests[10], self.requests[20]):
            self.seed(r, self.raw(r['task']))
        self.http.return_value = self.raw()
        self.execute('full', [self.requests[1]['id']])
        self.assertEqual(self.http.call_count, 1)
        self.http.reset_mock()
        self.execute('full', [self.requests[1]['id']])
        self.http.assert_not_called()

    def test_dns_only_fixed_hostname_and_restore(self):
        with patch.object(d.socket, 'getaddrinfo', return_value=[]) as original:
            with d.resolved_dns('35.84.237.167'):
                d.socket.getaddrinfo('api.novita.ai', 443)
                d.socket.getaddrinfo('example.org', 443)
            self.assertIs(d.socket.getaddrinfo, original)
            self.assertEqual(original.call_args_list[0].args, ('35.84.237.167', 443))
            self.assertEqual(original.call_args_list[1].args, ('example.org', 443))


if __name__ == '__main__':
    unittest.main()
