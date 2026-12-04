"""Offline tests of the explicitly recorded live policy, with no credentials/HTTP."""
import importlib.util
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location('runner', Path(__file__).with_name('multimodel_diagnostic.py'))
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class LivePolicy(unittest.TestCase):
    def setUp(self):
        self.c = {'execution_policy': 'user_requested_live_operational_reserve'}
        self.entry = {'status': 'returned', 'usage_valid': True, 'valid': False}

    def test_completed_quality_failure_does_not_retry_or_block_next_case(self):
        for issue in ['non_verbatim_evidence', 'invalid_evidence', 'invalid_json', 'illegal_label', 'missing_fields', 'refusal']:
            self.assertTrue(r.usable(dict(self.entry, issues=[issue]), self.c))
            self.assertFalse(r.usable(dict(self.entry, issues=[issue]), {}))

    def test_uncertain_or_billing_or_identity_failure_stops(self):
        for issue in ['missing_usage', 'model_mismatch', 'reserve_exceeded', 'billable_cap_exceeded', 'truncation']:
            self.assertFalse(r.usable(dict(self.entry, issues=[issue]), self.c))
        for status in ['unknown', 'submitted', 'explicit_failed']:
            self.assertFalse(r.usable(dict(self.entry, status=status, issues=['invalid_json']), self.c))
        self.assertFalse(r.usable(dict(self.entry, usage_valid=False, issues=['invalid_json']), self.c))

    def test_operational_reserve_does_not_claim_hard_bound(self):
        model = {'billing_bound_type': 'operational_full_context_reserve', 'billing_bounds_confirmed': False,
                 'max_billable_tokens': 264192, 'parameters': {'max_tokens': 2048},
                 'billing_bounds_source': 'published context used only as management reserve'}
        self.assertEqual(r.billing_bound(model), 264192)
        model['billing_bounds_confirmed'] = True
        with self.assertRaises(r.CheckFailure):
            r.billing_bound(model)


if __name__ == '__main__':
    unittest.main()
