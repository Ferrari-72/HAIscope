"""Offline physical storage / immutable identity migration regressions."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


def module(name, file):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


p = module('migration_paths', 'experiment_paths.py')
r = module('migration_runner', 'multimodel_diagnostic.py')


class MigrationTests(unittest.TestCase):
    def test_exact_roots_case_and_separators(self):
        target = p.PHYSICAL_ROOT / 'run'
        old = p.LEGACY_ROOT / 'run'
        old70 = p.OLD_PHYSICAL_ROOT / 'run'
        self.assertEqual(p.physical_path(old), target)
        self.assertEqual(p.physical_path(old70), target)
        self.assertEqual(p.physical_path(str(old).replace('\\', '/').swapcase()), target)
        self.assertEqual(p.run_identity(target), str(old))
        self.assertEqual(p.active_path(p.LEGACY_ROOT / 'README.md'), p.LEGACY_ROOT / 'README.md')
        self.assertEqual(p.active_path(target), target)
        lookalike = p.PROJECT_ROOT / '50-实验-extra' / 'run'
        self.assertEqual(p.physical_path(lookalike), lookalike)
        self.assertEqual(p.run_identity(lookalike), str(lookalike))
        with self.assertRaises(ValueError):
            p.active_path(old)
        with self.assertRaises(ValueError):
            p.active_path(old70)
        with self.assertRaises(ValueError):
            p.physical_path(p.LEGACY_ROOT / '..' / 'outside')
        with self.assertRaises(ValueError):
            p.active_path(p.PHYSICAL_ROOT / '..' / 'outside')

    def test_old_inputs_rejected_before_io(self):
        old = p.LEGACY_ROOT / r.DEFAULT_RUN.name
        with patch.object(Path, 'read_text', side_effect=AssertionError('I/O forbidden')), \
                patch.object(Path, 'read_bytes', side_effect=AssertionError('I/O forbidden')):
            for operation in (r.config, r.hashes, r.package, r.status):
                with self.subTest(operation=operation.__name__), self.assertRaises(ValueError):
                    operation(old)
            with self.assertRaises(ValueError):
                r.read(p.LEGACY_ROOT / p.LEDGER_RELATIVE)
            with self.assertRaises(ValueError):
                r.atomic(p.LEGACY_ROOT / p.LEDGER_RELATIVE, {})
            with self.assertRaises(ValueError):
                with r.locked(p.LEGACY_ROOT / p.LEDGER_RELATIVE):
                    self.fail('Legacy lock acquired')

    def test_report_and_segment_old_inputs_rejected(self):
        old = p.LEGACY_ROOT / r.DEFAULT_RUN.name
        consumers = [
            ('migration_report', 'report_multimodel_diagnostic.py', 'analyze'),
            ('migration_renderer', 'render_kimi_screening_review.py', 'build'),
            ('migration_adaptive', 'adaptive_disagreement_experiment.py', 'load_checked'),
            ('migration_repeat', 'repeat_disagreement_all_models.py', 'load'),
            ('migration_third', 'third_model_screening.py', 'load'),
            ('migration_original_kimi', 'kimi_model_screening.py', 'load'),
            ('migration_continuation', 'kimi_screen_continuation.py', 'load'),
        ]
        for name, file, function in consumers:
            consumer = module(name, file)
            with self.subTest(file=file), patch.object(Path, 'read_text', side_effect=AssertionError('Legacy I/O')), \
                    patch.object(Path, 'read_bytes', side_effect=AssertionError('Legacy I/O')), self.assertRaises(ValueError):
                getattr(consumer, function)(old)

    def test_frozen_config_requests_and_bytes(self):
        run = r.DEFAULT_RUN
        file = run / 'configuration/frozen-models.json'
        before = file.read_bytes()
        frozen = json.loads(before)
        c, requests = r.package(run)
        self.assertEqual(Path(c['global_ledger']), p.PHYSICAL_ROOT / p.LEDGER_RELATIVE)
        self.assertEqual({k: v for k, v in c.items() if k != 'global_ledger'},
                         {k: v for k, v in frozen.items() if k != 'global_ledger'})
        self.assertEqual(requests, r.build_requests(run, frozen))
        self.assertEqual(r.hashes(run), r.read(run / 'frozen.json'))
        self.assertEqual(file.read_bytes(), before)
        self.assertEqual(p.run_identity(run), str(p.LEGACY_ROOT / run.name))

    def test_fixture_identity_and_ledger_never_redirect(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'
            ledger = Path(tmp) / 'ledger.json'
            frozen = {'global_ledger': str(ledger)}
            self.assertEqual(p.runtime_config(run, frozen), frozen)
            self.assertEqual(p.run_identity(run), str(run))
            self.assertEqual(p.physical_path(run), run)
            for production in (p.LEGACY_ROOT, p.OLD_PHYSICAL_ROOT, p.PHYSICAL_ROOT):
                with self.assertRaises(ValueError):
                    p.runtime_config(run, {'global_ledger': str(production / p.LEDGER_RELATIVE)})
            r.atomic(ledger, {'entries': []})
            self.assertEqual(r.read(ledger), {'entries': []})

    def test_missing_target_never_falls_back(self):
        missing = p.physical_path(p.LEGACY_ROOT / '__migration_missing__' / 'requests.json')
        self.assertEqual(missing, p.PHYSICAL_ROOT / '__migration_missing__' / 'requests.json')
        with self.assertRaises(FileNotFoundError):
            r.read(missing)
        with self.assertRaises(FileNotFoundError):
            r.package(p.PHYSICAL_ROOT / '__migration_missing__')
        # A genuine frozen source exists in the old tree. Simulate only its
        # migrated copy missing and assert no attempt to open the old copy.
        calls = []
        old = p.LEGACY_ROOT / r.DEFAULT_RUN.name / 'configuration/frozen-models.json'
        target = p.physical_path(old)
        def missing_target(path, *args, **kwargs):
            calls.append(path)
            if path == target:
                raise FileNotFoundError(str(target))
            raise AssertionError('Unexpected fallback I/O')
        with patch.object(Path, 'read_text', missing_target), self.assertRaises(FileNotFoundError):
            r.config(r.DEFAULT_RUN)
        self.assertEqual(calls, [target])

    def test_mismatched_production_identity_rejected(self):
        ledger = p.PHYSICAL_ROOT / p.LEDGER_RELATIVE
        expected = p.run_identity(r.DEFAULT_RUN)
        p.validate_ledger_identity(ledger, [{'run': expected}])
        for bad in (str(r.DEFAULT_RUN), expected + '-other', ''):
            with self.subTest(identity=bad), self.assertRaises(ValueError):
                p.validate_ledger_identity(ledger, [{'run': bad}])
        frozen = {'global_ledger': str(p.PHYSICAL_ROOT / 'other-ledger.json')}
        with self.assertRaises(ValueError):
            p.runtime_config(r.DEFAULT_RUN, frozen)

    def test_all_old70_commands_rejected_before_io(self):
        old = p.OLD_PHYSICAL_ROOT / r.DEFAULT_RUN.name
        with patch.object(Path, 'read_text', side_effect=AssertionError('Old70 I/O')), \
                patch.object(Path, 'read_bytes', side_effect=AssertionError('Old70 I/O')):
            for operation in (r.config, r.hashes, r.package, r.status):
                with self.subTest(operation=operation.__name__), self.assertRaises(ValueError):
                    operation(old)
            with self.assertRaises(ValueError):
                r.read(p.OLD_PHYSICAL_ROOT / p.LEDGER_RELATIVE)
            with self.assertRaises(ValueError):
                r.atomic(p.OLD_PHYSICAL_ROOT / p.LEDGER_RELATIVE, {})
            with self.assertRaises(ValueError):
                with r.locked(p.OLD_PHYSICAL_ROOT / p.LEDGER_RELATIVE):
                    self.fail('Old70 lock acquired')

    def test_nested_root_idempotent_and_human_files_allowed(self):
        with patch.object(Path, 'exists', side_effect=AssertionError('Existence fallback forbidden')):
            for relative in ('README.md', '研究结果.md', '人工审核/人工记录.md'):
                human = p.LEGACY_ROOT / relative
                self.assertEqual(p.active_path(human), human)
                self.assertEqual(p.physical_path(human), human)
            for old in (p.LEGACY_ROOT, p.OLD_PHYSICAL_ROOT):
                target = p.physical_path(old / r.DEFAULT_RUN.name)
                self.assertEqual(target, r.DEFAULT_RUN)
                self.assertEqual(p.physical_path(target), target)
                self.assertEqual(p.run_identity(target), str(p.LEGACY_ROOT / r.DEFAULT_RUN.name))

    def test_all_frozen_ledger_spellings_resolve_to_one_target(self):
        target = str(p.PHYSICAL_ROOT / p.LEDGER_RELATIVE)
        for old in (p.LEGACY_ROOT, p.OLD_PHYSICAL_ROOT, p.PHYSICAL_ROOT):
            frozen = {'global_ledger': str(old / p.LEDGER_RELATIVE), 'untouched': ['frozen']}
            before = copy.deepcopy(frozen)
            self.assertEqual(p.runtime_config(r.DEFAULT_RUN, frozen),
                             {'global_ledger': target, 'untouched': ['frozen']})
            self.assertEqual(frozen, before)

    def test_readonly_sealed_continuation_rebuild(self):
        k = module('migration_kimi', 'kimi_screen_continuation.py')
        c, _, manifest, seal = k.load(r.DEFAULT_RUN)
        state = k.r.ledger(c)
        k.validate(r.DEFAULT_RUN, manifest, seal, state, diagnostic=True)
        self.assertEqual(len(state['entries']), 393)
        self.assertEqual(k.r.digest(state['entries']),
                         'dfc95b15ce8a25469e601256f17e7257a6ef5ee39bdc7f769c5e41931448cf24')
        self.assertEqual(len(manifest['jobs']), 35)
        self.assertEqual(manifest['run'], p.run_identity(r.DEFAULT_RUN))


if __name__ == '__main__':
    unittest.main()
