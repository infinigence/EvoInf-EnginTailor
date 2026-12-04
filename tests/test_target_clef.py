"""CPU-only public Clef delivery checks using frozen outputs and fake calls."""
from __future__ import annotations
import ast
import builtins
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import unittest
from unittest.mock import patch

from orchestrate import target_clef as adapter

REPO = Path(__file__).resolve().parents[1]
TARGET = 'targets/clef-flash9b-4bit-m1pro-text-b1-4k'
BASE = 'cc9189cc9c4a6bb4a3762360911e74ce00428919'


def _resolve_commit(requested):
    """Resolve a pre-rewrite commit ID through the documented map."""
    try:
        subprocess.check_output(['git', 'cat-file', '-e', requested + '^{commit}'], cwd=REPO)
        return requested
    except subprocess.CalledProcessError:
        pass
    mapping = REPO / 'docs/history/20261014-commit-map.txt'
    if not mapping.is_file():
        raise ValueError('pinned commit is not available and no rewrite map is published: ' + requested)
    for line in mapping.read_text().splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == requested:
            return parts[1]
    raise ValueError('pinned commit is not available and is not in the rewrite map: ' + requested)


def _commit_available(commit):
    """True when the git object exists in this checkout."""
    return subprocess.run(['git', 'cat-file', '-e', commit + '^{commit}'],
                          cwd=REPO, capture_output=True).returncode == 0


def _can_resolve(requested):
    """True when ``requested`` resolves through the object store or the map."""
    if _commit_available(requested):
        return True
    mapping = REPO / 'docs/history/20261014-commit-map.txt'
    if not mapping.is_file():
        return False
    return any(len(line.split()) == 2 and line.split()[0] == requested
               for line in mapping.read_text().splitlines())


class TooLong(Exception):
    pass


class PublicClefTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = tempfile.TemporaryDirectory(prefix='clef-public-cpu-')
        cls.root = Path(cls.workspace.name) / 'target'
        cls.root.mkdir()
        family = cls.root / adapter.FAMILY
        family.mkdir(parents=True)
        for name in ('contract', 'review', 'quality', 'snapshot_contract', 'loader'):
            shutil.copyfile(REPO / adapter.FAMILY / (name + '.py'), family / (name + '.py'))
        builder_path = REPO / 'tests/fixtures/clef.py'
        spec = importlib.util.spec_from_file_location('clef_test_pack_builder', builder_path)
        builder = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(builder)
        cls.pack_path = Path(cls.workspace.name) / 'pack'
        manifest_hash = builder.build_pack(cls.pack_path)
        adapter.save(cls.root / 'target-spec.json', {'delivery': {'validation_manifest_sha256': manifest_hash}})
        cls.pack = adapter.load_pack(cls.root, cls.pack_path)
        cls.source = {'target_commit': 'a' * 40, 'target_tree': 'b' * 40, 'adapter_sha256': 'c' * 64, 'inventory_sha256': 'd' * 64}
        cls.bundle = Path(cls.workspace.name) / 'complete'
        cls.bundle.mkdir()
        environment = adapter.read_json(cls.pack_path / 'environment.json')
        snapshot = {key: cls.pack['identity'][key] for key in ('model', 'revision', 'files', 'backbone_weight_keys')}
        cls.context = {'schema': adapter.SCHEMA, 'mode': 'gate', 'deadline_unix': time.time() + 3600,
                       'run_id': 'cpu-test-invocation', 'source': cls.source,
                       'environment_sha256': adapter.digest(environment), 'snapshot_identity_sha256': adapter.digest(snapshot),
                       'validation_manifest_sha256': manifest_hash}
        for name, value in [('context', cls.context), ('environment', environment), ('snapshot', snapshot)]:
            adapter.save(cls.bundle / (name + '.json'), value)
        cls.call_count = 0
        originals = {adapter.record_hash(c['record']): r for c, r in zip(cls.pack['cases'], cls.pack['originals'])}
        def predict(record):
            cls.call_count += 1
            key = adapter.record_hash(record)
            if key not in originals:
                raise TooLong()
            return deepcopy(originals[key])
        cls.predict = staticmethod(predict)
        cls.memory = staticmethod(lambda: {'active': 1234, 'cache': 5678, 'peak': 9012})
        with redirect_stdout(io.StringIO()):
            adapter.execute_schedule(cls.pack, cls.bundle, cls.context, phase='collect', predict=predict,
                                     synchronize=lambda: None, memory=cls.memory, reset_peak=lambda: None, context_too_long=TooLong)
        actual, comparison = adapter.validate_collection(cls.root, cls.pack, cls.bundle)
        adapter.save(cls.bundle / 'comparison.json', comparison)
        adapter.save(cls.bundle / 'quality.json', adapter.quality_reports(cls.root, cls.pack, cls.bundle, actual, write=True))
        (cls.bundle / 'pairs.jsonl').write_text(adapter.pair_bytes(cls.root, cls.pack, actual))
        binding = adapter.review_binding(cls.root, cls.pack, cls.bundle, cls.context, actual)
        review = {'schema': 'enginetailor.clef_review.v1', 'candidate_commit': binding['candidate_commit'],
                  'pairs_sha256': adapter.sha256(binding['pairs_path']), 'semantic_output_sha256': binding['candidate_hash'],
                  'original_manifest_sha256': binding['original_hash'], 'evidence_bindings': binding['evidence_bindings'],
                  'reviewer': 'CPU fixture; no scientific verdict',
                  'method': 'Fixture reuses immutable original observations to exercise the trusted review interface without model execution.',
                  'cases': [{'id': c['id'], 'verdict': 'equivalent', 'reason': 'CPU fixture copies the complete original observation unchanged.'} for c in cls.pack['cases']],
                  'category_quality_verdict': 'no_substantive_regression', 'category_quality_reason': 'Identical frozen CPU fixture.'}
        adapter.save(cls.bundle / 'review.json', review)
        adapter.append_claim(cls.bundle, adapter.request_plan(cls.pack), cls.context, review_hash=adapter.sha256(cls.bundle / 'review.json'))
        with redirect_stdout(io.StringIO()):
            adapter.execute_schedule(cls.pack, cls.bundle, cls.context, phase='bench', predict=predict,
                                     synchronize=lambda: None, memory=cls.memory, reset_peak=lambda: None, context_too_long=TooLong)
        runtime = {'source': cls.source, 'identity': cls.pack['identity'], 'actual_callables': cls.pack['identity']['callables'],
                   'selected_logits_callable': 'enginetailor.models.clef_flash.reference.ClefMLX.logits'}
        for name in ('collect-runtime', 'bench-runtime'):
            adapter.save(cls.bundle / (name + '.json'), runtime)
        adapter.save(cls.bundle / 'performance.json', adapter.validate_timing(cls.root, cls.pack, cls.bundle))
        adapter.save(cls.bundle / 'controls.json', adapter.corruption_controls(cls.root, cls.pack, actual))
        adapter.save(cls.bundle / 'postflight.json', {'source': cls.source, 'environment_sha256': adapter.digest(environment), 'snapshot_identity_sha256': adapter.digest(snapshot)})
        with patch.object(adapter, 'verify_source', return_value=cls.source):
            adapter.validate_final_bundle(cls.root, cls.bundle, cls.pack_path, cls.context['run_id'], seal=True)

    @classmethod
    def tearDownClass(cls):
        cls.workspace.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='clef-public-test-')
        self.evidence = Path(self.temp.name) / 'evidence'
        shutil.copytree(self.bundle, self.evidence)

    def tearDown(self):
        self.temp.cleanup()

    def validate(self, **kwargs):
        with patch.object(adapter, 'verify_source', return_value=self.source):
            return adapter.validate_final_bundle(self.root, self.evidence, self.pack_path, self.context['run_id'], **kwargs)

    def mutate(self, name, edit):
        path = self.evidence / name
        value = adapter.read_json(path)
        edit(value)
        path.write_text(json.dumps(value))

    def test_exact_611_attempts_include_refusal_and_56_bench(self):
        self.assertEqual(self.call_count, 611)
        rows = adapter.journal_rows(self.evidence)
        self.assertEqual(len(rows), 612)
        self.assertEqual(rows[554]['request']['phase'], 'overlimit')
        self.assertEqual(rows[555]['kind'], 'review')
        self.assertEqual(sum(r.get('request', {}).get('phase') == 'warmup' for r in rows), 16)
        self.assertEqual(sum(r.get('request', {}).get('phase') == 'timed' for r in rows), 40)
        self.assertEqual(self.validate()['attempts'], 611)

    def test_612th_attempt_rejected_before_fake_model(self):
        plans = adapter.request_plan(self.pack)
        with self.assertRaisesRegex(ValueError, 'budget exhausted'):
            adapter.append_claim(self.evidence, plans, self.context, plans[-1])
        self.assertEqual(len(adapter.journal_rows(self.evidence)), 612)

    def test_rehashed_unknown_journal_kind_and_fields_rejected(self):
        row = deepcopy(adapter.journal_rows(self.evidence)[0])
        for mutation in ({'kind': 'not_an_attempt'}, {'unexpected': True}, {'ordinal': True}):
            changed = row | mutation
            changed['sha256'] = adapter.digest({k: v for k, v in changed.items() if k != 'sha256'})
            with self.assertRaisesRegex(ValueError, 'kind or fields|extra, reordered'):
                adapter.validate_journal([changed], adapter.request_plan(self.pack), self.context)

    def test_trusted_cpu_loader_ignores_poisoned_bytecode(self):
        import importlib._bootstrap_external as bytecode
        import importlib.util
        root=Path(self.temp.name)/'poisoned';family=root/adapter.FAMILY;family.mkdir(parents=True)
        source=family/'quality.py';source.write_text("VALUE = 'reviewed'\n")
        cache=Path(importlib.util.cache_from_source(str(source)));cache.parent.mkdir()
        malicious=compile("VALUE = 'UNREVIEWED_CACHED_CODE'",str(source),'exec')
        cache.write_bytes(bytecode._code_to_timestamp_pyc(malicious,int(source.stat().st_mtime),source.stat().st_size))
        self.assertEqual(adapter.trusted_module(root,'quality').VALUE,'reviewed')

    def test_wrong_run_id_and_source_rejected(self):
        with patch.object(adapter, 'verify_source', return_value=self.source):
            with self.assertRaisesRegex(ValueError, 'invocation'):
                adapter.validate_final_bundle(self.root, self.evidence, self.pack_path, 'foreign')
        self.mutate('context.json', lambda r: r['source'].update(target_commit='e' * 40))
        with self.assertRaisesRegex(ValueError, 'binding'):
            self.validate()

    def test_cpu_validation_and_controls_cannot_import_engine_or_mlx(self):
        original_import = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith(('mlx', 'enginetailor.models.clef_flash.engine', 'enginetailor.models.clef_flash.reference')):
                raise AssertionError('forbidden model import: ' + name)
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', guarded):
            self.validate()
            actual = adapter.trusted_module(self.root, 'review').read_rows(self.evidence / 'outputs.jsonl')
            self.assertEqual(len(adapter.corruption_controls(self.root, self.pack, actual)), 3)
        self.assertEqual(self.call_count, 611)

    def test_changed_runtime_callable_rejected(self):
        self.mutate('collect-runtime.json', lambda r: r.update(selected_logits_callable='foreign.callback'))
        with self.assertRaisesRegex(ValueError, 'callable'):
            self.validate()

    def test_changed_review_after_benchmark_rejected(self):
        self.mutate('review.json', lambda r: r.update(reviewer='changed reviewer'))
        with self.assertRaisesRegex(ValueError, 'review changed'):
            self.validate()

    def test_missing_case_or_changed_probability_rejected(self):
        path = self.evidence / 'outputs.jsonl'
        path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
        with self.assertRaisesRegex(ValueError, 'coverage'):
            self.validate()

    def test_nonfinite_memory_or_growth_rejected(self):
        self.mutate('probes.json', lambda r: r['rows'][-1].update(active=2**30))
        with self.assertRaisesRegex(ValueError, 'plateau'):
            self.validate()
        self.mutate('probes.json', lambda r: r['rows'][-1].update(active=1.5))
        with self.assertRaisesRegex(ValueError, 'memory'):
            self.validate()

    def test_timing_duplicate_repeat_and_top_decision_rejected(self):
        self.mutate('samples.json', lambda r: r['samples'][0].update(repeat=1))
        with self.assertRaisesRegex(ValueError, 'inventory'):
            self.validate()

    def test_missing_quality_raw_is_not_reconstructed_by_verifier(self):
        path = next(self.evidence.glob('quality-*-candidate.jsonl'))
        path.unlink()
        with self.assertRaisesRegex(ValueError, 'quality input is missing'):
            self.validate()
        self.assertFalse(path.exists())

    def test_seal_only_complete_same_bundle(self):
        (self.evidence / 'receipt.json').unlink()
        self.assertEqual(self.validate(seal=True)['attempts'], 611)
        (self.evidence / 'receipt.json').unlink()
        (self.evidence / 'review.json').unlink()
        with self.assertRaises(OSError):
            self.validate(seal=True)
        self.assertFalse((self.evidence / 'receipt.json').exists())

    def test_tampered_journal_and_missing_barrier_rejected(self):
        path = self.evidence / 'attempts.jsonl'
        lines = path.read_text().splitlines()
        path.write_text('\n'.join(lines[:555] + lines[556:]) + '\n')
        with self.assertRaisesRegex(ValueError, 'chain|review'):
            self.validate()

    def test_failure_consumes_attempt_and_cannot_resume(self):
        evidence = Path(self.temp.name) / 'failed'
        evidence.mkdir()
        calls = []
        def fails(record):
            calls.append(record)
            raise RuntimeError('fixture model failure')
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            adapter.execute_schedule(self.pack, evidence, self.context, phase='collect', predict=fails,
                                     synchronize=lambda: None, memory=self.memory, reset_peak=lambda: None, context_too_long=TooLong)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(adapter.journal_rows(evidence)), 1)
        with self.assertRaises(FileExistsError):
            adapter.execute_schedule(self.pack, evidence, self.context, phase='collect', predict=fails,
                                     synchronize=lambda: None, memory=self.memory, reset_peak=lambda: None, context_too_long=TooLong)
        self.assertEqual(len(calls), 1)

    def test_benchmark_without_review_makes_no_call(self):
        evidence = Path(self.temp.name) / 'no-review'
        evidence.mkdir()
        rows = adapter.journal_rows(self.bundle)[:555]
        (evidence / 'attempts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        calls = []
        with self.assertRaisesRegex(ValueError, 'schedule changed'):
            adapter.execute_schedule(self.pack, evidence, self.context, phase='bench', predict=lambda r: calls.append(r),
                                     synchronize=lambda: None, memory=self.memory, reset_peak=lambda: None, context_too_long=TooLong)
        self.assertFalse(calls)

    def test_prediction_ast_is_original_body_after_authority(self):
        # This pin compares prediction.py against the last commit that touched
        # it (d2044b78).  The public checkout holds a single squashed release
        # commit, so that object and the rewrite map are both absent.  Skip
        # with a named reason rather than error when the history is not here.
        if not _commit_available('d2044b78960044b7624d06a2e9d29a2600066135'):
            self.skipTest('pinned pre-rewrite commit d2044b78 is not in this checkout '
                          'and no rewrite map is published (public history is squashed)')
        # Round 100 (#475).  The original pin read run.py at cc9189cc and
        # asserted prediction.py's predict equals that body minus its first
        # statement (the authority call that moved into the wrapper).
        #
        # cc9189cc predates the 2026-10-14 rewrite, but it IS recoverable:
        # docs/history/20261014-commit-map.txt maps it to bb8a2517, where
        # run.py still exists.  The original equality nevertheless cannot
        # hold any more, because the body legitimately grew after the split:
        # 8 statements there against 12 at HEAD, having gained `import numpy
        # as np` among others.  So the pin is rebuilt in two halves rather
        # than repaired in place:
        #
        #   1. the wrapper's own shape, which is what the original pin was
        #      really protecting -- the authority call still happens first,
        #      and run.py still only delegates instead of holding a second
        #      copy of the computation;
        #   2. prediction.py frozen against d2044b78 (#122, the last commit
        #      that changed it).  This one is a drift detector, not an
        #      independent authority: it is true by construction today and
        #      earns its place only by failing on the next silent edit.
        run_module = ast.parse((REPO / adapter.FAMILY / 'run.py').read_text())
        wrapper = next(n for n in run_module.body if isinstance(n, ast.FunctionDef) and n.name == 'predict')
        self.assertEqual(wrapper.body[0].value.func.id, '_request_authority')
        self.assertEqual(len(wrapper.body), 3)
        self.assertIsInstance(wrapper.body[1], ast.ImportFrom)
        self.assertEqual(wrapper.body[1].module, 'prediction')
        self.assertEqual(wrapper.body[1].names[0].name, 'predict')
        self.assertIsInstance(wrapper.body[2], ast.Return)

        current = next(n for n in ast.parse((REPO / adapter.FAMILY / 'prediction.py').read_text()).body if isinstance(n, ast.FunctionDef) and n.name == 'predict')
        prior_text = subprocess.check_output(['git', 'show', 'd2044b78960044b7624d06a2e9d29a2600066135:' + adapter.FAMILY + '/prediction.py'], cwd=REPO, text=True)
        prior = next(n for n in ast.parse(prior_text).body if isinstance(n, ast.FunctionDef) and n.name == 'predict')
        self.assertEqual(ast.dump(prior), ast.dump(current))

    def test_reference_and_reviewer_unchanged_and_scorer_exact_copy(self):
        # Pinned against pre-rewrite commits that are not present in the
        # public checkout (single squashed release commit, no rewrite map).
        quality_base = '8df13eabcbdc1a26de56749ecaccb95f71de6aec'
        if not (_can_resolve(BASE) and _commit_available(quality_base)):
            self.skipTest('pinned pre-rewrite commits cc9189cc / 8df13eab are not in this '
                          'checkout and no rewrite map is published (public history is squashed)')
        resolved = _resolve_commit(BASE)
        # reference.py and review.py exist at the pre-rewrite base and must not drift.
        for name in ('reference.py', 'review.py'):
            before = subprocess.check_output(['git', 'show', resolved + ':' + adapter.FAMILY + '/' + name], cwd=REPO)
            self.assertEqual(before, (REPO / adapter.FAMILY / name).read_bytes())
        # quality.py was introduced after the base; pin it to the commit that
        # added it, which is also an ancestor of HEAD.
        before = subprocess.check_output(['git', 'show', quality_base + ':' + adapter.FAMILY + '/quality.py'], cwd=REPO)
        self.assertEqual(before, (REPO / adapter.FAMILY / 'quality.py').read_bytes())

    def test_declared_python_version_checked_before_dependencies(self):
        with patch.object(adapter,'read_json',return_value={'delivery':{'python':'0.0'}}):
            with self.assertRaisesRegex(ValueError,'Python major.minor'):
                adapter.environment_identity(self.root)

    def test_snapshot_selection_has_no_campaign_dependency(self):
        contract = adapter.trusted_module(self.root, 'contract')
        with patch.dict('os.environ', {}, clear=True):
            with self.assertRaisesRegex(ValueError, 'explicit local snapshot'):
                contract.snapshot_path()
            self.assertEqual(contract.snapshot_path(self.root), self.root.resolve())

    def test_path_traversal_symlink_and_deadline_rejected(self):
        with self.assertRaises(ValueError):
            adapter.relative_file(self.evidence, '../context.json')
        (self.evidence / 'linked.json').symlink_to(self.evidence / 'context.json')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            adapter.artifact_hashes(self.evidence)
        with self.assertRaisesRegex(ValueError, 'deadline'):
            adapter.remaining(time.time() - 1)


if __name__ == '__main__':
    unittest.main()
