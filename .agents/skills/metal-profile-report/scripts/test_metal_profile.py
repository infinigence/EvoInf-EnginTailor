"""CPU-only regression checks; these do not qualify a Metal capture adapter."""
from contextlib import redirect_stdout
from datetime import datetime, timedelta, timezone
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import metal_profile as m


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / 'engine.py'
        self.source.write_text('# immutable fixture\n')

    def put(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data))
        return path

    def normalize(self, rows, **mapping_changes):
        raw = self.put('raw.json', {'rows': rows})
        mapping = {'format': 'json', 'rows': '/rows', 'kind': 'gpu_dispatch',
                   'unit': 'ns', 'unit_evidence': 'fixture nanoseconds',
                   'scope_evidence': 'fixture GPU dispatch', 'timestamps_share_clock': True,
                   'fields': {'name': '/name', 'start': '/start', 'end': '/end'}}
        mapping.update(mapping_changes)
        mp = self.put('mapping.json', mapping)
        out = self.root/'events.json'
        args = m.parser().parse_args(['normalize', '--raw', str(raw), '--mapping', str(mp),
                                     '--out', str(out), '--source-commit', 'fixture', '--case', 'synthetic'])
        status = m.normalize(args)
        return status, json.loads(out.read_text())

    def collection_args(self, *extra):
        return m.parser().parse_args(['collect', '--backend', 'xctrace', '--pid', '12345',
            '--source', str(self.source), '--source-commit', 'fixture', '--case', 'synthetic',
            '--out', str(self.root/'collection'), *extra])

    def collect(self, args):
        with redirect_stdout(io.StringIO()):
            code = m.collect(args)
        return code, json.loads((self.root/'collection/receipt.json').read_text())

    def test_overlap_is_not_wall_time(self):
        status, data = self.normalize([{'name': 'A', 'start': 0, 'end': 20},
                                       {'name': 'B', 'start': 10, 'end': 30}])
        self.assertEqual(status, 0)
        report = m.summarize(data)
        self.assertEqual(report['summed_work_ns_by_kind']['gpu_dispatch'], 40)
        self.assertEqual(report['gpu_interval_union_ns'], 30)
        self.assertIsNone(report['critical_path_savings'])
        self.assertIsNone(report['end_to_end_gain'])

    def test_invalid_rows_retained_and_union_unknown(self):
        status, data = self.normalize([{'name': 'ok', 'start': 0, 'end': 2},
                                      {'name': 'bad', 'start': 9, 'end': 1}])
        self.assertEqual(status, 2)
        self.assertEqual(data['row_count'], 2)
        self.assertEqual(data['invalid_rows'][0]['row_index'], 1)
        self.assertIsNone(m.summarize(data)['gpu_interval_union_ns'])

    def test_missing_counters_are_unknown(self):
        _, data = self.normalize([{'name': 'A', 'start': 0, 'end': 2}],
            counters={'occupancy': {'path': '/missing', 'unit': 'percent'}})
        self.assertIsNone(data['events'][0]['counters']['occupancy']['value'])

    def test_host_intervals_cannot_be_gpu_busy(self):
        _, data = self.normalize([{'name': 'enqueue', 'start': 0, 'end': 2}], kind='host_span', unit='us')
        self.assertEqual(data['events'][0]['duration_ns'], 2000)
        self.assertIsNone(data['events'][0]['start_ns'])
        self.assertIsNone(m.summarize(data)['gpu_interval_union_ns'])

    def test_no_clock_claim_no_union(self):
        _, data = self.normalize([{'name': 'A', 'start': 0, 'end': 2}], timestamps_share_clock=False)
        self.assertIsNone(m.summarize(data)['gpu_interval_union_ns'])

    def test_nonfinite_and_overflow_fail(self):
        code, data = self.normalize([{'name': 'A', 'start': 0, 'end': float('nan')},
                                    {'name': 'B', 'start': 0, 'end': 1e308}], unit='s')
        self.assertEqual(code, 2)
        self.assertEqual(len(data['invalid_rows']), 2)

    def test_schema_requires_documented_units(self):
        with self.assertRaises(ValueError):
            self.normalize([{'name': 'A', 'start': 0, 'end': 2}], unit_evidence='')

    def test_empty_export_not_zero_work(self):
        with self.assertRaises(ValueError):
            self.normalize([])

    def test_pointer_and_concatenated_json(self):
        self.assertEqual(m.pointer({'a/b': {'~x': [8]}}, '/a~1b/~0x/0'), 8)
        for index in ('-1', '01'):
            with self.assertRaises(ValueError):
                m.pointer([1, 2], '/'+index)
        self.assertEqual(m.json_documents('{"a":1}\n{"a":2}'), [{'a': 1}, {'a': 2}])
        with self.assertRaises(ValueError):
            m.json_documents('Tool banner\n{"a":1}')

    def test_xml_interned_values(self):
        path = self.root/'export.xml'
        path.write_text('<r><str id="k">kernel</str><row><s ref="k"/><n fmt="1 us">1000</n></row></r>')
        self.assertEqual(m.raw_rows(path, {'format': 'xctrace-xml', 'rows': './/row'}),
                         [{'0': 'kernel', '1': '1000'}])

    def test_xml_cycle_and_entities_fail(self):
        path = self.root/'export.xml'
        for xml in ('<r><x id="a" ref="b"/><x id="b" ref="a"/><row><s ref="a"/></row></r>',
                    '<!DOCTYPE r><r><row/></r>'):
            path.write_text(xml)
            with self.assertRaises(ValueError):
                m.raw_rows(path, {'format': 'xctrace-xml', 'rows': './/row'})

    def test_plan_never_executes(self):
        with patch.object(m, 'execute', side_effect=AssertionError('unexpected execution')):
            code, receipt = self.collect(self.collection_args())
        self.assertEqual(code, 0)
        self.assertEqual(receipt['status'], 'planned')
        self.assertEqual(receipt['source_sha256'], m.sha(self.source))
        self.assertFalse(receipt['parsed'])

    def test_missing_source_retains_receipt(self):
        args = self.collection_args()
        args.source = str(self.root/'missing')
        code, receipt = self.collect(args)
        self.assertEqual(code, 2)
        self.assertEqual(receipt['status'], 'blocked')

    def test_expired_deadline_no_execution(self):
        args = self.collection_args('--execute', '--authority', 'fixture owner', '--lock', str(self.root/'lock'),
                                    '--deadline', '2000-01-01T00:00:00Z')
        with patch.object(m, 'execute', side_effect=AssertionError('unexpected execution')):
            code, receipt = self.collect(args)
        self.assertEqual(code, 2)
        self.assertIn('original time budget', receipt['error'])

    def test_naive_deadline_rejected(self):
        args = self.collection_args('--execute', '--authority', 'fixture owner', '--lock', str(self.root/'lock'),
                                    '--deadline', '2099-01-01T00:00:00')
        code, receipt = self.collect(args)
        self.assertEqual(code, 2)
        self.assertIn('timezone', receipt['error'])

    def test_nonfinite_timeout_rejected(self):
        code, receipt = self.collect(self.collection_args('--timeout', 'nan'))
        self.assertEqual(code, 2)
        self.assertIn('finite', receipt['error'])

    def test_busy_lock_blocks_without_tool_start(self):
        lock = self.root/'lock'
        future = (datetime.now(timezone.utc)+timedelta(minutes=5)).isoformat()
        with m.metal_lock(lock), patch.object(m, 'execute', side_effect=AssertionError('unexpected execution')):
            code, receipt = self.collect(self.collection_args('--execute', '--authority', 'fixture',
                                        '--lock', str(lock), '--deadline', future))
        self.assertEqual(code, 2)
        self.assertEqual(receipt['status'], 'blocked')

    def test_borrowed_lock_stays_held(self):
        lock = self.root/'lock'
        with m.metal_lock(lock) as fd:
            with m.metal_lock(lock, fd):
                pass
            with self.assertRaises(BlockingIOError):
                with m.metal_lock(lock):
                    self.fail('borrowed lease was released')
        with m.metal_lock(lock):
            pass

    def test_wrong_inherited_lock_rejected(self):
        a, b = self.root/'a', self.root/'b'
        b.touch()
        with m.metal_lock(a) as fd:
            with self.assertRaises(ValueError):
                with m.metal_lock(b, fd):
                    pass

    def test_timeout_reaps_cpu_process(self):
        out = m.new_run(self.root/'timeout')
        result = m.execute([sys.executable, '-c', 'import time; time.sleep(10)'], out, .1)
        self.assertEqual(result['status'], 'timed_out')
        self.assertLess(result['elapsed_seconds'], 4)
        self.assertIsNotNone(result['returncode'])
        self.assertTrue((out/'command.json').is_file())

    def test_existing_evidence_not_overwritten(self):
        path = self.put('evidence.json', {'original': 1})
        with self.assertRaises(FileExistsError):
            m.save(path, {'replacement': 2})
        self.assertEqual(json.loads(path.read_text()), {'original': 1})
        with self.assertRaises(FileExistsError):
            m.new_run(self.root)

    def test_report_roundtrip_and_tamper_detection(self):
        _, _ = self.normalize([{'name': 'A', 'start': 0, 'end': 20}])
        args = m.parser().parse_args(['report', '--events', str(self.root/'events.json'), '--out', str(self.root/'report')])
        with redirect_stdout(io.StringIO()):
            m.report(args)
        self.assertIn('unknown', (self.root/'report/REPORT.md').read_text())
        self.assertEqual(json.loads((self.root/'report/summary.json').read_text())['gpu_interval_union_ns'], 20)
        (self.root/'raw.json').write_text('{}')
        args.out = str(self.root/'tampered-report')
        with self.assertRaises(ValueError):
            m.report(args)
        self.assertFalse(Path(args.out).exists())


if __name__ == '__main__':
    unittest.main()
