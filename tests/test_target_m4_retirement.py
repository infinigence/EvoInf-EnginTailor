"""CPU integration tests for normal public-server retirement and fail-closed cleanup."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from urllib.error import HTTPError
from unittest.mock import patch

from orchestrate import target_m4_realqa as public
from tests.test_target_m4_realqa import proof_fixture

ROOT = Path(__file__).resolve().parents[1]
SERVER = r'''
import json, sys, time
from pathlib import Path
from types import SimpleNamespace
from orchestrate import target_m4_realqa as public
from enginetailor.models.mlx.m4 import support
port, config, marker, mode = sys.argv[1:]
data, binding = json.loads(config)
class Runner:
    mx = SimpleNamespace(synchronize=lambda: None)
    def stream_tokens(self, ids, *, max_new_tokens, eos_token_ids, teacher_tokens=None):
        yield from [10, 20, 2]
    def memory_stats(self): return {"peak_bytes": 1000000}
    def reset_peak_memory(self): pass
    def close(self):
        Path(marker + '.started').write_text('started')
        if mode == 'raise': raise RuntimeError('synthetic runner close failed')
        time.sleep(30 if mode == 'hang' else .65)
        Path(marker + '.closed').write_text('closed')
public.new_runner = lambda *args: Runner()
support.load_tokenizer = lambda *args: SimpleNamespace(decode=lambda ids,skip_special_tokens: 'answer' if skip_special_tokens else 'answer<EOS>')
public.server(None, None, data, binding, port)
'''

class RetirementTests(unittest.TestCase):
    def run_arm(self, mode, folder, timeout=8):
        from enginetailor.models.mlx.m4 import support
        data, binding, unused = proof_fixture()
        destination = folder / 'public-realqa-bench'; destination.mkdir()
        marker = folder / 'runner'
        processes = []
        real_owned = public.owned_process
        @contextlib.contextmanager
        def owned(argv, **kwargs):
            self.assertEqual(kwargs['grace'], .4)
            self.assertEqual(argv[3], '_server')
            command = [sys.executable, '-c', SERVER, argv[-1], json.dumps([data,binding]), str(marker), mode]
            with real_owned(command, **kwargs) as process:
                processes.append(process)
                yield process
        tokenizer = SimpleNamespace(decode=lambda ids,skip_special_tokens: 'answer' if skip_special_tokens else 'answer<EOS>')
        with patch.dict(os.environ, {'ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC':str(time.monotonic()+timeout)}), patch.object(public, 'owned_process', side_effect=owned), patch.object(support, 'load_tokenizer', return_value=tokenizer), patch.object(public, 'swap_state', return_value={'swapins':0,'swapouts':0}), patch.object(public, 'finish_job', return_value={'swapins':0,'swapouts':0}), contextlib.redirect_stdout(io.StringIO()):
            try:
                return public.arm(ROOT, None, data, binding, 0, destination)
            finally:
                self.assertTrue(processes)
                for process in processes:
                    self.assertIsNotNone(process.returncode)
                    self.assertFalse(public.group_alive(process.pid))

    def test_slow_normal_close_completes_before_emergency_cleanup(self):
        with tempfile.TemporaryDirectory() as raw:
            folder=Path(raw)
            result=self.run_arm('slow',folder)
            self.assertEqual(result['status'],'completed')
            self.assertTrue((folder/'runner.closed').exists())
            self.assertEqual(len(result['rows']),32)
            self.assertEqual(len(result['native_diagnostic']),16)
            self.assertFalse((folder/'public-realqa-bench/arm00.partial.json').exists())

    def test_wrong_missing_or_extra_retirement_identity_keeps_server_live(self):
        real_request = public._json_request
        rejected = []
        def request(url, payload=None):
            if url.endswith('/retire'):
                invalid = [dict(payload, source_commit='wrong'), {}, dict(payload, extra='unexpected')]
                for identity in invalid:
                    with self.assertRaises(HTTPError) as caught:
                        real_request(url, identity)
                    self.assertEqual(caught.exception.code, 400)
                    rejected.append(identity)
                    self.assertIsInstance(real_request(url.removesuffix('/retire')), dict)
            return real_request(url, payload)
        with tempfile.TemporaryDirectory() as raw:
            folder=Path(raw)
            with patch.object(public, '_json_request', side_effect=request):
                result=self.run_arm('slow',folder)
            self.assertEqual(len(rejected),3)
            self.assertEqual(result['status'],'completed')
            self.assertTrue((folder/'runner.closed').exists())

    def test_malformed_retirement_ack_rejects_complete_arm(self):
        real_request = public._json_request
        def request(url, payload=None):
            result = real_request(url, payload)
            if url.endswith('/retire'):
                result['manifest_sha256'] = 'wrong'
            return result
        with tempfile.TemporaryDirectory() as raw:
            folder=Path(raw)
            with patch.object(public, '_json_request', side_effect=request):
                with self.assertRaisesRegex(ValueError, 'retirement acknowledgment differs'):
                    self.run_arm('slow',folder)
            result=json.loads((folder/'public-realqa-bench/arm00.partial.json').read_text())
            self.assertEqual(result['status'],'failed')
            self.assertEqual(len(result['rows']),32)
            self.assertEqual(len(result['native_diagnostic']),16)
            self.assertFalse((folder/'public-realqa-bench/arm00.json').exists())

    def test_close_exception_rejects_arm_and_preserves_all_outputs(self):
        with tempfile.TemporaryDirectory() as raw:
            folder=Path(raw)
            with self.assertRaisesRegex(ValueError,'public server failed cleanup'):
                self.run_arm('raise',folder)
            result=json.loads((folder/'public-realqa-bench/arm00.partial.json').read_text())
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['server_returncode'],1)
            self.assertEqual(len(result['rows']),32)
            self.assertEqual(len(result['native_diagnostic']),16)
            self.assertFalse((folder/'public-realqa-bench/arm00.json').exists())

    def test_hung_close_keeps_absolute_deadline_and_emergency_kill(self):
        with tempfile.TemporaryDirectory() as raw:
            folder=Path(raw); started=time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                self.run_arm('hang',folder,timeout=2)
            self.assertLess(time.monotonic()-started,3.5)
            result=json.loads((folder/'public-realqa-bench/arm00.partial.json').read_text())
            self.assertEqual(result['status'],'failed')
            self.assertEqual(result['server_returncode'],-9)
            self.assertEqual(len(result['rows']),32)
            self.assertEqual(len(result['native_diagnostic']),16)
            self.assertFalse((folder/'runner.closed').exists())

if __name__=='__main__': unittest.main()
