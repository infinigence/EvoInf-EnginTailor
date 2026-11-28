"""CPU simulations of graph lifecycle; these do not qualify real CUDA capture."""

from __future__ import annotations

import subprocess
import sys
import unittest
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import torch

from enginetailor.backends.decode_graph import DecodeGraph


class SimulatedCudaTensor(torch.Tensor):
    # Storage and math are CPU-only. Only the explicit capture precondition is
    # simulated; every torch.cuda entry used by the mechanism is patched below.
    @property
    def is_cuda(self):
        return True


class Stream:
    def __init__(self, name, events):
        self.name, self.events = name, events

    def wait_stream(self, other):
        self.events.append(("wait", self.name, other.name))

    def synchronize(self):
        self.events.append(("sync", self.name))


class DecodeGraphContract(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.input = torch.zeros(1, dtype=torch.long).as_subclass(SimulatedCudaTensor)
        self.position = torch.zeros(1, dtype=torch.long).as_subclass(
            SimulatedCudaTensor
        )
        self.main = Stream("main", self.events)
        self.warm = Stream("warm", self.events)
        self.scratch_at_wait = []
        original_wait = self.warm.wait_stream

        def record_wait(other):
            self.scratch_at_wait.append(int(self.position[0]))
            original_wait(other)

        self.warm.wait_stream = record_wait
        self.last_output = None
        self.throw = False
        self.fail_replay = False
        self.run_calls = 0
        outer = self

        class Graph:
            output = None

            def replay(self):
                outer.events.append(
                    ("replay", int(outer.position[0]), int(outer.input[0]))
                )
                if outer.fail_replay:
                    raise RuntimeError("simulated device failure")
                self.output.fill_(int(outer.input[0]) + int(outer.position[0]))

        @contextmanager
        def stream(s):
            self.events.append(("enter_stream", s.name))
            yield
            self.events.append(("exit_stream", s.name))

        @contextmanager
        def capture(g):
            self.events.append(("capture_begin",))
            yield
            g.output = self.last_output
            self.events.append(("capture_end",))

        for name, value in {
            "device": lambda *_: nullcontext(),
            "current_stream": lambda *_: self.main,
            "Stream": lambda **_: self.warm,
            "stream": stream,
            "CUDAGraph": Graph,
            "graph": capture,
        }.items():
            patcher = patch.object(torch.cuda, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.runtime = DecodeGraph(
            self.static_forward,
            input_id=self.input,
            position=self.position,
            capacity=16,
        )

    def static_forward(self):
        self.run_calls += 1
        self.events.append(("run", int(self.position[0]), int(self.input[0])))
        if self.throw:
            raise RuntimeError("simulated capture failure")
        self.last_output = torch.tensor(
            [float(self.input[0]) + float(self.position[0])]
        )
        return self.last_output

    def test_capture_order_and_no_implicit_replay_or_length_advance(self):
        self.runtime.capture(7, position=5)
        self.assertEqual(
            self.events,
            [
                ("wait", "warm", "main"),
                ("enter_stream", "warm"),
                ("run", 15, 7),
                ("run", 15, 7),
                ("run", 15, 7),
                ("exit_stream", "warm"),
                ("wait", "main", "warm"),
                ("capture_begin",),
                ("run", 5, 7),
                ("capture_end",),
            ],
        )
        self.assertEqual(self.scratch_at_wait, [15])
        self.assertFalse(hasattr(self.runtime, "cur_len"))
        self.assertIs(self.runtime.input_id, self.input)
        self.assertIs(self.runtime.position, self.position)
        self.assertEqual(int(self.position[0]), 5)

    def test_positions_are_caller_owned_and_output_is_borrowed(self):
        self.runtime.capture(7, position=5)
        output = self.runtime.replay(torch.tensor([9]), position=5)
        self.assertEqual(float(output[0]), 14)
        following = self.runtime.replay(3, position=2)
        self.assertIs(output, following)
        self.assertEqual(float(output[0]), 5)
        self.assertEqual(self.run_calls, 4)
        self.assertEqual(int(self.position[0]), 2)

    def test_replay_before_capture_and_repeated_capture_fail(self):
        with self.assertRaisesRegex(RuntimeError, "capture must complete"):
            self.runtime.replay(1, position=0)
        self.runtime.capture(1, position=0)
        with self.assertRaisesRegex(RuntimeError, "already exists"):
            self.runtime.capture(1, position=0)

    def test_capacity_and_scratch_checked_before_callback_writes(self):
        for pos in [-1, 16]:
            with self.assertRaises(ValueError):
                self.runtime.capture(1, position=pos)
        with self.assertRaisesRegex(ValueError, "committed prefix"):
            self.runtime.capture(1, position=5, warmup_position=4)
        with self.assertRaises(TypeError):
            self.runtime.capture(1, position=True)
        self.assertEqual(self.run_calls, 0)
        self.runtime.capture(1, position=15)
        with self.assertRaises(ValueError):
            self.runtime.replay(2, position=16)

    def test_failed_capture_cannot_be_replayed_or_retried(self):
        self.throw = True
        with self.assertRaisesRegex(RuntimeError, "simulated capture"):
            self.runtime.capture(1, position=0)
        self.assertIsNone(self.runtime.graph)
        self.assertIsNone(self.runtime.static_logits)
        self.throw = False
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.runtime.capture(1, position=0)
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.runtime.replay(1, position=0)

    def test_failed_replay_invalidates_the_graph(self):
        self.runtime.capture(1, position=0)
        self.fail_replay = True
        with self.assertRaisesRegex(RuntimeError, "device failure"):
            self.runtime.replay(1, position=0)
        self.fail_replay = False
        with self.assertRaisesRegex(RuntimeError, "failed"):
            self.runtime.replay(1, position=0)

    def test_close_waits_then_releases_and_is_idempotent(self):
        self.runtime.capture(1, position=0)
        self.runtime.replay(1, position=0)
        self.runtime.close()
        self.runtime.close()
        self.assertEqual(self.events.count(("sync", "main")), 1)
        self.assertIsNone(self.runtime.graph)
        self.assertIsNone(self.runtime.static_logits)
        self.assertIsNone(self.runtime._run_static)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            self.runtime.replay(1, position=0)

    def test_invalid_token_does_not_replay(self):
        self.runtime.capture(1, position=0)
        for token in [True, 1.2, torch.tensor([1, 2]), torch.tensor([1.0])]:
            with self.assertRaises((ValueError, TypeError)):
                self.runtime.replay(token, position=0)
        self.assertFalse(any(e[0] == "replay" for e in self.events))

    def test_constructor_rejects_aliasing_or_wrong_shape(self):
        with self.assertRaisesRegex(ValueError, "alias"):
            DecodeGraph(
                self.static_forward,
                input_id=self.input,
                position=self.input,
                capacity=16,
            )
        with self.assertRaises(ValueError):
            DecodeGraph(
                self.static_forward,
                input_id=torch.zeros(2, dtype=torch.long),
                position=self.position,
                capacity=16,
            )
        with self.assertRaises(ValueError):
            DecodeGraph(
                self.static_forward,
                input_id=self.input,
                position=self.position,
                capacity=0,
            )

    def test_real_cpu_tensors_do_not_claim_cuda_capture(self):
        runtime = DecodeGraph(
            self.static_forward,
            input_id=torch.zeros(1, dtype=torch.long),
            position=torch.zeros(1, dtype=torch.long),
            capacity=8,
        )
        with self.assertRaisesRegex(RuntimeError, "requires CUDA"):
            runtime.capture(1, position=0)

    def test_import_closure_does_not_load_models_or_optional_backends(self):
        root = Path(__file__).resolve().parents[1]
        script = """
import importlib.abc
import sys
sys.path.insert(0, sys.argv[1])
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(('enginetailor.models', 'enginetailor.serve', 'orchestrate',
                                'flashinfer', 'flash_attn')):
            raise AssertionError('unexpected graph dependency: ' + fullname)
sys.meta_path.insert(0, Block())
from enginetailor.backends.decode_graph import DecodeGraph
"""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", script, str(root)],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)




class LegacyGraphAdapter(unittest.TestCase):
    def test_decoder_has_no_new_reference_cycle_and_preserves_public_fields(self):
        import gc
        import weakref
        from types import SimpleNamespace

        from enginetailor.models.qwen3.graph_decode import GraphDecoder

        class Capture:
            def __init__(self, callback, **kwargs):
                self.callback = callback
                self.graph = object()
                self.static_logits = torch.ones(1, 3)
                self.calls = []

            def capture(self, token, **kwargs):
                self.calls.append(("capture", token, kwargs))

            def replay(self, token, **kwargs):
                self.calls.append(("replay", token, kwargs))
                return self.static_logits

        decoder = GraphDecoder.__new__(GraphDecoder)
        decoder.model = SimpleNamespace(forward_static=lambda *args: None)
        decoder.input_id = torch.zeros(1, dtype=torch.long)
        decoder.idx = torch.zeros(1, dtype=torch.long)
        decoder.k_buf, decoder.v_buf = [], []
        decoder.key_pos = torch.arange(8)
        decoder.max_len, decoder.cur_len = 8, 3
        with patch("enginetailor.backends.decode_graph.DecodeGraph", Capture):
            decoder.capture(2)
            self.assertIs(decoder.graph, decoder._decode_capture.graph)
            self.assertIs(decoder.step_logits(2), decoder.static_logits)
            self.assertEqual(decoder.cur_len, 4)
            self.assertEqual(
                decoder._decode_capture.calls[-1], ("replay", 2, {"position": 3})
            )
        ref = weakref.ref(decoder)
        enabled = gc.isenabled()
        gc.disable()
        try:
            del decoder
            self.assertIsNone(ref())
        finally:
            if enabled:
                gc.enable()


if __name__ == "__main__":
    unittest.main()
