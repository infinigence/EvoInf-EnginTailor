from __future__ import annotations

import types
import unittest
import queue
import threading

import torch

from enginetailor.backends.qwen_two_graph import QwenTwoGraphRuntime, normalize_mode
from enginetailor.serve_openai import ContinuousBatchEngine, _Job


class QwenTwoGraphPolicyTests(unittest.TestCase):
    def _runtime(self, mode: str) -> QwenTwoGraphRuntime:
        model = types.SimpleNamespace(dtype=torch.bfloat16, device="cpu")
        decoder = types.SimpleNamespace(
            B=16,
            max_len=2048,
            attn_scale_graphs=[(256, object()), (512, object()), (2048, object())],
        )
        return QwenTwoGraphRuntime(model, decoder, mode)

    def test_public_modes_are_stable(self):
        self.assertEqual(normalize_mode("0"), "0")
        self.assertEqual(normalize_mode(" 1 "), "1")
        self.assertEqual(normalize_mode("AUTO"), "auto")
        self.assertEqual(normalize_mode("bad"), "bad")

    def test_zero_is_exact_fail_closed_dispatch(self):
        runtime = self._runtime("0")
        self.assertEqual(runtime.health()["effective_mode"], "0")
        self.assertIsNone(runtime.try_prefill(3, torch.arange(4)))
        health = runtime.health()
        self.assertEqual(health["fallback_count"], 1)
        self.assertEqual(health["replay_count"], 0)
        self.assertEqual(health["observed"]["length_histogram"], {"4": 1})

    def test_invalid_and_unsupported_modes_do_not_capture(self):
        invalid = self._runtime("bogus").health()
        self.assertEqual(invalid["effective_mode"], "0")
        self.assertIn("unsupported_mode", invalid["reason"])
        unsupported = self._runtime("1").health()
        self.assertEqual(unsupported["effective_mode"], "0")
        self.assertIn("unsupported_contract", unsupported["reason"])
        self.assertEqual(unsupported["capture_count"], 0)


class QwenTwoGraphServeDispatchTests(unittest.TestCase):
    def test_graph_a_result_wins_before_generic_singleton(self):
        cb = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
        cb.use_llama_g1_prefill = False
        cb.qwen_two_graph = types.SimpleNamespace(
            try_prefill=lambda slot, prompt: (int(prompt.numel()), 77)
        )
        cb.dec = types.SimpleNamespace(
            prefill_slot=lambda *args, **kwargs: self.fail("fallback ran")
        )
        self.assertEqual(cb._prefill_one(5, torch.arange(7)), (7, 77))

    def test_contract_miss_runs_unchanged_fallback(self):
        calls = []
        cb = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
        cb.use_llama_g1_prefill = False
        cb.qwen_two_graph = types.SimpleNamespace(
            try_prefill=lambda slot, prompt: None
        )
        cb.dec = types.SimpleNamespace(
            prefill_slot=lambda slot, prompt, **kwargs: (
                calls.append((slot, kwargs)),
                (int(prompt.numel()), 88),
            )[1]
        )
        self.assertEqual(cb._prefill_one(2, torch.arange(65)), (65, 88))
        self.assertEqual(
            calls, [(2, {"use_forward_prefill": False})]
        )

    def _install_shell(self, eos_ids: set[int]) -> ContinuousBatchEngine:
        cb = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
        cb.B = 1
        cb.slots = [None]
        cb.pos = [0]
        cb.tok_ids = [0]
        cb.eos_ids = eos_ids
        cb.use_retire_overlap = False
        cb._decode_piece = lambda token: f"<{token}>"
        cb._condition = threading.Condition()
        cb.scheduler = types.SimpleNamespace(
            record_output=lambda _request_id: False,
            finish=lambda _request_id: None,
        )
        cb._jobs = {}
        cb.requests_completed = 0
        cb.max_ttft_ms = 0.0
        cb.max_itl_ms = None
        cb.output_tokens = 0
        cb._first_output_ns = None
        cb._last_output_ns = None
        return cb

    def test_eos_and_max_tokens_one_still_free_slot(self):
        eos = self._install_shell({99})
        eos_job = _Job("eos", torch.arange(3), 4, queue.Queue())
        eos._jobs[eos_job.request_id] = eos_job
        eos._install_after_prefill(0, eos_job, 3, 99)
        self.assertIsNone(eos.slots[0])
        self.assertEqual((eos.tok_ids[0], eos.pos[0]), (0, 0))

        one = self._install_shell(set())
        one_job = _Job("one", torch.arange(3), 1, queue.Queue())
        one._jobs[one_job.request_id] = one_job
        one._install_after_prefill(0, one_job, 3, 77)
        self.assertIsNone(one.slots[0])
        self.assertEqual((one.tok_ids[0], one.pos[0]), (0, 0))


if __name__ == "__main__":
    unittest.main()
