from __future__ import annotations

import queue
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")

from enginetailor.runtime import (
    GenerationRequest,
    SchedulerPolicy,
    UnifiedScheduler,
)
from enginetailor.serve_openai import ContinuousBatchEngine


def _shell(*, policy: SchedulerPolicy) -> ContinuousBatchEngine:
    engine = ContinuousBatchEngine.__new__(ContinuousBatchEngine)
    engine.B = policy.capacity
    engine.max_len = 32
    engine.device = "cpu"
    engine.tok = types.SimpleNamespace(
        encode=lambda text: types.SimpleNamespace(
            ids=[int(value) for value in text.split(",")]
        ),
        decode=lambda ids, **_kwargs: str(ids[0]),
    )
    engine.eos_ids = set()
    engine.incoming = queue.Queue()
    engine.slots = [None] * policy.capacity
    engine.tok_ids = [0] * policy.capacity
    engine.pos = [0] * policy.capacity
    engine._stop = False
    engine._condition = threading.Condition(threading.RLock())
    engine._accepting = True
    engine._jobs = {}
    engine._waiting = []
    engine._available = {}
    engine.scheduler = UnifiedScheduler(policy)
    engine.requests_submitted = 0
    engine.requests_completed = 0
    engine.requests_cancelled = 0
    engine.requests_timed_out = 0
    engine.requests_preempted = 0
    engine.requests_failed = 0
    engine.max_queue_depth = 0
    engine.max_active_requests = 0
    engine.max_queue_wait_ms = 0.0
    engine.max_ttft_ms = 0.0
    engine.max_itl_ms = None
    engine.output_tokens = 0
    engine._first_output_ns = None
    engine._last_output_ns = None
    engine.requests_completed = 0
    engine.requests_cancelled = 0
    engine.requests_timed_out = 0
    engine.requests_preempted = 0
    engine.requests_failed = 0
    engine.max_queue_depth = 0
    engine.max_active_requests = 0
    engine.max_queue_wait_ms = 0.0
    engine.max_ttft_ms = 0.0
    engine.use_batched_prefill = False
    engine.admit_gather_ms = 0.0
    engine.use_pad_bucket = False
    engine.use_retire_overlap = False
    engine.use_llama_g1_prefill = False
    engine.qwen_two_graph = None
    engine.execution_plan = None
    engine.dec = types.SimpleNamespace(
        prefill_slot=lambda _slot, prompt, **_kwargs: (int(prompt.numel()), 7)
    )
    return engine


def test_contiguous_adapter_uses_shared_priority_and_cancel_actions() -> None:
    engine = _shell(
        policy=SchedulerPolicy(
            capacity=1,
            max_queue_size=2,
            prefill_token_budget=32,
            decode_token_budget=1,
            max_prefill_chunk_tokens=32,
            priority_levels=3,
        )
    )
    low = engine.submit_request(GenerationRequest("low", "1,2", 2, priority=2))
    high = engine.submit_request(GenerationRequest("high", "3,4", 2, priority=0))
    engine._admit()
    assert engine.slots[0].job.request_id == "high"
    assert high.get(timeout=1) == ("7", None)
    assert low.empty()

    assert engine.cancel("high")
    engine._admit()
    assert high.get(timeout=1) == ("", "cancelled")
    assert high.get(timeout=1) is engine._SENTINEL
    assert engine.slots[0].job.request_id == "low"
    assert low.get(timeout=1) == ("7", None)


def test_contiguous_adapter_applies_timeout_and_bounded_backpressure() -> None:
    engine = _shell(
        policy=SchedulerPolicy(
            capacity=1,
            max_queue_size=1,
            prefill_token_budget=32,
            decode_token_budget=1,
            max_prefill_chunk_tokens=32,
            request_timeout_ms=1,
        )
    )
    timed_out = engine.submit("1", 2, request_id="timeout")
    waiting = engine.submit("2", 2, request_id="waiting")
    with pytest.raises(RuntimeError, match="admission is full"):
        engine.submit("3", 2, request_id="rejected")
    time.sleep(0.01)
    engine._admit()
    for output in (timed_out, waiting):
        assert output.get(timeout=1) == ("", "timeout")
        assert output.get(timeout=1) is engine._SENTINEL
    assert not engine._jobs
    assert all(slot is None for slot in engine.slots)
    metrics = engine.metrics_snapshot()
    assert metrics.submitted == metrics.completed == 2
    assert metrics.timed_out == 2
    assert metrics.max_queue_depth == 2


def test_contiguous_adapter_consumes_decode_actions_before_graph_replay() -> None:
    engine = _shell(
        policy=SchedulerPolicy(
            capacity=2,
            max_queue_size=1,
            prefill_token_budget=64,
            decode_token_budget=2,
            max_prefill_chunk_tokens=32,
        )
    )
    engine.submit("1,2", 3, request_id="a")
    engine.submit("3,4", 3, request_id="b")

    grants, new = engine._admit()
    assert grants == frozenset()
    assert new == frozenset({"a", "b"})
    assert not engine._decode_batch_ready(grants, new)

    grants, new = engine._admit()
    assert grants == frozenset({"a", "b"})
    assert not new
    assert engine._decode_batch_ready(grants, new)


def test_contiguous_adapter_rejects_partial_fixed_graph_decode_grants() -> None:
    engine = _shell(
        policy=SchedulerPolicy(
            capacity=2,
            max_queue_size=1,
            prefill_token_budget=64,
            decode_token_budget=1,
            max_prefill_chunk_tokens=32,
        )
    )
    engine.submit("1,2", 3, request_id="a")
    engine.submit("3,4", 3, request_id="b")
    engine._admit()

    grants, new = engine._admit()
    assert len(grants) == 1
    with pytest.raises(RuntimeError, match="cannot honor this decode action set"):
        engine._decode_batch_ready(grants, new)
