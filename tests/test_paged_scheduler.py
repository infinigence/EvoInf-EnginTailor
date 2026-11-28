from __future__ import annotations

import queue
import threading
import time
import types

import pytest
import torch

from enginetailor.runtime import (
    DeploymentPolicy,
    GenerationRequest,
    PagedContinuousBatchEngine,
    SchedulerCapacityError,
    SchedulerPolicy,
    TorchPagedKVStorage,
)


class _Tokenizer:
    def encode(self, text: str):
        return types.SimpleNamespace(ids=[int(value) for value in text.split(",")])

    def decode(self, ids, **_kwargs):
        return str(ids[0])


def _storage(*, pages: int = 16) -> TorchPagedKVStorage:
    return TorchPagedKVStorage(
        n_layers=1,
        capacity_pages=pages,
        page_size=2,
        n_kv_heads=1,
        head_dim=1,
        device="cpu",
        dtype=torch.float32,
    )


def _forward(input_ids: torch.Tensor, cache) -> torch.Tensor:
    values = input_ids.to(torch.float32).reshape(-1, 1, 1)
    cache.append(0, values, values)
    cache.advance(int(input_ids.numel()))
    logits = torch.zeros(input_ids.numel(), 16)
    logits[:, 7] = 1
    return logits


def _collect(engine: PagedContinuousBatchEngine, output: queue.Queue):
    items = []
    while True:
        item = output.get(timeout=3)
        if item is engine._SENTINEL:
            return items
        items.append(item)


def test_paged_scheduler_completes_requests_and_reclaims_all_pages() -> None:
    storage = _storage()
    scheduler = PagedContinuousBatchEngine(
        forward=_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=2,
        max_len=32,
        device="cpu",
        prefix_cache=False,
    )
    scheduler.configure_policy(DeploymentPolicy(max_queue_size=8, priority_levels=2))
    first = scheduler.submit_request(GenerationRequest("first", "1,2,3", 3, priority=0))
    second = scheduler.submit_request(GenerationRequest("second", "4,5", 2, priority=1))

    assert _collect(scheduler, first)[-1] == ("7", "length")
    assert _collect(scheduler, second)[-1] == ("7", "length")
    scheduler.drain(timeout_ms=3_000)
    assert scheduler.requests_submitted == scheduler.requests_completed == 2
    metrics = scheduler.metrics_snapshot()
    assert metrics.max_itl_ms is not None
    assert metrics.generation_tps is not None and metrics.generation_tps > 0
    assert metrics.max_kv_cache_utilization is not None
    assert 0 < metrics.max_kv_cache_utilization <= 1
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_scheduler_bounds_total_admission_and_cancels_waiter() -> None:
    storage = _storage()
    entered = threading.Event()
    release = threading.Event()

    def blocking_forward(input_ids, cache):
        entered.set()
        assert release.wait(timeout=3)
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=blocking_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
        max_queue_size=1,
    )
    active = scheduler.submit("1", 2, request_id="active")
    assert entered.wait(timeout=3)
    waiting = scheduler.submit("2", 2, request_id="waiting")
    with pytest.raises(SchedulerCapacityError, match="admission is full"):
        scheduler.submit("3", 2, request_id="rejected")
    assert scheduler.cancel("waiting")
    release.set()

    assert _collect(scheduler, active)[-1] == ("7", "length")
    assert _collect(scheduler, waiting) == [("", "cancelled")]
    scheduler.drain(timeout_ms=3_000)
    assert scheduler.requests_cancelled == 1
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_scheduler_failure_reclaims_request_pages() -> None:
    storage = _storage()

    def failing_forward(input_ids, cache):
        _forward(input_ids, cache)
        raise RuntimeError("model failed")

    scheduler = PagedContinuousBatchEngine(
        forward=failing_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
    )
    output = scheduler.submit("1,2", 2, request_id="failure")
    items = _collect(scheduler, output)
    assert len(items) == 1
    assert isinstance(items[0], RuntimeError)
    scheduler.drain(timeout_ms=3_000)
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_scheduler_policy_prioritizes_waiters_fifo_within_level() -> None:
    storage = _storage()
    entered = threading.Event()
    release = threading.Event()
    admitted: list[str] = []

    def observed_forward(input_ids, cache):
        admitted.append(cache.block_table.request_id)
        if cache.block_table.request_id == "active":
            entered.set()
            assert release.wait(timeout=3)
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=observed_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
    )
    scheduler.configure_policy(DeploymentPolicy(max_queue_size=3, priority_levels=3))
    active = scheduler.submit("1", 1, request_id="active")
    assert entered.wait(timeout=3)
    low_first = scheduler.submit("2", 1, request_id="low-first", priority=2)
    low_second = scheduler.submit("3", 1, request_id="low-second", priority=2)
    high = scheduler.submit("4", 1, request_id="high", priority=0)
    with pytest.raises(ValueError, match="outside scheduler policy"):
        scheduler.submit("5", 1, request_id="invalid", priority=3)
    release.set()

    assert _collect(scheduler, active)[-1] == ("7", "length")
    assert _collect(scheduler, high)[-1] == ("7", "length")
    assert _collect(scheduler, low_first)[-1] == ("7", "length")
    assert _collect(scheduler, low_second)[-1] == ("7", "length")
    assert admitted == ["active", "high", "low-first", "low-second"]
    scheduler.drain(timeout_ms=3_000)
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_scheduler_policy_times_out_and_reclaims_active_request() -> None:
    storage = _storage()
    entered = threading.Event()
    release = threading.Event()

    def slow_forward(input_ids, cache):
        entered.set()
        assert release.wait(timeout=3)
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=slow_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
    )
    scheduler.configure_policy(
        DeploymentPolicy(max_queue_size=1, request_timeout_ms=20)
    )
    output = scheduler.submit("1,2", 2, request_id="timeout")
    assert entered.wait(timeout=3)
    time.sleep(0.05)
    release.set()

    assert _collect(scheduler, output) == [("", "timeout")]
    scheduler.drain(timeout_ms=3_000)
    assert scheduler.requests_timed_out == 1
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_executor_obeys_unified_chunk_and_decode_budgets() -> None:
    storage = _storage()
    calls: list[int] = []

    def observed_forward(input_ids, cache):
        calls.append(int(input_ids.numel()))
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=observed_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
        scheduler_policy=SchedulerPolicy(
            capacity=1,
            max_queue_size=1,
            prefill_token_budget=2,
            decode_token_budget=1,
            max_prefill_chunk_tokens=2,
        ),
    )
    output = scheduler.submit("1,2,3,4,5", 2, request_id="chunked")

    assert _collect(scheduler, output)[-1] == ("7", "length")
    assert calls == [2, 2, 1, 1]
    assert scheduler.prefill_forward_calls == 3
    assert scheduler.decode_forward_calls == 1
    metrics = scheduler.metrics_snapshot()
    assert metrics.submitted == metrics.completed == 1
    assert metrics.max_queue_depth == 1
    assert metrics.max_active_requests == 1
    assert metrics.max_queue_wait_ms >= 0
    assert metrics.max_ttft_ms >= metrics.max_queue_wait_ms
    scheduler.drain(timeout_ms=3_000)
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_executor_runs_exactly_one_token_per_decode_action() -> None:
    storage = _storage()
    calls: list[int] = []

    def observed_forward(input_ids, cache):
        calls.append(int(input_ids.numel()))
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=observed_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
        scheduler_policy=SchedulerPolicy(
            capacity=1,
            max_queue_size=1,
            prefill_token_budget=8,
            decode_token_budget=1,
            max_prefill_chunk_tokens=8,
        ),
    )
    output = scheduler.submit("1,2", 5, request_id="long-decode")

    events = _collect(scheduler, output)
    assert len(events) == 5
    assert events[-1] == ("7", "length")
    assert calls == [2, 1, 1, 1, 1]
    assert scheduler.decode_forward_calls == 4
    scheduler.drain(timeout_ms=3_000)
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()


def test_paged_executor_preemption_emits_reason_and_reclaims_pages() -> None:
    storage = _storage()
    entered = threading.Event()
    release = threading.Event()

    def blocking_forward(input_ids, cache):
        if cache.block_table.request_id == "low":
            entered.set()
            assert release.wait(timeout=3)
        return _forward(input_ids, cache)

    scheduler = PagedContinuousBatchEngine(
        forward=blocking_forward,
        tokenizer=_Tokenizer(),
        eos_ids=set(),
        storage=storage,
        capacity=1,
        max_len=32,
        device="cpu",
        prefix_cache=False,
        scheduler_policy=SchedulerPolicy(
            capacity=1,
            max_queue_size=1,
            prefill_token_budget=1,
            decode_token_budget=1,
            max_prefill_chunk_tokens=1,
            priority_levels=2,
            priority_aging_ms=0,
            preempt_lower_priority=True,
        ),
    )
    low = scheduler.submit("1,2", 2, request_id="low", priority=1)
    assert entered.wait(timeout=3)
    urgent = scheduler.submit("3", 1, request_id="urgent", priority=0)
    release.set()

    assert _collect(scheduler, low) == [("", "preempted")]
    assert _collect(scheduler, urgent)[-1] == ("7", "length")
    scheduler.drain(timeout_ms=3_000)
    assert scheduler.requests_preempted == 1
    assert storage.pool.free_pages == storage.pool.total_pages
    storage.runtime.assert_consistent()
    scheduler.close()
    storage.close()
