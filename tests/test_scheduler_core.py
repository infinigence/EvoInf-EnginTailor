from __future__ import annotations

from dataclasses import replace

import pytest

from enginetailor.engine_plan import SLAEnvelope
from enginetailor.runtime import (
    SchedulerAdmissionError,
    SchedulerMetrics,
    SchedulerPolicy,
    SchedulerSLA,
    TerminalReason,
    UnifiedScheduler,
    WorkKind,
    evaluate_scheduler_sla,
)


def _policy(**overrides) -> SchedulerPolicy:
    values = {
        "capacity": 2,
        "max_queue_size": 2,
        "prefill_token_budget": 8,
        "decode_token_budget": 2,
        "max_prefill_chunk_tokens": 4,
        "priority_levels": 3,
        "priority_aging_ms": 1_000,
    }
    values.update(overrides)
    return SchedulerPolicy(**values)


def test_scheduler_bounds_active_plus_waiting_admission() -> None:
    scheduler = UnifiedScheduler(_policy(capacity=1, max_queue_size=1))
    scheduler.submit("active", prompt_tokens=1, max_new_tokens=1, now_ns=0)
    scheduler.submit("waiting", prompt_tokens=1, max_new_tokens=1, now_ns=0)
    with pytest.raises(SchedulerAdmissionError, match="queue is full"):
        scheduler.submit("rejected", prompt_tokens=1, max_new_tokens=1, now_ns=0)


def test_scheduler_applies_chunk_and_cycle_token_budgets_fairly() -> None:
    scheduler = UnifiedScheduler(_policy())
    scheduler.submit("a", prompt_tokens=10, max_new_tokens=3, now_ns=0)
    scheduler.submit("b", prompt_tokens=6, max_new_tokens=3, now_ns=0)

    first = scheduler.cycle(now_ns=0)
    assert [
        (action.request_id, action.kind, action.token_budget) for action in first
    ] == [
        ("a", WorkKind.PREFILL, 4),
        ("b", WorkKind.PREFILL, 4),
    ]
    second = scheduler.cycle(now_ns=1)
    assert [
        (action.request_id, action.kind, action.token_budget) for action in second
    ] == [
        ("a", WorkKind.PREFILL, 4),
        ("b", WorkKind.PREFILL, 2),
    ]
    third = scheduler.cycle(now_ns=2)
    assert [
        (action.request_id, action.kind, action.token_budget) for action in third
    ] == [
        ("a", WorkKind.PREFILL, 2),
        ("b", WorkKind.DECODE, 1),
    ]


def test_scheduler_decode_budget_rotates_fairly() -> None:
    scheduler = UnifiedScheduler(
        _policy(capacity=3, decode_token_budget=1, prefill_token_budget=3)
    )
    for request_id in ("a", "b", "c"):
        scheduler.submit(request_id, prompt_tokens=1, max_new_tokens=3, now_ns=0)
    scheduler.cycle(now_ns=0)
    assert [scheduler.cycle(now_ns=step)[0].request_id for step in range(1, 4)] == [
        "a",
        "b",
        "c",
    ]


def test_scheduler_cancellation_and_deadline_produce_terminal_actions() -> None:
    scheduler = UnifiedScheduler(_policy(request_timeout_ms=10))
    scheduler.submit("cancel", prompt_tokens=2, max_new_tokens=2, now_ns=0)
    scheduler.submit("timeout", prompt_tokens=2, max_new_tokens=2, now_ns=0)
    assert scheduler.cancel("cancel")
    actions = scheduler.cycle(now_ns=10_000_000)
    assert {(action.request_id, action.terminal_reason) for action in actions} == {
        ("cancel", TerminalReason.CANCELLED),
        ("timeout", TerminalReason.TIMEOUT),
    }
    assert scheduler.request_count == 0


def test_scheduler_explicit_priority_preemption_is_fail_visible() -> None:
    scheduler = UnifiedScheduler(
        _policy(capacity=1, preempt_lower_priority=True, priority_aging_ms=0)
    )
    scheduler.submit(
        "low",
        prompt_tokens=8,
        max_new_tokens=8,
        priority=2,
        now_ns=0,
    )
    scheduler.cycle(now_ns=0)
    scheduler.submit(
        "urgent",
        prompt_tokens=1,
        max_new_tokens=1,
        priority=0,
        now_ns=1,
    )
    actions = scheduler.cycle(now_ns=1)
    assert actions[0].kind is WorkKind.TERMINATE
    assert actions[0].request_id == "low"
    assert actions[0].terminal_reason is TerminalReason.PREEMPTED
    assert actions[1].request_id == "urgent"
    assert actions[1].kind is WorkKind.PREFILL


def test_scheduler_aging_promotes_waiting_requests_without_reordering_fifo_ties() -> (
    None
):
    scheduler = UnifiedScheduler(
        _policy(capacity=1, priority_aging_ms=10, preempt_lower_priority=False)
    )
    scheduler.submit("active", prompt_tokens=1, max_new_tokens=1, priority=0, now_ns=0)
    scheduler.submit("aged", prompt_tokens=1, max_new_tokens=1, priority=2, now_ns=0)
    scheduler.cycle(now_ns=0)
    assert scheduler.finish("active") is not None
    actions = scheduler.cycle(now_ns=20_000_000)
    assert actions[0].request_id == "aged"
    assert actions[0].kind is WorkKind.PREFILL


def test_scheduler_sla_gate_is_machine_checked_and_fail_closed() -> None:
    metrics = SchedulerMetrics(
        submitted=100,
        completed=100,
        timed_out=1,
        max_queue_depth=4,
        max_active_requests=2,
        max_queue_wait_ms=8.0,
        max_ttft_ms=19.0,
        max_itl_ms=5.0,
        generation_tps=200.0,
        max_kv_cache_utilization=0.75,
    )
    sla = SchedulerSLA(
        max_queue_depth=4,
        max_queue_wait_ms=10.0,
        max_ttft_ms=20.0,
        max_timeout_rate=0.02,
        max_itl_ms=6.0,
        min_generation_tps=180.0,
        max_kv_cache_utilization=0.8,
    )
    assert evaluate_scheduler_sla(metrics, sla).passed

    failed = evaluate_scheduler_sla(replace(metrics, max_ttft_ms=21.0), sla)
    assert not failed.passed
    assert failed.violations == ("max_ttft_ms: observed=21.0 limit=20.0",)

    unavailable = evaluate_scheduler_sla(
        SchedulerMetrics(submitted=1),
        SchedulerSLA(
            max_itl_ms=10,
            min_generation_tps=1,
            max_kv_cache_utilization=0.9,
        ),
    )
    assert unavailable.violations == (
        "max_itl_ms: observed=unavailable limit=10",
        "max_kv_cache_utilization: observed=unavailable limit=0.9",
        "min_generation_tps: observed=unavailable limit=1",
    )


def test_scheduler_runtime_metrics_feed_the_sla_gate() -> None:
    scheduler = UnifiedScheduler(
        _policy(capacity=1, max_queue_size=1, request_timeout_ms=10)
    )
    scheduler.submit("served", prompt_tokens=1, max_new_tokens=1, now_ns=0)
    scheduler.submit("timeout", prompt_tokens=1, max_new_tokens=1, now_ns=0)
    actions = scheduler.cycle(now_ns=5_000_000)
    assert actions[0].request_id == "served"
    scheduler.record_output("served", now_ns=8_000_000)
    scheduler.finish("served")
    timeout = scheduler.cycle(now_ns=10_000_000)
    assert timeout[0].terminal_reason is TerminalReason.TIMEOUT

    metrics = scheduler.metrics
    assert metrics.submitted == metrics.completed == 2
    assert metrics.timed_out == 1
    assert metrics.max_queue_depth == 2
    assert metrics.max_active_requests == 1
    assert metrics.max_queue_wait_ms == 5.0
    assert metrics.max_ttft_ms == 8.0
    assert metrics.timeout_rate == 0.5

    passed = evaluate_scheduler_sla(
        metrics,
        SchedulerSLA(
            max_queue_depth=2,
            max_queue_wait_ms=5,
            max_ttft_ms=8,
            max_timeout_rate=0.5,
        ),
    )
    assert passed.passed and not passed.violations
    failed = evaluate_scheduler_sla(
        metrics,
        SchedulerSLA(max_ttft_ms=7, max_timeout_rate=0.25),
    )
    assert not failed.passed
    assert len(failed.violations) == 2


def test_scheduler_sla_projects_target_envelope_without_deployment_policy() -> None:
    envelope = SLAEnvelope(
        max_queue_depth=4,
        max_queue_wait_ms=10,
        max_ttft_ms=20,
        max_itl_ms=5,
        min_generation_tps=1_000,
        min_request_throughput=10,
        max_timeout_rate=0.02,
        max_kv_cache_utilization=0.9,
        max_accelerator_memory_bytes=80_000_000_000,
    )
    assert SchedulerSLA.from_envelope(envelope) == SchedulerSLA(
        max_queue_depth=4,
        max_queue_wait_ms=10,
        max_ttft_ms=20,
        max_timeout_rate=0.02,
        max_itl_ms=5,
        min_generation_tps=1_000,
        max_kv_cache_utilization=0.9,
        min_request_tps=10,
        max_accelerator_memory_bytes=80_000_000_000,
    )
