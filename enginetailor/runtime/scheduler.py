"""Deterministic, execution-neutral scheduling policy for Runtime Host engines."""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum

from .contracts import RuntimeContractError


class SchedulerAdmissionError(RuntimeContractError):
    """A bounded scheduler cannot admit another request."""


class WorkKind(str, Enum):
    PREFILL = "prefill"
    DECODE = "decode"
    TERMINATE = "terminate"


class TerminalReason(str, Enum):
    CANCELLED = "cancelled"
    TIMEOUT = "timeout"
    PREEMPTED = "preempted"
    FAILED = "failed"
    FINISHED = "finished"


@dataclass(frozen=True)
class SchedulerPolicy:
    """Mutable deployment policy expressed as immutable scheduler limits."""

    capacity: int
    max_queue_size: int
    prefill_token_budget: int = 512
    decode_token_budget: int = 64
    max_prefill_chunk_tokens: int = 256
    request_timeout_ms: int = 0
    priority_levels: int = 1
    priority_aging_ms: int = 1_000
    preempt_lower_priority: bool = False

    def __post_init__(self) -> None:
        positive = (
            "capacity",
            "max_queue_size",
            "prefill_token_budget",
            "decode_token_budget",
            "max_prefill_chunk_tokens",
            "priority_levels",
        )
        for name in positive:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise RuntimeContractError(f"{name} must be an integer >= 1")
        for name in ("request_timeout_ms", "priority_aging_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RuntimeContractError(f"{name} must be an integer >= 0")
        if not isinstance(self.preempt_lower_priority, bool):
            raise RuntimeContractError("preempt_lower_priority must be a boolean")


@dataclass(frozen=True)
class ScheduleAction:
    request_id: str
    kind: WorkKind
    token_budget: int = 0
    terminal_reason: TerminalReason | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id:
            raise RuntimeContractError("schedule action request_id must be non-empty")
        if not isinstance(self.kind, WorkKind):
            raise RuntimeContractError("schedule action kind is invalid")
        if (
            isinstance(self.token_budget, bool)
            or not isinstance(self.token_budget, int)
            or self.token_budget < 0
        ):
            raise RuntimeContractError("schedule action token_budget must be >= 0")
        if self.kind is WorkKind.TERMINATE:
            if self.token_budget or not isinstance(
                self.terminal_reason, TerminalReason
            ):
                raise RuntimeContractError("terminate action requires only a reason")
        elif self.token_budget < 1 or self.terminal_reason is not None:
            raise RuntimeContractError("work action requires a positive token budget")


@dataclass(frozen=True)
class ScheduledRequestView:
    request_id: str
    phase: str
    priority: int
    prompt_tokens_remaining: int
    generated_tokens: int
    max_new_tokens: int
    enqueued_ns: int
    deadline_ns: int | None


@dataclass(frozen=True)
class SchedulerMetrics:
    submitted: int = 0
    completed: int = 0
    cancelled: int = 0
    timed_out: int = 0
    preempted: int = 0
    failed: int = 0
    max_queue_depth: int = 0
    max_active_requests: int = 0
    max_queue_wait_ms: float = 0.0
    max_ttft_ms: float = 0.0
    max_itl_ms: float | None = None
    generation_tps: float | None = None
    max_kv_cache_utilization: float | None = None
    request_tps: float | None = None
    max_accelerator_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "submitted",
            "completed",
            "cancelled",
            "timed_out",
            "preempted",
            "failed",
            "max_queue_depth",
            "max_active_requests",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RuntimeContractError(f"{name} must be an integer >= 0")
        for name in ("max_queue_wait_ms", "max_ttft_ms"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise RuntimeContractError(f"{name} must be numeric and >= 0")
        for name in ("max_itl_ms", "generation_tps", "request_tps"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise RuntimeContractError(f"{name} must be numeric and >= 0")
        utilization = self.max_kv_cache_utilization
        if utilization is not None and (
            isinstance(utilization, bool)
            or not isinstance(utilization, (int, float))
            or not 0 <= utilization <= 1
        ):
            raise RuntimeContractError(
                "max_kv_cache_utilization must be between 0 and 1"
            )
        memory = self.max_accelerator_memory_bytes
        if memory is not None and (
            isinstance(memory, bool) or not isinstance(memory, int) or memory < 0
        ):
            raise RuntimeContractError(
                "max_accelerator_memory_bytes must be an integer >= 0"
            )

    @property
    def timeout_rate(self) -> float:
        return 0.0 if self.submitted == 0 else self.timed_out / self.submitted


@dataclass(frozen=True)
class SchedulerSLA:
    max_queue_depth: int | None = None
    max_queue_wait_ms: float | None = None
    max_ttft_ms: float | None = None
    max_timeout_rate: float | None = None
    max_itl_ms: float | None = None
    min_generation_tps: float | None = None
    max_kv_cache_utilization: float | None = None
    min_request_tps: float | None = None
    max_accelerator_memory_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.max_queue_depth is not None and (
            isinstance(self.max_queue_depth, bool)
            or not isinstance(self.max_queue_depth, int)
            or self.max_queue_depth < 0
        ):
            raise RuntimeContractError("max_queue_depth must be an integer >= 0")
        for name in (
            "max_queue_wait_ms",
            "max_ttft_ms",
            "max_itl_ms",
            "min_generation_tps",
            "min_request_tps",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise RuntimeContractError(f"{name} must be numeric and >= 0")
        if self.max_timeout_rate is not None and (
            isinstance(self.max_timeout_rate, bool)
            or not isinstance(self.max_timeout_rate, (int, float))
            or not 0 <= self.max_timeout_rate <= 1
        ):
            raise RuntimeContractError("max_timeout_rate must be between 0 and 1")
        utilization = self.max_kv_cache_utilization
        if utilization is not None and (
            isinstance(utilization, bool)
            or not isinstance(utilization, (int, float))
            or not 0 <= utilization <= 1
        ):
            raise RuntimeContractError(
                "max_kv_cache_utilization must be between 0 and 1"
            )
        memory = self.max_accelerator_memory_bytes
        if memory is not None and (
            isinstance(memory, bool) or not isinstance(memory, int) or memory < 0
        ):
            raise RuntimeContractError(
                "max_accelerator_memory_bytes must be an integer >= 0"
            )

    @classmethod
    def from_envelope(cls, envelope: object) -> SchedulerSLA:
        """Project the scheduler-owned subset of a target SLAEnvelope."""
        from ..engine_plan import SLAEnvelope

        if not isinstance(envelope, SLAEnvelope):
            raise TypeError("envelope must be an SLAEnvelope")
        return cls(
            max_queue_depth=envelope.max_queue_depth,
            max_queue_wait_ms=envelope.max_queue_wait_ms,
            max_ttft_ms=envelope.max_ttft_ms,
            max_timeout_rate=envelope.max_timeout_rate,
            max_itl_ms=envelope.max_itl_ms,
            min_generation_tps=envelope.min_generation_tps,
            max_kv_cache_utilization=envelope.max_kv_cache_utilization,
            min_request_tps=envelope.min_request_throughput,
            max_accelerator_memory_bytes=(envelope.max_accelerator_memory_bytes),
        )


@dataclass(frozen=True)
class SchedulerSLAReport:
    passed: bool
    violations: tuple[str, ...]


def evaluate_scheduler_sla(
    metrics: SchedulerMetrics,
    sla: SchedulerSLA,
) -> SchedulerSLAReport:
    if not isinstance(metrics, SchedulerMetrics):
        raise TypeError("metrics must be SchedulerMetrics")
    if not isinstance(sla, SchedulerSLA):
        raise TypeError("sla must be SchedulerSLA")
    violations: list[str] = []
    checks = (
        ("max_queue_depth", metrics.max_queue_depth, sla.max_queue_depth),
        ("max_queue_wait_ms", metrics.max_queue_wait_ms, sla.max_queue_wait_ms),
        ("max_ttft_ms", metrics.max_ttft_ms, sla.max_ttft_ms),
        ("max_timeout_rate", metrics.timeout_rate, sla.max_timeout_rate),
        ("max_itl_ms", metrics.max_itl_ms, sla.max_itl_ms),
        (
            "max_kv_cache_utilization",
            metrics.max_kv_cache_utilization,
            sla.max_kv_cache_utilization,
        ),
        (
            "max_accelerator_memory_bytes",
            metrics.max_accelerator_memory_bytes,
            sla.max_accelerator_memory_bytes,
        ),
    )
    for name, observed, limit in checks:
        if limit is None:
            continue
        if observed is None:
            violations.append(f"{name}: observed=unavailable limit={limit}")
        elif observed > limit:
            violations.append(f"{name}: observed={observed} limit={limit}")
    if sla.min_generation_tps is not None:
        observed = metrics.generation_tps
        if observed is None:
            violations.append(
                "min_generation_tps: observed=unavailable "
                f"limit={sla.min_generation_tps}"
            )
        elif observed < sla.min_generation_tps:
            violations.append(
                f"min_generation_tps: observed={observed} "
                f"limit={sla.min_generation_tps}"
            )
    if sla.min_request_tps is not None:
        observed = metrics.request_tps
        if observed is None:
            violations.append(
                f"min_request_tps: observed=unavailable limit={sla.min_request_tps}"
            )
        elif observed < sla.min_request_tps:
            violations.append(
                f"min_request_tps: observed={observed} limit={sla.min_request_tps}"
            )
    return SchedulerSLAReport(not violations, tuple(violations))


def scheduler_sla_from_execution_plan(plan: object) -> SchedulerSLA:
    """Project immutable target qualification limits into the runtime gate."""
    from ..engine_plan import ExecutionPlan

    if not isinstance(plan, ExecutionPlan):
        raise TypeError("plan must be an ExecutionPlan")
    return SchedulerSLA.from_envelope(plan.target.sla)


@dataclass
class _Entry:
    request_id: str
    priority: int
    prompt_tokens_remaining: int
    generated_tokens: int
    max_new_tokens: int
    enqueued_ns: int
    deadline_ns: int | None
    sequence: int
    phase: str = "queued"
    last_scheduled: int = -1
    cancelled: bool = False
    first_output_ns: int | None = None


class UnifiedScheduler:
    """Pure state machine shared by paged and contiguous execution adapters."""

    def __init__(self, policy: SchedulerPolicy) -> None:
        if not isinstance(policy, SchedulerPolicy):
            raise TypeError("policy must be a SchedulerPolicy")
        self.policy = policy
        self._entries: dict[str, _Entry] = {}
        self._queued: set[str] = set()
        self._active: set[str] = set()
        self._sequence = 0
        self._cycle = 0
        self._submitted = 0
        self._completed = 0
        self._cancelled = 0
        self._timed_out = 0
        self._preempted = 0
        self._failed = 0
        self._max_queue_depth = 0
        self._max_active_requests = 0
        self._max_queue_wait_ms = 0.0
        self._max_ttft_ms = 0.0

    @property
    def queued_count(self) -> int:
        return len(self._queued)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def request_count(self) -> int:
        return len(self._entries)

    @property
    def metrics(self) -> SchedulerMetrics:
        """Return an immutable snapshot suitable for SLA evaluation."""
        return SchedulerMetrics(
            submitted=self._submitted,
            completed=self._completed,
            cancelled=self._cancelled,
            timed_out=self._timed_out,
            preempted=self._preempted,
            failed=self._failed,
            max_queue_depth=self._max_queue_depth,
            max_active_requests=self._max_active_requests,
            max_queue_wait_ms=self._max_queue_wait_ms,
            max_ttft_ms=self._max_ttft_ms,
        )

    def submit(
        self,
        request_id: str,
        *,
        prompt_tokens: int,
        max_new_tokens: int,
        priority: int = 0,
        now_ns: int | None = None,
    ) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise RuntimeContractError("request_id must be a non-empty string")
        for value, label in (
            (prompt_tokens, "prompt_tokens"),
            (max_new_tokens, "max_new_tokens"),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise RuntimeContractError(f"{label} must be an integer >= 1")
        if (
            isinstance(priority, bool)
            or not isinstance(priority, int)
            or not 0 <= priority < self.policy.priority_levels
        ):
            raise RuntimeContractError("priority is outside scheduler policy")
        if request_id in self._entries:
            raise RuntimeContractError(f"request_id is already scheduled: {request_id}")
        if len(self._entries) >= self.policy.capacity + self.policy.max_queue_size:
            raise SchedulerAdmissionError("scheduler queue is full")
        selected_now = time.monotonic_ns() if now_ns is None else now_ns
        if isinstance(selected_now, bool) or not isinstance(selected_now, int):
            raise RuntimeContractError("now_ns must be an integer")
        deadline = (
            None
            if self.policy.request_timeout_ms == 0
            else selected_now + self.policy.request_timeout_ms * 1_000_000
        )
        entry = _Entry(
            request_id=request_id,
            priority=priority,
            prompt_tokens_remaining=prompt_tokens,
            generated_tokens=0,
            max_new_tokens=max_new_tokens,
            enqueued_ns=selected_now,
            deadline_ns=deadline,
            sequence=self._sequence,
        )
        self._sequence += 1
        self._entries[request_id] = entry
        self._queued.add(request_id)
        self._submitted += 1
        self._max_queue_depth = max(self._max_queue_depth, len(self._queued))

    def cancel(self, request_id: str) -> bool:
        entry = self._entries.get(request_id)
        if entry is None:
            return False
        entry.cancelled = True
        return True

    def poll_terminal(
        self,
        request_id: str,
        *,
        now_ns: int | None = None,
    ) -> ScheduleAction | None:
        """Remove and return a cancellation/timeout action when one is due."""
        entry = self._entries.get(request_id)
        if entry is None:
            return None
        selected_now = time.monotonic_ns() if now_ns is None else now_ns
        if isinstance(selected_now, bool) or not isinstance(selected_now, int):
            raise RuntimeContractError("now_ns must be an integer")
        reason = None
        if entry.cancelled:
            reason = TerminalReason.CANCELLED
        elif entry.deadline_ns is not None and selected_now >= entry.deadline_ns:
            reason = TerminalReason.TIMEOUT
        if reason is None:
            return None
        self._remove(request_id)
        self._record_terminal(reason)
        return ScheduleAction(
            request_id,
            WorkKind.TERMINATE,
            terminal_reason=reason,
        )

    def credit_prefill(self, request_id: str, token_count: int) -> None:
        """Credit prefix-cache tokens before the request first executes."""
        if (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 0
        ):
            raise RuntimeContractError("token_count must be an integer >= 0")
        entry = self._require(request_id)
        if token_count > entry.prompt_tokens_remaining:
            raise RuntimeContractError("prefix credit exceeds remaining prompt tokens")
        entry.prompt_tokens_remaining -= token_count

    def finish(
        self,
        request_id: str,
        reason: TerminalReason = TerminalReason.FINISHED,
    ) -> ScheduleAction | None:
        if not isinstance(reason, TerminalReason):
            raise TypeError("reason must be a TerminalReason")
        entry = self._remove(request_id)
        if entry is None:
            return None
        self._record_terminal(reason)
        return ScheduleAction(
            request_id=request_id,
            kind=WorkKind.TERMINATE,
            terminal_reason=reason,
        )

    def record_output(
        self,
        request_id: str,
        token_count: int = 1,
        *,
        now_ns: int | None = None,
    ) -> bool:
        if (
            isinstance(token_count, bool)
            or not isinstance(token_count, int)
            or token_count < 1
        ):
            raise RuntimeContractError("token_count must be an integer >= 1")
        entry = self._require(request_id)
        selected_now = time.monotonic_ns() if now_ns is None else now_ns
        if isinstance(selected_now, bool) or not isinstance(selected_now, int):
            raise RuntimeContractError("now_ns must be an integer")
        if entry.first_output_ns is None:
            entry.first_output_ns = selected_now
            ttft_ms = max(0, selected_now - entry.enqueued_ns) / 1_000_000
            self._max_ttft_ms = max(self._max_ttft_ms, ttft_ms)
        entry.generated_tokens += token_count
        return entry.generated_tokens >= entry.max_new_tokens

    def cycle(self, *, now_ns: int | None = None) -> tuple[ScheduleAction, ...]:
        selected_now = time.monotonic_ns() if now_ns is None else now_ns
        if isinstance(selected_now, bool) or not isinstance(selected_now, int):
            raise RuntimeContractError("now_ns must be an integer")
        actions: list[ScheduleAction] = []
        for request_id in tuple(self._entries):
            action = self.poll_terminal(request_id, now_ns=selected_now)
            if action is not None:
                actions.append(action)

        self._preempt(actions, selected_now)
        self._admit(selected_now)
        prefill_budget = self.policy.prefill_token_budget
        decode_budget = self.policy.decode_token_budget
        candidates = sorted(
            (self._entries[request_id] for request_id in self._active),
            key=lambda entry: self._rank(entry, selected_now),
        )
        for entry in candidates:
            if entry.prompt_tokens_remaining:
                if prefill_budget < 1:
                    continue
                chunk = min(
                    entry.prompt_tokens_remaining,
                    self.policy.max_prefill_chunk_tokens,
                    prefill_budget,
                )
                entry.prompt_tokens_remaining -= chunk
                prefill_budget -= chunk
                entry.phase = (
                    "decode" if entry.prompt_tokens_remaining == 0 else "prefill"
                )
                action = ScheduleAction(entry.request_id, WorkKind.PREFILL, chunk)
            else:
                if decode_budget < 1:
                    continue
                decode_budget -= 1
                action = ScheduleAction(entry.request_id, WorkKind.DECODE, 1)
            entry.last_scheduled = self._cycle
            actions.append(action)
        self._cycle += 1
        return tuple(actions)

    def snapshot(self) -> tuple[ScheduledRequestView, ...]:
        return tuple(
            ScheduledRequestView(
                request_id=entry.request_id,
                phase=entry.phase,
                priority=entry.priority,
                prompt_tokens_remaining=entry.prompt_tokens_remaining,
                generated_tokens=entry.generated_tokens,
                max_new_tokens=entry.max_new_tokens,
                enqueued_ns=entry.enqueued_ns,
                deadline_ns=entry.deadline_ns,
            )
            for entry in sorted(self._entries.values(), key=lambda item: item.sequence)
        )

    def _effective_priority(self, entry: _Entry, now_ns: int) -> int:
        if self.policy.priority_aging_ms == 0:
            return entry.priority
        age_ms = max(0, now_ns - entry.enqueued_ns) // 1_000_000
        promotions = age_ms // self.policy.priority_aging_ms
        return max(0, entry.priority - promotions)

    def _rank(self, entry: _Entry, now_ns: int) -> tuple[int, int, int]:
        return (
            self._effective_priority(entry, now_ns),
            entry.last_scheduled,
            entry.sequence,
        )

    def _admit(self, now_ns: int) -> None:
        while self._queued and len(self._active) < self.policy.capacity:
            request_id = min(
                self._queued,
                key=lambda item: self._rank(self._entries[item], now_ns),
            )
            self._queued.remove(request_id)
            self._active.add(request_id)
            entry = self._entries[request_id]
            entry.phase = "prefill"
            queue_wait_ms = max(0, now_ns - entry.enqueued_ns) / 1_000_000
            self._max_queue_wait_ms = max(
                self._max_queue_wait_ms,
                queue_wait_ms,
            )
            self._max_active_requests = max(
                self._max_active_requests,
                len(self._active),
            )

    def _preempt(self, actions: list[ScheduleAction], now_ns: int) -> None:
        if not self.policy.preempt_lower_priority:
            return
        while self._queued and len(self._active) >= self.policy.capacity:
            queued = min(
                (self._entries[item] for item in self._queued),
                key=lambda entry: self._rank(entry, now_ns),
            )
            active = max(
                (self._entries[item] for item in self._active),
                key=lambda entry: (
                    self._effective_priority(entry, now_ns),
                    entry.last_scheduled,
                    entry.sequence,
                ),
            )
            if self._effective_priority(queued, now_ns) >= self._effective_priority(
                active, now_ns
            ):
                return
            self._remove(active.request_id)
            self._record_terminal(TerminalReason.PREEMPTED)
            actions.append(
                ScheduleAction(
                    active.request_id,
                    WorkKind.TERMINATE,
                    terminal_reason=TerminalReason.PREEMPTED,
                )
            )

    def _require(self, request_id: str) -> _Entry:
        try:
            return self._entries[request_id]
        except KeyError as exc:
            raise RuntimeContractError(
                f"request is not scheduled: {request_id}"
            ) from exc

    def _remove(self, request_id: str) -> _Entry | None:
        entry = self._entries.pop(request_id, None)
        self._queued.discard(request_id)
        self._active.discard(request_id)
        return entry

    def _record_terminal(self, reason: TerminalReason) -> None:
        self._completed += 1
        if reason is TerminalReason.CANCELLED:
            self._cancelled += 1
        elif reason is TerminalReason.TIMEOUT:
            self._timed_out += 1
        elif reason is TerminalReason.PREEMPTED:
            self._preempted += 1
        elif reason is TerminalReason.FAILED:
            self._failed += 1


__all__ = [
    "ScheduleAction",
    "ScheduledRequestView",
    "SchedulerAdmissionError",
    "SchedulerMetrics",
    "SchedulerPolicy",
    "SchedulerSLA",
    "SchedulerSLAReport",
    "TerminalReason",
    "UnifiedScheduler",
    "WorkKind",
    "evaluate_scheduler_sla",
    "scheduler_sla_from_execution_plan",
]
