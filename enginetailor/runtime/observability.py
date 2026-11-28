"""Transport-neutral health, metrics, and request-trace contracts."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from .contracts import EngineIdentity, RuntimeContractError
from .requests import FinishReason
from .scheduler import SchedulerMetrics


class TracePhase(str, Enum):
    ADMITTED = "admitted"
    ACCEPTED = "accepted"
    OUTPUT = "output"
    TERMINAL = "terminal"
    CANCEL_REQUESTED = "cancel_requested"
    ABANDONED = "abandoned"
    ERROR = "error"


@dataclass(frozen=True)
class RequestTraceEvent:
    """One request lifecycle event suitable for an OpenTelemetry adapter."""

    capsule_id: str
    request_id: str
    phase: TracePhase
    timestamp_ns: int
    trace_id: str | None = None
    output_index: int | None = None
    finish_reason: FinishReason | None = None
    error_type: str | None = None
    generation: str = "default"

    def __post_init__(self) -> None:
        for name in ("capsule_id", "request_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise RuntimeContractError(f"trace {name} must be non-empty")
        if not isinstance(self.generation, str) or not self.generation:
            raise RuntimeContractError("trace generation must be non-empty")
        if not isinstance(self.phase, TracePhase):
            raise RuntimeContractError("trace phase is invalid")
        if (
            isinstance(self.timestamp_ns, bool)
            or not isinstance(self.timestamp_ns, int)
            or self.timestamp_ns < 0
        ):
            raise RuntimeContractError("trace timestamp_ns must be an integer >= 0")
        for name in ("trace_id", "error_type"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise RuntimeContractError(f"trace {name} must be non-empty")
        if self.output_index is not None and (
            isinstance(self.output_index, bool)
            or not isinstance(self.output_index, int)
            or self.output_index < 0
        ):
            raise RuntimeContractError("trace output_index must be an integer >= 0")
        if self.finish_reason is not None and not isinstance(
            self.finish_reason, FinishReason
        ):
            raise RuntimeContractError("trace finish_reason is invalid")
        if self.phase in {TracePhase.OUTPUT, TracePhase.TERMINAL}:
            if self.output_index is None:
                raise RuntimeContractError("output trace events require output_index")
        elif self.output_index is not None or self.finish_reason is not None:
            raise RuntimeContractError(
                "non-output trace events cannot carry output fields"
            )
        if self.phase is TracePhase.TERMINAL and self.finish_reason is None:
            raise RuntimeContractError("terminal trace events require finish_reason")
        if self.phase is TracePhase.OUTPUT and self.finish_reason is not None:
            raise RuntimeContractError("non-terminal output cannot carry finish_reason")
        if self.phase is TracePhase.ERROR:
            if self.error_type is None:
                raise RuntimeContractError("error trace events require error_type")
        elif self.error_type is not None:
            raise RuntimeContractError("only error trace events can carry error_type")


@runtime_checkable
class TraceSink(Protocol):
    def __call__(self, event: RequestTraceEvent) -> None: ...


class InMemoryTraceSink:
    """Bounded thread-safe journal for diagnostics and exporter polling."""

    def __init__(self, capacity: int = 4096) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise RuntimeContractError("trace capacity must be an integer >= 1")
        self._events: deque[RequestTraceEvent] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def __call__(self, event: RequestTraceEvent) -> None:
        if not isinstance(event, RequestTraceEvent):
            raise TypeError("event must be a RequestTraceEvent")
        with self._lock:
            self._events.append(event)

    def snapshot(self, trace_id: str | None = None) -> tuple[RequestTraceEvent, ...]:
        if trace_id is not None and (not isinstance(trace_id, str) or not trace_id):
            raise RuntimeContractError("trace_id must be non-empty")
        with self._lock:
            events = tuple(self._events)
        if trace_id is None:
            return events
        return tuple(event for event in events if event.trace_id == trace_id)


@dataclass(frozen=True)
class EngineHealthSnapshot:
    identity: EngineIdentity
    lifecycle: str
    live: bool
    ready: bool
    active_requests: int
    scheduler_metrics: SchedulerMetrics | None = None
    generation: str = "default"

    @property
    def accepting_requests(self) -> bool:
        return self.ready


@dataclass(frozen=True)
class EngineServiceSnapshot:
    identity: EngineIdentity
    lifecycle: str
    live: bool
    ready: bool
    accepting_requests: bool
    active_requests: int
    scheduler_metrics: SchedulerMetrics | None
    observed_at_ns: int
    generation: str = "default"

    def to_prometheus(self) -> str:
        health = EngineHealthSnapshot(
            identity=self.identity,
            lifecycle=self.lifecycle,
            live=self.live,
            ready=self.ready,
            active_requests=self.active_requests,
            scheduler_metrics=self.scheduler_metrics,
            generation=self.generation,
        )
        return render_prometheus(
            HostHealthSnapshot(live=self.live, engines=(health,), ready=self.ready)
        )


@dataclass(frozen=True)
class HostHealthSnapshot:
    live: bool
    engines: tuple[EngineHealthSnapshot, ...]
    ready: bool | None = None

    def __post_init__(self) -> None:
        observed_ready = self.live and any(engine.ready for engine in self.engines)
        if self.ready is None:
            object.__setattr__(self, "ready", observed_ready)
        elif self.ready != observed_ready:
            raise RuntimeContractError("host readiness must match loaded engines")

    @property
    def active_requests(self) -> int:
        return sum(engine.active_requests for engine in self.engines)


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _number(value: float) -> str:
    numeric = float(value)
    if not math.isfinite(numeric):
        raise RuntimeContractError("Prometheus metrics must be finite")
    return str(value)


def render_prometheus(snapshot: HostHealthSnapshot) -> str:
    """Render stable Prometheus text without coupling health to HTTP."""
    if not isinstance(snapshot, HostHealthSnapshot):
        raise TypeError("snapshot must be a HostHealthSnapshot")
    lines = [
        f"enginetailor_host_live {int(snapshot.live)}",
        f"enginetailor_host_ready {int(snapshot.ready)}",
        f"enginetailor_host_active_requests {snapshot.active_requests}",
    ]
    for engine in snapshot.engines:
        labels = (
            f'capsule_id="{_label(engine.identity.capsule_id)}",'
            f'generation="{_label(engine.generation)}",'
            f'model="{_label(engine.identity.model)}"'
        )
        lines.extend(
            (
                f"enginetailor_runtime_live{{{labels}}} {int(engine.live)}",
                f"enginetailor_runtime_ready{{{labels}}} {int(engine.ready)}",
                (f"enginetailor_runtime_active_requests{{{labels}}} {engine.active_requests}"),
            )
        )
        metrics = engine.scheduler_metrics
        if metrics is None:
            continue
        for name in (
            "submitted",
            "completed",
            "cancelled",
            "timed_out",
            "preempted",
            "failed",
            "max_queue_depth",
            "max_active_requests",
            "max_queue_wait_ms",
            "max_ttft_ms",
            "max_itl_ms",
            "generation_tps",
            "max_kv_cache_utilization",
            "request_tps",
            "max_accelerator_memory_bytes",
        ):
            value = getattr(metrics, name)
            if value is not None:
                lines.append(f"enginetailor_scheduler_{name}{{{labels}}} {_number(value)}")
        lines.append(
            f"enginetailor_scheduler_timeout_rate{{{labels}}} {_number(metrics.timeout_rate)}"
        )
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class RuntimeTraceEvent:
    sequence: int
    request_id: str
    phase: TracePhase
    timestamp_ns: int
    trace_id: str | None = None


class TraceBuffer:
    def __init__(self, capacity: int = 4096) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise RuntimeContractError("trace capacity must be an integer >= 1")
        self._events: deque[RuntimeTraceEvent] = deque(maxlen=capacity)
        self._sequence = 0
        self._lock = threading.Lock()

    def record(
        self,
        *,
        request_id: str,
        phase: TracePhase,
        trace_id: str | None = None,
        **_compatibility_fields: object,
    ) -> RuntimeTraceEvent:
        with self._lock:
            event = RuntimeTraceEvent(
                self._sequence,
                request_id,
                phase,
                time.monotonic_ns(),
                trace_id,
            )
            self._sequence += 1
            self._events.append(event)
            return event

    def snapshot(self, trace_id: str | None = None) -> tuple[RuntimeTraceEvent, ...]:
        with self._lock:
            events = tuple(self._events)
        if trace_id is None:
            return events
        return tuple(event for event in events if event.trace_id == trace_id)
