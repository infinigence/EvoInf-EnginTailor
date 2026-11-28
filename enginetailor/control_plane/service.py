"""Operator-owned service loop for Catalog deployment convergence."""

from __future__ import annotations

import json
import math
import random
import threading
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .deployment import (
    DeploymentControlError,
    DeploymentControllerLifecycle,
    ReclamationOutcome,
)
from .supervisor import CatalogDeploymentSupervisor, DeploymentSupervisorState


class DeploymentServiceLifecycle(str, Enum):
    CREATED = "created"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"


@dataclass(frozen=True)
class DeploymentServiceConfig:
    """Bounded polling and retry policy owned by platform operators."""

    poll_interval_ms: int = 1_000
    initial_backoff_ms: int = 250
    max_backoff_ms: int = 30_000
    jitter_ratio: float = 0.2

    def __post_init__(self) -> None:
        for name in ("poll_interval_ms", "initial_backoff_ms", "max_backoff_ms"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise DeploymentControlError(f"{name} must be an integer >= 1")
        if self.initial_backoff_ms > self.max_backoff_ms:
            raise DeploymentControlError(
                "initial_backoff_ms cannot exceed max_backoff_ms"
            )
        if (
            isinstance(self.jitter_ratio, bool)
            or not isinstance(self.jitter_ratio, (int, float))
            or not math.isfinite(float(self.jitter_ratio))
            or not 0 <= self.jitter_ratio <= 1
        ):
            raise DeploymentControlError("jitter_ratio must be finite and in [0, 1]")

    def retry_delay_ms(self, consecutive_failures: int, sample: float) -> int:
        if (
            isinstance(consecutive_failures, bool)
            or not isinstance(consecutive_failures, int)
            or consecutive_failures < 1
        ):
            raise DeploymentControlError("consecutive_failures must be an integer >= 1")
        if (
            isinstance(sample, bool)
            or not isinstance(sample, (int, float))
            or not math.isfinite(float(sample))
            or not 0 <= sample <= 1
        ):
            raise DeploymentControlError("jitter sample must be finite and in [0, 1]")
        exponent = min(consecutive_failures - 1, 62)
        base = min(self.max_backoff_ms, self.initial_backoff_ms * (1 << exponent))
        spread = self.jitter_ratio * base
        jittered = base - spread + (2 * spread * float(sample))
        return min(self.max_backoff_ms, max(1, round(jittered)))

    def to_dict(self) -> dict[str, int | float]:
        return {
            "poll_interval_ms": self.poll_interval_ms,
            "initial_backoff_ms": self.initial_backoff_ms,
            "max_backoff_ms": self.max_backoff_ms,
            "jitter_ratio": self.jitter_ratio,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> DeploymentServiceConfig:
        if not isinstance(value, Mapping) or set(value) != {
            "poll_interval_ms",
            "initial_backoff_ms",
            "max_backoff_ms",
            "jitter_ratio",
        }:
            raise DeploymentControlError("deployment service config has invalid schema")
        return cls(
            poll_interval_ms=value["poll_interval_ms"],  # type: ignore[arg-type]
            initial_backoff_ms=value["initial_backoff_ms"],  # type: ignore[arg-type]
            max_backoff_ms=value["max_backoff_ms"],  # type: ignore[arg-type]
            jitter_ratio=value["jitter_ratio"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class DeploymentServiceStatus:
    """Sanitized service-loop and convergence status."""

    lifecycle: DeploymentServiceLifecycle
    cycles: int
    successful_cycles: int
    consecutive_failures: int
    next_delay_ms: int
    last_error_type: str | None
    supervisor: DeploymentSupervisorState

    def __post_init__(self) -> None:
        if not isinstance(self.lifecycle, DeploymentServiceLifecycle):
            raise DeploymentControlError("service lifecycle is invalid")
        for name in (
            "cycles",
            "successful_cycles",
            "consecutive_failures",
            "next_delay_ms",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DeploymentControlError(f"{name} must be an integer >= 0")
        if self.successful_cycles > self.cycles:
            raise DeploymentControlError("successful_cycles cannot exceed cycles")
        if self.last_error_type is not None and (
            not isinstance(self.last_error_type, str)
            or not self.last_error_type.strip()
        ):
            raise DeploymentControlError(
                "last_error_type must be None or a non-empty string"
            )
        if not isinstance(self.supervisor, DeploymentSupervisorState):
            raise DeploymentControlError("supervisor state is invalid")

    @property
    def live(self) -> bool:
        return self.lifecycle in {
            DeploymentServiceLifecycle.RUNNING,
            DeploymentServiceLifecycle.STOPPING,
        }

    @property
    def ready(self) -> bool:
        return (
            self.lifecycle is DeploymentServiceLifecycle.RUNNING
            and self.last_error_type is None
            and self.supervisor.in_sync
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "lifecycle": self.lifecycle.value,
            "live": self.live,
            "ready": self.ready,
            "cycles": self.cycles,
            "successful_cycles": self.successful_cycles,
            "consecutive_failures": self.consecutive_failures,
            "next_delay_ms": self.next_delay_ms,
            "last_error_type": self.last_error_type,
            "supervisor": self.supervisor.to_dict(),
        }

    def to_prometheus(self) -> str:
        lines = [
            "# TYPE enginetailor_deployment_service_info gauge",
            (f'enginetailor_deployment_service_info{{lifecycle="{self.lifecycle.value}"}} 1'),
            "# TYPE enginetailor_deployment_service_live gauge",
            f"enginetailor_deployment_service_live {int(self.live)}",
            "# TYPE enginetailor_deployment_service_ready gauge",
            f"enginetailor_deployment_service_ready {int(self.ready)}",
            "# TYPE enginetailor_deployment_service_cycles_total counter",
            f"enginetailor_deployment_service_cycles_total {self.cycles}",
            "# TYPE enginetailor_deployment_service_successful_cycles_total counter",
            (
                "enginetailor_deployment_service_successful_cycles_total "
                f"{self.successful_cycles}"
            ),
            "# TYPE enginetailor_deployment_service_consecutive_failures gauge",
            (
                "enginetailor_deployment_service_consecutive_failures "
                f"{self.consecutive_failures}"
            ),
            "# TYPE enginetailor_deployment_service_next_delay_milliseconds gauge",
            (f"enginetailor_deployment_service_next_delay_milliseconds {self.next_delay_ms}"),
        ]
        if self.supervisor.observed_revision is not None:
            lines.extend(
                (
                    "# TYPE enginetailor_deployment_observed_revision gauge",
                    (
                        "enginetailor_deployment_observed_revision "
                        f"{self.supervisor.observed_revision}"
                    ),
                )
            )
        if self.supervisor.applied_revision is not None:
            lines.extend(
                (
                    "# TYPE enginetailor_deployment_applied_revision gauge",
                    (
                        "enginetailor_deployment_applied_revision "
                        f"{self.supervisor.applied_revision}"
                    ),
                )
            )
        if self.supervisor.observed_policy_revision is not None:
            lines.extend(
                (
                    "# TYPE enginetailor_deployment_observed_policy_revision gauge",
                    (
                        "enginetailor_deployment_observed_policy_revision "
                        f"{self.supervisor.observed_policy_revision}"
                    ),
                )
            )
        if self.supervisor.applied_policy_revision is not None:
            lines.extend(
                (
                    "# TYPE enginetailor_deployment_applied_policy_revision gauge",
                    (
                        "enginetailor_deployment_applied_policy_revision "
                        f"{self.supervisor.applied_policy_revision}"
                    ),
                )
            )
        return "\n".join(lines) + "\n"


class CatalogDeploymentService:
    """Poll one supervisor with bounded retry and coordinated shutdown."""

    def __init__(
        self,
        *,
        supervisor: CatalogDeploymentSupervisor,
        config: DeploymentServiceConfig | None = None,
        random_sample: Callable[[], float] = random.random,
        waiter: Callable[[threading.Event, float], bool] | None = None,
    ) -> None:
        if not isinstance(supervisor, CatalogDeploymentSupervisor):
            raise TypeError("supervisor must be a CatalogDeploymentSupervisor")
        if config is not None and not isinstance(config, DeploymentServiceConfig):
            raise TypeError("config must be a DeploymentServiceConfig")
        if not callable(random_sample):
            raise TypeError("random_sample must be callable")
        if waiter is not None and not callable(waiter):
            raise TypeError("waiter must be callable")
        self._supervisor = supervisor
        self._config = config or DeploymentServiceConfig()
        self._random_sample = random_sample
        self._waiter = waiter or self._wait
        self._stop = threading.Event()
        self._lock = threading.RLock()
        self._shutdown_lock = threading.Lock()
        self._lifecycle = DeploymentServiceLifecycle.CREATED
        self._cycles = 0
        self._successful_cycles = 0
        self._consecutive_failures = 0
        self._next_delay_ms = 0
        self._last_error_type: str | None = None
        self._shutdown_outcome: ReclamationOutcome | None = None

    @staticmethod
    def _wait(stop: threading.Event, timeout_seconds: float) -> bool:
        return stop.wait(timeout_seconds)

    def run(self) -> ReclamationOutcome:
        """Run until stopped; operational failures retry with bounded backoff."""
        with self._lock:
            if self._lifecycle is not DeploymentServiceLifecycle.CREATED:
                raise DeploymentControlError("deployment service can only run once")
            self._lifecycle = DeploymentServiceLifecycle.RUNNING

        try:
            while not self._stop.is_set():
                delay_ms = self._cycle()
                if self._waiter(self._stop, delay_ms / 1_000):
                    break
        except BaseException:
            self.request_stop()
            self.shutdown()
            raise
        return self.shutdown()

    def _cycle(self) -> int:
        with self._lock:
            self._cycles += 1
        try:
            self._supervisor.step()
        except Exception as exc:
            sample = self._random_sample()
            with self._lock:
                self._consecutive_failures += 1
                self._last_error_type = type(exc).__name__
                self._next_delay_ms = self._config.retry_delay_ms(
                    self._consecutive_failures,
                    sample,
                )
                delay_ms = self._next_delay_ms
            if (
                self._supervisor.state().controller_lifecycle
                is not DeploymentControllerLifecycle.OPEN
            ):
                raise DeploymentControlError(
                    "deployment controller left the open lifecycle"
                ) from exc
            return delay_ms

        with self._lock:
            self._successful_cycles += 1
            self._consecutive_failures = 0
            self._last_error_type = None
            self._next_delay_ms = self._config.poll_interval_ms
            return self._next_delay_ms

    def request_stop(self) -> None:
        """Wake the loop and stop accepting readiness immediately."""
        self._stop.set()
        with self._lock:
            if self._lifecycle is DeploymentServiceLifecycle.RUNNING:
                self._lifecycle = DeploymentServiceLifecycle.STOPPING

    def shutdown(self) -> ReclamationOutcome:
        """Stop polling, drain Controller residents, and close the Host."""
        self.request_stop()
        with self._shutdown_lock:
            with self._lock:
                if self._lifecycle is DeploymentServiceLifecycle.STOPPED:
                    assert self._shutdown_outcome is not None
                    return self._shutdown_outcome
                self._lifecycle = DeploymentServiceLifecycle.STOPPING
                self._next_delay_ms = 0
            try:
                outcome = self._supervisor.shutdown()
            except Exception as exc:
                with self._lock:
                    self._last_error_type = type(exc).__name__
                raise
            with self._lock:
                self._shutdown_outcome = outcome
                self._lifecycle = DeploymentServiceLifecycle.STOPPED
                self._last_error_type = None
                return outcome

    def status(self) -> DeploymentServiceStatus:
        supervisor = self._supervisor.state()
        with self._lock:
            return DeploymentServiceStatus(
                lifecycle=self._lifecycle,
                cycles=self._cycles,
                successful_cycles=self._successful_cycles,
                consecutive_failures=self._consecutive_failures,
                next_delay_ms=self._next_delay_ms,
                last_error_type=self._last_error_type,
                supervisor=supervisor,
            )


class DeploymentServiceAsgiApplication:
    """Read-only dependency-free health and metrics surface."""

    def __init__(
        self,
        service: CatalogDeploymentService,
        *,
        controller_metrics: Callable[[], str] | None = None,
        runtime_metrics: Callable[[], str] | None = None,
        operations_status: Callable[[], Mapping[str, Any]] | None = None,
    ) -> None:
        if not isinstance(service, CatalogDeploymentService):
            raise TypeError("service must be a CatalogDeploymentService")
        for name, provider in (
            ("controller_metrics", controller_metrics),
            ("runtime_metrics", runtime_metrics),
            ("operations_status", operations_status),
        ):
            if provider is not None and not callable(provider):
                raise TypeError(f"{name} must be callable or None")
        self._service = service
        self._controller_metrics = controller_metrics
        self._runtime_metrics = runtime_metrics
        self._operations_status = operations_status

    async def __call__(
        self,
        scope: Mapping[str, Any],
        receive: Callable[[], Awaitable[Mapping[str, Any]]],
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
    ) -> None:
        del receive
        if scope.get("type") != "http":
            raise RuntimeError("DeploymentServiceAsgiApplication only supports HTTP")
        method = scope.get("method")
        path = scope.get("path")
        if method != "GET":
            await self._respond(
                send,
                405,
                b'{"error":"method not allowed"}\n',
                b"application/json",
                ((b"allow", b"GET"),),
            )
            return
        status = self._service.status()
        if path == "/live":
            await self._json_status(send, 200 if status.live else 503, status)
            return
        if path in {"/ready", "/health"}:
            await self._json_status(send, 200 if status.ready else 503, status)
            return
        if path == "/metrics":
            metrics = status.to_prometheus()
            for name, provider in (
                ("controller_metrics", self._controller_metrics),
                ("runtime_metrics", self._runtime_metrics),
            ):
                if provider is None:
                    continue
                additional = provider()
                if not isinstance(additional, str):
                    raise DeploymentControlError(
                        f"{name} must return Prometheus text"
                    )
                metrics += additional
            await self._respond(
                send,
                200,
                metrics.encode(),
                b"text/plain; version=0.0.4; charset=utf-8",
            )
            return
        if path == "/v1/operations" and self._operations_status is not None:
            operations = self._operations_status()
            if not isinstance(operations, Mapping):
                raise DeploymentControlError(
                    "operations_status must return a mapping"
                )
            try:
                body = (
                    json.dumps(
                        operations,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                ).encode()
            except (TypeError, ValueError) as exc:
                raise DeploymentControlError(
                    "operations_status must return canonical JSON data"
                ) from exc
            await self._respond(send, 200, body, b"application/json")
            return
        await self._respond(
            send,
            404,
            b'{"error":"not found"}\n',
            b"application/json",
        )

    @classmethod
    async def _json_status(
        cls,
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
        response_status: int,
        status: DeploymentServiceStatus,
    ) -> None:
        body = (
            json.dumps(status.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()
        await cls._respond(send, response_status, body, b"application/json")

    @staticmethod
    async def _respond(
        send: Callable[[Mapping[str, Any]], Awaitable[None]],
        status: int,
        body: bytes,
        content_type: bytes,
        extra_headers: tuple[tuple[bytes, bytes], ...] = (),
    ) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", content_type),
                    (b"cache-control", b"no-store"),
                    (b"x-content-type-options", b"nosniff"),
                    *extra_headers,
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = [
    "CatalogDeploymentService",
    "DeploymentServiceAsgiApplication",
    "DeploymentServiceConfig",
    "DeploymentServiceLifecycle",
    "DeploymentServiceStatus",
]
