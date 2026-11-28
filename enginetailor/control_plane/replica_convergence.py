"""Polling convergence from durable membership intent into a live ReplicaSet."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from .deployment import DeploymentControlError
from .replica_authority import ReplicaMembershipStorage
from .replica_set import ReplicaSetRequestGateway


def _error_type(exc: Exception) -> str:
    name = type(exc).__name__[:128]
    sanitized = "".join(
        character if character.isascii() and character.isalnum() else "_"
        for character in name
    )
    return sanitized or "Exception"


@dataclass(frozen=True)
class ReplicaConvergenceStatus:
    observed_revision: int
    applied_revision: int
    attempts: int
    failures: int
    last_error_type: str | None

    def __post_init__(self) -> None:
        for name in ("observed_revision", "applied_revision", "attempts", "failures"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DeploymentControlError(f"replica convergence {name} is invalid")
        if self.applied_revision > self.observed_revision:
            raise DeploymentControlError(
                "applied replica revision cannot exceed observed revision"
            )
        if self.last_error_type is not None and (
            not isinstance(self.last_error_type, str) or not self.last_error_type
        ):
            raise DeploymentControlError("replica convergence error type is invalid")

    @property
    def converged(self) -> bool:
        return (
            self.applied_revision == self.observed_revision
            and self.last_error_type is None
        )

    @property
    def lag(self) -> int:
        return self.observed_revision - self.applied_revision

    def to_dict(self) -> dict[str, object]:
        return {
            "observed_revision": self.observed_revision,
            "applied_revision": self.applied_revision,
            "lag": self.lag,
            "attempts": self.attempts,
            "failures": self.failures,
            "last_error_type": self.last_error_type,
            "converged": self.converged,
        }


class ReplicaMembershipConverger:
    """Apply immutable authority history without disrupting serving on failure."""

    def __init__(
        self,
        storage: ReplicaMembershipStorage,
        resolver,
        *,
        max_affinity_entries: int = 65_536,
    ) -> None:
        if not isinstance(storage, ReplicaMembershipStorage):
            raise TypeError("storage must implement ReplicaMembershipStorage")
        if not callable(resolver):
            raise TypeError("resolver must be callable")
        initial = storage.load()
        membership = initial.materialize(resolver)
        self.gateway = ReplicaSetRequestGateway(
            membership,
            max_affinity_entries=max_affinity_entries,
        )
        self._storage = storage
        self._resolver = resolver
        self._step_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._observed_revision = initial.revision
        self._applied_revision = initial.revision
        self._attempts = 0
        self._failures = 0
        self._last_error_type: str | None = None

    def step(self) -> ReplicaConvergenceStatus:
        """Poll once and apply every missing immutable revision in order."""
        with self._step_lock:
            with self._state_lock:
                self._attempts += 1
                applied = self._applied_revision
            try:
                desired = self._storage.load()
                if desired.revision < applied:
                    raise DeploymentControlError(
                        "replica membership authority revision regressed"
                    )
                with self._state_lock:
                    self._observed_revision = desired.revision
                for revision in range(applied + 1, desired.revision + 1):
                    snapshot = (
                        desired
                        if revision == desired.revision
                        else self._storage.load_revision(revision)
                    )
                    membership = snapshot.materialize(self._resolver)
                    self.gateway.publish_membership(
                        membership,
                        expected_revision=applied,
                    )
                    applied = revision
                    with self._state_lock:
                        self._applied_revision = applied
                with self._state_lock:
                    self._last_error_type = None
            except Exception as exc:  # noqa: BLE001 - polling keeps serving old state
                with self._state_lock:
                    self._failures += 1
                    self._last_error_type = _error_type(exc)
            return self.status()

    def status(self) -> ReplicaConvergenceStatus:
        with self._state_lock:
            return ReplicaConvergenceStatus(
                observed_revision=self._observed_revision,
                applied_revision=self._applied_revision,
                attempts=self._attempts,
                failures=self._failures,
                last_error_type=self._last_error_type,
            )

    def render_metrics(self) -> str:
        state = self.status()
        lines = [
            "# TYPE enginetailor_replica_membership_observed_revision gauge",
            (
                "enginetailor_replica_membership_observed_revision "
                f"{state.observed_revision}"
            ),
            "# TYPE enginetailor_replica_membership_applied_revision gauge",
            f"enginetailor_replica_membership_applied_revision {state.applied_revision}",
            "# TYPE enginetailor_replica_membership_convergence_attempts_total counter",
            f"enginetailor_replica_membership_convergence_attempts_total {state.attempts}",
            "# TYPE enginetailor_replica_membership_convergence_failures_total counter",
            f"enginetailor_replica_membership_convergence_failures_total {state.failures}",
            "# TYPE enginetailor_replica_membership_converged gauge",
            f"enginetailor_replica_membership_converged {int(state.converged)}",
            "# TYPE enginetailor_replica_membership_convergence_lag gauge",
            f"enginetailor_replica_membership_convergence_lag {state.lag}",
        ]
        if state.last_error_type is not None:
            lines.extend(
                (
                    "# TYPE enginetailor_replica_membership_convergence_error gauge",
                    (
                        "enginetailor_replica_membership_convergence_error{error_type=\""
                        + state.last_error_type
                        + "\"} 1"
                    ),
                )
            )
        return "\n".join(lines) + "\n" + self.gateway.render_metrics()


__all__ = ["ReplicaConvergenceStatus", "ReplicaMembershipConverger"]
