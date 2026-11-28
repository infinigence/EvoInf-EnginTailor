"""Host-owned replica membership and protocol-neutral request routing.

Replica selection is shared service infrastructure.  It composes already
published :class:`DeploymentRequestGateway` instances and never loads a
Capsule, reconciles Catalog state, accepts DeploymentPolicy, or retries work
after Engine admission has started.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any, Protocol, runtime_checkable

from ..runtime import GenerationRequest, OutputEvent, RuntimeContractError
from .deployment import DeploymentControlError


class ReplicaSetAdmissionError(DeploymentControlError):
    """No currently published replica can safely admit a request."""


class ReplicaLifecycle(str, Enum):
    ACTIVE = "active"
    DRAINING = "draining"


@runtime_checkable
class ReplicaGeneration(Protocol):
    """Pinned stream returned by a two-phase replica adapter."""

    route: Any
    request_id: str

    def __iter__(self) -> Iterator[OutputEvent]: ...

    def __next__(self) -> OutputEvent: ...

    def close(self) -> None: ...


@runtime_checkable
class ReplicaGateway(Protocol):
    """Two-phase local or remote adapter; resolve must not start Engine work."""

    def resolve(self, alias: str, routing_key: str) -> Any: ...

    def generate_routed(
        self,
        route: Any,
        request: GenerationRequest,
    ) -> ReplicaGeneration: ...

    def cancel(self, request_id: str) -> bool: ...


def _replica_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or len(value) > 128
        or any(
            character
            not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
            for character in value
        )
    ):
        raise DeploymentControlError(
            "replica_id must use 1..128 ASCII letters, digits, '.', '_', or '-'"
        )
    return value


@dataclass(frozen=True)
class ReplicaMember:
    """One local or remote Gateway adapter in an immutable membership view."""

    replica_id: str
    gateway: ReplicaGateway
    max_concurrent_requests: int

    def __post_init__(self) -> None:
        _replica_id(self.replica_id)
        if not isinstance(self.gateway, ReplicaGateway):
            raise TypeError("gateway must implement ReplicaGateway")
        if (
            isinstance(self.max_concurrent_requests, bool)
            or not isinstance(self.max_concurrent_requests, int)
            or self.max_concurrent_requests < 1
        ):
            raise DeploymentControlError(
                "max_concurrent_requests must be an integer >= 1"
            )


@dataclass(frozen=True)
class ReplicaMembership:
    """One operator-published, monotonically versioned replica set."""

    revision: int
    members: tuple[ReplicaMember, ...]

    def __post_init__(self) -> None:
        if (
            isinstance(self.revision, bool)
            or not isinstance(self.revision, int)
            or self.revision < 0
        ):
            raise DeploymentControlError("replica revision must be an integer >= 0")
        if (
            not isinstance(self.members, tuple)
            or any(not isinstance(item, ReplicaMember) for item in self.members)
        ):
            raise DeploymentControlError("replica membership must be a tuple")
        ids = tuple(item.replica_id for item in self.members)
        if ids != tuple(sorted(set(ids))):
            raise DeploymentControlError(
                "replica membership must be sorted and unique by replica_id"
            )


@dataclass(frozen=True)
class ReplicaMemberStatus:
    replica_id: str
    lifecycle: ReplicaLifecycle
    active_requests: int
    max_concurrent_requests: int
    resolution_failures: int
    circuit_open: bool | None = None
    consecutive_endpoint_failures: int | None = None

    def __post_init__(self) -> None:
        _replica_id(self.replica_id)
        if not isinstance(self.lifecycle, ReplicaLifecycle):
            raise DeploymentControlError("replica lifecycle is invalid")
        for name in (
            "active_requests",
            "max_concurrent_requests",
            "resolution_failures",
        ):
            value = getattr(self, name)
            minimum = 1 if name == "max_concurrent_requests" else 0
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise DeploymentControlError(f"replica {name} is invalid")
        if self.circuit_open is not None and not isinstance(self.circuit_open, bool):
            raise DeploymentControlError("replica circuit_open is invalid")
        if self.consecutive_endpoint_failures is not None and (
            isinstance(self.consecutive_endpoint_failures, bool)
            or not isinstance(self.consecutive_endpoint_failures, int)
            or self.consecutive_endpoint_failures < 0
        ):
            raise DeploymentControlError(
                "replica consecutive_endpoint_failures is invalid"
            )

    @property
    def saturated(self) -> bool:
        return self.active_requests >= self.max_concurrent_requests

    def to_dict(self) -> dict[str, object]:
        return {
            "replica_id": self.replica_id,
            "lifecycle": self.lifecycle.value,
            "active_requests": self.active_requests,
            "max_concurrent_requests": self.max_concurrent_requests,
            "resolution_failures": self.resolution_failures,
            "saturated": self.saturated,
            "circuit_open": self.circuit_open,
            "consecutive_endpoint_failures": self.consecutive_endpoint_failures,
        }


@dataclass(frozen=True)
class ReplicaSetStatus:
    membership_revision: int
    members: tuple[ReplicaMemberStatus, ...]
    active_requests: int
    affinity_entries: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.membership_revision, bool)
            or not isinstance(self.membership_revision, int)
            or self.membership_revision < 0
        ):
            raise DeploymentControlError("membership_revision is invalid")
        if not isinstance(self.members, tuple) or any(
            not isinstance(item, ReplicaMemberStatus) for item in self.members
        ):
            raise DeploymentControlError("replica status members are invalid")
        ids = tuple(item.replica_id for item in self.members)
        if ids != tuple(sorted(set(ids))):
            raise DeploymentControlError("replica status members must be unique")
        for name in ("active_requests", "affinity_entries"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DeploymentControlError(f"replica-set {name} is invalid")
        if sum(item.active_requests for item in self.members) > self.active_requests:
            raise DeploymentControlError(
                "member activity cannot exceed replica-set request ownership"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "membership_revision": self.membership_revision,
            "members": [item.to_dict() for item in self.members],
            "active_requests": self.active_requests,
            "affinity_entries": self.affinity_entries,
        }


@dataclass
class _ReplicaRequestOwner:
    member: ReplicaMember | None = None
    membership_revision: int | None = None
    stream: ReplicaRoutedGeneration | None = None
    cancel_requested: bool = False


class ReplicaRoutedGeneration(Iterator[OutputEvent]):
    """One generation pinned to its admitted replica and Engine binding."""

    def __init__(
        self,
        *,
        replica_set: ReplicaSetRequestGateway,
        replica_id: str,
        membership_revision: int,
        stream: ReplicaGeneration,
    ) -> None:
        self.replica_id = replica_id
        self.membership_revision = membership_revision
        self.route = stream.route
        self.request_id = stream.request_id
        self._replica_set = replica_set
        self._stream = stream
        self._closed = False
        self._next_index = 0
        self._lock = threading.Lock()

    def __iter__(self) -> ReplicaRoutedGeneration:
        return self

    def __next__(self) -> OutputEvent:
        with self._lock:
            if self._closed:
                raise StopIteration
        try:
            event = next(self._stream)
        except StopIteration:
            self._finish(close_underlying=False)
            raise
        except BaseException:
            self._finish(close_underlying=False)
            raise
        if (
            not isinstance(event, OutputEvent)
            or event.request_id != self.request_id
            or event.index != self._next_index
        ):
            self._finish(close_underlying=True)
            raise RuntimeContractError(
                "replica gateway emitted an invalid or out-of-order OutputEvent"
            )
        self._next_index += 1
        if event.terminal:
            self._finish(close_underlying=True)
        return event

    def close(self) -> None:
        self._finish(close_underlying=True)

    def _finish(self, *, close_underlying: bool) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            if close_underlying:
                self._stream.close()
        finally:
            self._replica_set._release(self.request_id, self)


class ReplicaSetRequestGateway:
    """Load-aware, affinity-preserving router over deployment Gateways.

    Membership changes are contiguous CAS publications. Removed replicas enter
    ``draining`` while pinned requests exist and receive no new admissions.
    Resolution may fail over because no Engine work has started; a failure
    after ``generate_routed`` begins is returned to the caller without retry.
    """

    def __init__(
        self,
        membership: ReplicaMembership,
        *,
        max_affinity_entries: int = 65_536,
    ) -> None:
        if not isinstance(membership, ReplicaMembership):
            raise TypeError("membership must be a ReplicaMembership")
        if (
            isinstance(max_affinity_entries, bool)
            or not isinstance(max_affinity_entries, int)
            or not 1 <= max_affinity_entries <= 1_000_000
        ):
            raise DeploymentControlError(
                "max_affinity_entries must be in [1, 1000000]"
            )
        self._lock = threading.RLock()
        self._membership = membership
        self._active = {item.replica_id: item for item in membership.members}
        self._draining: dict[str, ReplicaMember] = {}
        self._active_counts = {item.replica_id: 0 for item in membership.members}
        self._resolution_failures = {
            item.replica_id: 0 for item in membership.members
        }
        self._requests: dict[str, _ReplicaRequestOwner] = {}
        self._affinity: OrderedDict[str, str] = OrderedDict()
        self._max_affinity_entries = max_affinity_entries

    def publish_membership(
        self,
        membership: ReplicaMembership,
        *,
        expected_revision: int,
    ) -> None:
        """CAS-publish the next membership without disrupting pinned streams."""
        if not isinstance(membership, ReplicaMembership):
            raise TypeError("membership must be a ReplicaMembership")
        if (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise DeploymentControlError("expected_revision must be an integer >= 0")
        with self._lock:
            current_revision = self._membership.revision
            if expected_revision != current_revision:
                raise DeploymentControlError("replica membership CAS conflict")
            if membership.revision != current_revision + 1:
                raise DeploymentControlError(
                    "replica membership revision must advance by exactly one"
                )
            desired = {item.replica_id: item for item in membership.members}
            for replica_id, member in desired.items():
                current = self._active.get(replica_id)
                if current is not None and current.gateway is not member.gateway:
                    raise DeploymentControlError(
                        "an active replica_id cannot change Gateway identity"
                    )
                if replica_id in self._draining:
                    raise DeploymentControlError(
                        "a draining replica_id cannot be republished"
                    )
            for replica_id, member in self._active.items():
                if replica_id in desired:
                    continue
                if self._active_counts.get(replica_id, 0):
                    self._draining[replica_id] = member
                else:
                    self._active_counts.pop(replica_id, None)
                    self._resolution_failures.pop(replica_id, None)
            for replica_id in desired:
                self._active_counts.setdefault(replica_id, 0)
                self._resolution_failures.setdefault(replica_id, 0)
            self._active = desired
            self._membership = membership
            for affinity_key, replica_id in tuple(self._affinity.items()):
                if replica_id not in desired:
                    self._affinity.pop(affinity_key, None)

    def generate(
        self,
        alias: str,
        routing_key: str,
        request: GenerationRequest,
    ) -> ReplicaRoutedGeneration:
        if not isinstance(alias, str) or not alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if not isinstance(routing_key, str) or not routing_key:
            raise DeploymentControlError("routing_key must be a non-empty string")
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        affinity_key = hashlib.sha256(
            (alias + "\0" + routing_key).encode("utf-8")
        ).hexdigest()
        owner = _ReplicaRequestOwner()
        with self._lock:
            if request.request_id in self._requests:
                raise DeploymentControlError(
                    f"request_id is already active: {request.request_id}"
                )
            self._requests[request.request_id] = owner

        tried: set[str] = set()
        last_resolution_error: DeploymentControlError | None = None
        while True:
            with self._lock:
                if owner.cancel_requested:
                    self._requests.pop(request.request_id, None)
                    raise ReplicaSetAdmissionError(
                        "request was cancelled before replica admission"
                    )
                member = self._select_locked(affinity_key, tried)
                if member is None:
                    self._requests.pop(request.request_id, None)
                    if last_resolution_error is not None:
                        raise ReplicaSetAdmissionError(
                            "no replica could resolve the requested alias"
                        ) from last_resolution_error
                    raise ReplicaSetAdmissionError(
                        "all published replicas are at their admission limit"
                    )
                revision = self._membership.revision
                owner.member = member
                owner.membership_revision = revision
                self._active_counts[member.replica_id] += 1
            try:
                route = member.gateway.resolve(alias, routing_key)
            except DeploymentControlError as exc:
                last_resolution_error = exc
                tried.add(member.replica_id)
                with self._lock:
                    self._resolution_failures[member.replica_id] += 1
                    self._unreserve_locked(owner)
                continue

            routed: ReplicaGeneration | None = None
            try:
                routed = member.gateway.generate_routed(route, request)
                if not isinstance(routed, ReplicaGeneration):
                    raise DeploymentControlError(
                        "replica gateway returned an invalid generation stream"
                    )
                result = ReplicaRoutedGeneration(
                    replica_set=self,
                    replica_id=member.replica_id,
                    membership_revision=revision,
                    stream=routed,
                )
                with self._lock:
                    current = self._requests.get(request.request_id)
                    if current is not owner or owner.stream is not None:
                        raise DeploymentControlError(
                            "replica request ownership changed during admission"
                        )
                    owner.stream = result
                    replay_cancel = owner.cancel_requested
                    self._remember_affinity_locked(
                        affinity_key,
                        member.replica_id,
                    )
                if replay_cancel:
                    member.gateway.cancel(request.request_id)
                return result
            except BaseException:
                if routed is not None:
                    routed.close()
                with self._lock:
                    if self._requests.get(request.request_id) is owner:
                        self._requests.pop(request.request_id, None)
                        self._unreserve_locked(owner)
                raise

    def cancel(self, request_id: str) -> bool:
        if not isinstance(request_id, str) or not request_id:
            raise DeploymentControlError("request_id must be a non-empty string")
        with self._lock:
            owner = self._requests.get(request_id)
            if owner is None:
                return False
            owner.cancel_requested = True
            member = owner.member
        if member is not None:
            member.gateway.cancel(request_id)
        return True

    def active_request_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._requests))

    def active_request_count(self) -> int:
        with self._lock:
            return len(self._requests)

    def active_aliases(self) -> tuple[str, ...]:
        """Return aliases reported by at least one active member."""
        with self._lock:
            members = tuple(self._active.values())
        aliases: set[str] = set()
        for member in members:
            getter = getattr(member.gateway, "active_aliases", None)
            if callable(getter):
                aliases.update(getter())
        return tuple(sorted(aliases))

    def live(self) -> bool:
        """The router remains live at scale zero; readiness is alias-based."""
        return True

    def status(self) -> ReplicaSetStatus:
        with self._lock:
            members = tuple(
                ReplicaMemberStatus(
                    replica_id=replica_id,
                    lifecycle=lifecycle,
                    active_requests=self._active_counts.get(replica_id, 0),
                    max_concurrent_requests=member.max_concurrent_requests,
                    resolution_failures=self._resolution_failures.get(replica_id, 0),
                    **self._endpoint_health(member.gateway),
                )
                for replica_id, lifecycle, member in sorted(
                    (
                        *(
                            (replica_id, ReplicaLifecycle.ACTIVE, member)
                            for replica_id, member in self._active.items()
                        ),
                        *(
                            (replica_id, ReplicaLifecycle.DRAINING, member)
                            for replica_id, member in self._draining.items()
                        ),
                    ),
                    key=lambda item: item[0],
                )
            )
            return ReplicaSetStatus(
                membership_revision=self._membership.revision,
                members=members,
                active_requests=len(self._requests),
                affinity_entries=len(self._affinity),
            )

    @staticmethod
    def _endpoint_health(gateway: ReplicaGateway) -> dict[str, object]:
        getter = getattr(gateway, "status", None)
        if not callable(getter):
            return {}
        try:
            status = getter()
        except Exception:  # noqa: BLE001 - operations must remain sanitized/readable
            return {}
        circuit_open = getattr(status, "circuit_open", None)
        failures = getattr(status, "consecutive_failures", None)
        if not isinstance(circuit_open, bool) or (
            isinstance(failures, bool)
            or not isinstance(failures, int)
            or failures < 0
        ):
            return {}
        return {
            "circuit_open": circuit_open,
            "consecutive_endpoint_failures": failures,
        }

    def render_metrics(self) -> str:
        snapshot = self.status()
        lines = [
            "# TYPE enginetailor_replica_membership_revision gauge",
            f"enginetailor_replica_membership_revision {snapshot.membership_revision}",
            "# TYPE enginetailor_replica_set_active_requests gauge",
            f"enginetailor_replica_set_active_requests {snapshot.active_requests}",
            "# TYPE enginetailor_replica_active_requests gauge",
            "# TYPE enginetailor_replica_admission_limit gauge",
            "# TYPE enginetailor_replica_resolution_failures_total counter",
            "# TYPE enginetailor_replica_saturated gauge",
            "# TYPE enginetailor_replica_endpoint_circuit_open gauge",
            "# TYPE enginetailor_replica_endpoint_consecutive_failures gauge",
        ]
        for member in snapshot.members:
            labels = (
                f'replica="{member.replica_id}",'
                f'lifecycle="{member.lifecycle.value}"'
            )
            lines.append(
                f"enginetailor_replica_active_requests{{{labels}}} "
                f"{member.active_requests}"
            )
            lines.append(
                f"enginetailor_replica_admission_limit{{{labels}}} "
                f"{member.max_concurrent_requests}"
            )
            lines.append(
                f"enginetailor_replica_resolution_failures_total{{{labels}}} "
                f"{member.resolution_failures}"
            )
            lines.append(
                f"enginetailor_replica_saturated{{{labels}}} {int(member.saturated)}"
            )
            if member.circuit_open is not None:
                lines.append(
                    f"enginetailor_replica_endpoint_circuit_open{{{labels}}} "
                    f"{int(member.circuit_open)}"
                )
                lines.append(
                    f"enginetailor_replica_endpoint_consecutive_failures{{{labels}}} "
                    f"{member.consecutive_endpoint_failures}"
                )
        return "\n".join(lines) + "\n"

    def _select_locked(
        self,
        affinity_key: str,
        tried: set[str],
    ) -> ReplicaMember | None:
        preferred = self._affinity.get(affinity_key)
        if preferred is not None and preferred not in tried:
            member = self._active.get(preferred)
            if (
                member is not None
                and self._active_counts[preferred] < member.max_concurrent_requests
            ):
                self._affinity.move_to_end(affinity_key)
                return member
        candidates = [
            member
            for replica_id, member in self._active.items()
            if replica_id not in tried
            and self._active_counts[replica_id] < member.max_concurrent_requests
        ]
        if not candidates:
            return None

        def selection_key(member: ReplicaMember) -> tuple[int, int, str]:
            active = self._active_counts[member.replica_id]
            load = active * 1_000_000 // member.max_concurrent_requests
            rendezvous = int.from_bytes(
                hashlib.sha256(
                    (affinity_key + "\0" + member.replica_id).encode("ascii")
                ).digest(),
                "big",
            )
            return load, -rendezvous, member.replica_id

        return min(candidates, key=selection_key)

    def _remember_affinity_locked(self, affinity_key: str, replica_id: str) -> None:
        self._affinity[affinity_key] = replica_id
        self._affinity.move_to_end(affinity_key)
        while len(self._affinity) > self._max_affinity_entries:
            self._affinity.popitem(last=False)

    def _unreserve_locked(self, owner: _ReplicaRequestOwner) -> None:
        member = owner.member
        if member is None:
            return
        replica_id = member.replica_id
        self._active_counts[replica_id] -= 1
        owner.member = None
        owner.membership_revision = None
        if not self._active_counts[replica_id] and replica_id in self._draining:
            self._draining.pop(replica_id, None)
            self._active_counts.pop(replica_id, None)
            self._resolution_failures.pop(replica_id, None)

    def _release(
        self,
        request_id: str,
        stream: ReplicaRoutedGeneration,
    ) -> None:
        with self._lock:
            owner = self._requests.get(request_id)
            if owner is None or owner.stream is not stream:
                return
            self._requests.pop(request_id, None)
            self._unreserve_locked(owner)


__all__ = [
    "ReplicaGateway",
    "ReplicaGeneration",
    "ReplicaLifecycle",
    "ReplicaMember",
    "ReplicaMemberStatus",
    "ReplicaMembership",
    "ReplicaRoutedGeneration",
    "ReplicaSetAdmissionError",
    "ReplicaSetRequestGateway",
    "ReplicaSetStatus",
]
