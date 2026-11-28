"""Protocol-independent Runtime Host contracts.

These types deliberately exclude model/kernel selection and mutable request
state from ``ExecutionPlan``. Target compilation owns the former; a concrete
Runtime Host owns the latter.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from .requests import GenerationRequest, OutputEvent


class RuntimeContractError(ValueError):
    """A public runtime contract is malformed."""


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise RuntimeContractError(f"{label} must be an integer >= 1")
    return value


def _non_negative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise RuntimeContractError(f"{label} must be an integer >= 0")
    return value


@dataclass(frozen=True)
class DeploymentPolicy:
    """Operator-controlled policy that is intentionally outside ExecutionPlan."""

    max_queue_size: int = 256
    request_timeout_ms: int = 0
    drain_timeout_ms: int = 30_000
    priority_levels: int = 1

    def __post_init__(self) -> None:
        _positive_int(self.max_queue_size, "max_queue_size")
        _non_negative_int(self.request_timeout_ms, "request_timeout_ms")
        _non_negative_int(self.drain_timeout_ms, "drain_timeout_ms")
        _positive_int(self.priority_levels, "priority_levels")

    def to_dict(self) -> dict[str, int]:
        return {
            "max_queue_size": self.max_queue_size,
            "request_timeout_ms": self.request_timeout_ms,
            "drain_timeout_ms": self.drain_timeout_ms,
            "priority_levels": self.priority_levels,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> DeploymentPolicy:
        if not isinstance(value, Mapping):
            raise RuntimeContractError("deployment policy must be an object")
        expected = {
            "max_queue_size",
            "request_timeout_ms",
            "drain_timeout_ms",
            "priority_levels",
        }
        if set(value) != expected:
            raise RuntimeContractError("deployment policy has an invalid schema")
        return cls(**{name: value[name] for name in expected})


@dataclass(frozen=True)
class EngineIdentity:
    """Stable identity exposed by a loaded, qualified Engine Capsule."""

    capsule_id: str
    bundle_id: str
    plan_hash: str
    model: str

    def __post_init__(self) -> None:
        for name in ("capsule_id", "bundle_id", "plan_hash", "model"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise RuntimeContractError(f"{name} must be a non-empty string")


@runtime_checkable
class EngineInstance(Protocol):
    """Protocol-independent lifecycle for one loaded Engine Capsule."""

    @property
    def identity(self) -> EngineIdentity: ...

    def generate(self, request: GenerationRequest) -> Iterator[OutputEvent]: ...

    def cancel(self, request_id: str) -> bool: ...

    def drain(self, timeout_ms: int | None = None) -> None: ...

    def close(self) -> None: ...


@runtime_checkable
class RuntimeHost(Protocol):
    """Loads immutable Capsules; request protocols remain separate adapters."""

    def load(self, capsule: object, policy: DeploymentPolicy) -> EngineInstance: ...

    def unload(self, capsule_id: str, timeout_ms: int | None = None) -> bool: ...

    def close(self) -> None: ...


@runtime_checkable
class GenerationRuntimeHost(RuntimeHost, Protocol):
    """Optional Host extension for concurrent generations of one Capsule."""

    def load_generation(
        self,
        capsule: object,
        policy: DeploymentPolicy,
        generation: str,
    ) -> EngineInstance: ...

    def get_generation(
        self,
        capsule_id: str,
        generation: str,
    ) -> EngineInstance: ...

    def loaded_generations(self) -> tuple[tuple[str, str], ...]: ...

    def unload_generation(
        self,
        capsule_id: str,
        generation: str,
        timeout_ms: int | None = None,
    ) -> bool: ...
