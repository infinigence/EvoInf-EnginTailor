"""Non-executing inspection for canonical external ExecutionPlan bytes.

An external model-plan codec is target code. Capsule verification must be able
to bind the common target/provider envelope before that code is trusted and
imported. This module therefore validates only the versioned shared envelope;
the admitted codec remains responsible for the opaque ``model`` payload.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .capsule import CapsuleContractError

_DIGEST = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]*\Z")
_TOP_LEVEL_COMMON = {
    "schema_version",
    "kind",
    "planner",
    "target_spec",
    "capability_snapshot",
    "model",
    "graph",
    "serve",
    "compatibility",
    "plan_hash",
}
_TARGET_COMMON = {
    "model",
    "revision",
    "hardware",
    "workload",
    "arch",
    "precision",
    "device_kind",
    "capacity",
    "max_len",
    "served_model_name",
}
_PARALLEL_V5 = {
    "provider",
    "provider_api",
    "world_size",
    "tensor_parallel_size",
    "collective_backend",
}
_SLA_FIELDS = {
    "max_queue_depth",
    "max_queue_wait_ms",
    "max_ttft_ms",
    "max_itl_ms",
    "min_generation_tps",
    "min_request_throughput",
    "max_timeout_rate",
    "max_kv_cache_utilization",
    "max_accelerator_memory_bytes",
}


class PlanEnvelopeError(CapsuleContractError):
    """ExecutionPlan bytes are unsafe or violate the shared envelope."""


def _canonical_json(value: object) -> bytes:
    try:
        return (
            json.dumps(
                value,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise PlanEnvelopeError(
            f"execution-plan envelope is not canonical JSON: {exc}"
        ) from exc


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PlanEnvelopeError(f"{label} must be an object")
    return dict(value)


def _string(value: object, label: str, *, nonempty: bool = True) -> str:
    if not isinstance(value, str) or (nonempty and not value.strip()):
        raise PlanEnvelopeError(f"{label} must be a non-empty string")
    if value != value.strip():
        raise PlanEnvelopeError(f"{label} is not canonical")
    return value


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PlanEnvelopeError(f"{label} must be an integer >= 1")
    return value


@dataclass(frozen=True)
class PlanTargetEnvelope:
    model: str
    revision: str
    hardware: str
    workload: str
    arch: str
    precision: str
    device_kind: str
    capacity: int
    max_len: int
    served_model_name: str
    sla: tuple[tuple[str, int | float | None], ...]
    accelerator_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "revision": self.revision,
            "hardware": self.hardware,
            "workload": self.workload,
            "arch": self.arch,
            "precision": self.precision,
            "device_kind": self.device_kind,
            "capacity": self.capacity,
            "max_len": self.max_len,
            "served_model_name": self.served_model_name,
            "sla": dict(self.sla),
            "accelerator_count": self.accelerator_count,
        }


@dataclass(frozen=True)
class PlanProviderEnvelope:
    name: str
    api: str
    world_size: int
    tensor_parallel_size: int
    collective_backend: str


@dataclass(frozen=True)
class ExecutionPlanEnvelope:
    """Trusted common fields extracted without invoking a model-plan codec."""

    schema_version: int
    plan_hash: str
    model_kind: str
    target: PlanTargetEnvelope
    provider: PlanProviderEnvelope

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> ExecutionPlanEnvelope:
        if not isinstance(raw, bytes):
            raise TypeError("execution-plan envelope JSON must be bytes")
        try:
            parsed = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PlanEnvelopeError("execution-plan JSON is invalid") from exc
        value = _object(parsed, "execution plan")
        if raw != _canonical_json(value):
            raise PlanEnvelopeError("execution-plan JSON is not canonical")
        schema_version = value.get("schema_version")
        if isinstance(schema_version, bool) or schema_version not in {1, 2, 3, 4, 5}:
            raise PlanEnvelopeError("unsupported execution-plan envelope")
        expected_top = set(_TOP_LEVEL_COMMON)
        if schema_version >= 3:
            expected_top.add("kv_cache")
        if schema_version >= 5:
            expected_top.add("parallel")
        if set(value) != expected_top:
            raise PlanEnvelopeError(
                "execution-plan envelope has an invalid versioned schema"
            )
        if value.get("kind") != "enginetailor.execution-plan":
            raise PlanEnvelopeError("unsupported execution-plan envelope")

        recorded_hash = _string(value.get("plan_hash"), "execution-plan plan_hash")
        if _DIGEST.fullmatch(recorded_hash) is None:
            raise PlanEnvelopeError("execution-plan plan_hash is not a SHA-256 digest")
        semantic = dict(value)
        semantic.pop("plan_hash")
        computed_hash = hashlib.sha256(_canonical_json(semantic)).hexdigest()
        if computed_hash != recorded_hash:
            raise PlanEnvelopeError("execution-plan semantic hash differs")

        target_value = _object(value.get("target_spec"), "target_spec")
        expected_target = set(_TARGET_COMMON)
        if schema_version >= 4:
            expected_target.add("sla")
        if schema_version >= 5:
            expected_target.add("accelerator_count")
        if set(target_value) != expected_target:
            raise PlanEnvelopeError(
                "target_spec envelope has an invalid versioned schema"
            )
        sla_value = _object(target_value.get("sla", {}), "target_spec.sla")
        if schema_version >= 4 and set(sla_value) != _SLA_FIELDS:
            raise PlanEnvelopeError("target_spec.sla has an invalid schema")
        if schema_version < 4:
            sla_value = {name: None for name in _SLA_FIELDS}
        if any(
            item is not None
            and (isinstance(item, bool) or not isinstance(item, (int, float)))
            for item in sla_value.values()
        ):
            raise PlanEnvelopeError("target_spec.sla values must be numeric or null")
        target = PlanTargetEnvelope(
            model=_string(target_value.get("model"), "target_spec.model"),
            revision=_string(
                target_value.get("revision"),
                "target_spec.revision",
                nonempty=False,
            ),
            hardware=_string(target_value.get("hardware"), "target_spec.hardware"),
            workload=_string(target_value.get("workload"), "target_spec.workload"),
            arch=_string(target_value.get("arch"), "target_spec.arch"),
            precision=_string(target_value.get("precision"), "target_spec.precision"),
            device_kind=_string(
                target_value.get("device_kind"), "target_spec.device_kind"
            ),
            capacity=_positive_int(
                target_value.get("capacity"), "target_spec.capacity"
            ),
            max_len=_positive_int(target_value.get("max_len"), "target_spec.max_len"),
            served_model_name=_string(
                target_value.get("served_model_name"),
                "target_spec.served_model_name",
            ),
            sla=tuple(sorted(sla_value.items())),
            accelerator_count=_positive_int(
                target_value.get("accelerator_count", 1),
                "target_spec.accelerator_count",
            ),
        )

        model_value = _object(value.get("model"), "model plan")
        model_kind = _string(model_value.get("kind"), "model plan kind")
        if model_kind != target.arch:
            raise PlanEnvelopeError("model-plan kind differs from target arch")

        parallel = _object(
            value.get(
                "parallel",
                {
                    "provider": "local",
                    "provider_api": "enginetailor.engine-provider/1.0",
                    "world_size": 1,
                    "tensor_parallel_size": 1,
                    "collective_backend": "none",
                },
            ),
            "parallel",
        )
        if set(parallel) != _PARALLEL_V5:
            raise PlanEnvelopeError("parallel v5 envelope has an invalid schema")
        provider_name = _string(parallel.get("provider"), "parallel.provider")
        provider_api = _string(parallel.get("provider_api"), "parallel.provider_api")
        collective = _string(
            parallel.get("collective_backend"), "parallel.collective_backend"
        )
        if any(
            _IDENTIFIER.fullmatch(item) is None
            for item in (provider_name, provider_api, collective)
        ):
            raise PlanEnvelopeError("parallel identity is not canonical")
        if provider_api != "enginetailor.engine-provider/1.0":
            raise PlanEnvelopeError("parallel provider API is unsupported")
        world_size = _positive_int(parallel.get("world_size"), "parallel.world_size")
        tensor_parallel_size = _positive_int(
            parallel.get("tensor_parallel_size"),
            "parallel.tensor_parallel_size",
        )
        if (
            world_size != target.accelerator_count
            or world_size % tensor_parallel_size
            or (world_size == 1 and collective != "none")
            or (world_size > 1 and collective == "none")
        ):
            raise PlanEnvelopeError("parallel topology differs from target semantics")
        if provider_name == "local" and (
            world_size != 1 or tensor_parallel_size != 1 or collective != "none"
        ):
            raise PlanEnvelopeError("local provider has a scale-out topology")

        return cls(
            schema_version=schema_version,
            plan_hash=recorded_hash,
            model_kind=model_kind,
            target=target,
            provider=PlanProviderEnvelope(
                name=provider_name,
                api=provider_api,
                world_size=world_size,
                tensor_parallel_size=tensor_parallel_size,
                collective_backend=collective,
            ),
        )


__all__ = [
    "ExecutionPlanEnvelope",
    "PlanEnvelopeError",
    "PlanProviderEnvelope",
    "PlanTargetEnvelope",
]
