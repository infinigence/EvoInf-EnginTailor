"""Semantic metadata for immutable, qualified ENGINETAILOR Engine Capsules."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ..runtime.abi import RuntimeABI, RuntimeABIError

CAPSULE_KIND = "enginetailor.engine-capsule"
_SHA256 = re.compile(r"[0-9a-f]{64}")


class CapsuleContractError(ValueError):
    """A Capsule descriptor or Catalog entry is malformed."""


class CapsuleStatus(str, Enum):
    CANDIDATE = "candidate"
    QUALIFIED = "qualified"
    STAGING = "staging"
    PRODUCTION = "production"
    DEPRECATED = "deprecated"


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CapsuleContractError(f"{label} must be a canonical non-empty string")
    if any(character in value for character in ("\x00", "\n", "\r")):
        raise CapsuleContractError(f"{label} contains unsafe characters")
    return value


def _digest(value: Any, label: str) -> str:
    value = _text(value, label)
    if not _SHA256.fullmatch(value):
        raise CapsuleContractError(f"{label} must be a lowercase SHA-256")
    return value


def _positive_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise CapsuleContractError(f"{label} must be an integer >= 1")
    return value


@dataclass(frozen=True)
class CapsuleDescriptor:
    """Portable identity and compatibility metadata for one Engine Capsule."""

    capsule_id: str
    bundle_id: str
    manifest_sha256: str
    qualification_receipt_sha256: str
    plan_hash: str
    runtime_abi: RuntimeABI
    model: str
    revision: str
    hardware: str
    workload: str
    precision: str
    arch: str
    capacity: int
    max_len: int
    compiler_specializations_sha256: str | None = None

    def __post_init__(self) -> None:
        for name in (
            "capsule_id",
            "bundle_id",
            "model",
            "revision",
            "hardware",
            "workload",
            "precision",
            "arch",
        ):
            _text(getattr(self, name), name)
        for name in (
            "manifest_sha256",
            "qualification_receipt_sha256",
            "plan_hash",
        ):
            _digest(getattr(self, name), name)
        if not isinstance(self.runtime_abi, RuntimeABI):
            raise CapsuleContractError("runtime_abi must be a RuntimeABI")
        _positive_int(self.capacity, "capacity")
        _positive_int(self.max_len, "max_len")
        if self.compiler_specializations_sha256 is not None:
            _digest(
                self.compiler_specializations_sha256,
                "compiler_specializations_sha256",
            )

    def to_dict(self) -> dict[str, Any]:
        value = {
            "schema_version": (
                2 if self.compiler_specializations_sha256 is not None else 1
            ),
            "kind": CAPSULE_KIND,
            "capsule_id": self.capsule_id,
            "bundle_id": self.bundle_id,
            "manifest_sha256": self.manifest_sha256,
            "qualification_receipt_sha256": self.qualification_receipt_sha256,
            "plan_hash": self.plan_hash,
            "runtime_abi": self.runtime_abi.to_dict(),
            "target": {
                "model": self.model,
                "revision": self.revision,
                "hardware": self.hardware,
                "workload": self.workload,
                "precision": self.precision,
                "arch": self.arch,
            },
            "service_shape": {"capacity": self.capacity, "max_len": self.max_len},
        }
        if self.compiler_specializations_sha256 is not None:
            value["compiler_specializations_sha256"] = (
                self.compiler_specializations_sha256
            )
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CapsuleDescriptor:
        if not isinstance(value, Mapping):
            raise CapsuleContractError("Capsule descriptor must be an object")
        schema_version = value.get("schema_version")
        expected = {
            "schema_version",
            "kind",
            "capsule_id",
            "bundle_id",
            "manifest_sha256",
            "qualification_receipt_sha256",
            "plan_hash",
            "runtime_abi",
            "target",
            "service_shape",
        }
        if schema_version == 2:
            expected.add("compiler_specializations_sha256")
        if set(value) != expected:
            raise CapsuleContractError("Capsule descriptor has an invalid schema")
        if schema_version not in {1, 2} or value["kind"] != CAPSULE_KIND:
            raise CapsuleContractError("unsupported Capsule descriptor")
        target = value["target"]
        service = value["service_shape"]
        if not isinstance(target, Mapping) or set(target) != {
            "model",
            "revision",
            "hardware",
            "workload",
            "precision",
            "arch",
        }:
            raise CapsuleContractError("Capsule target has an invalid schema")
        if not isinstance(service, Mapping) or set(service) != {"capacity", "max_len"}:
            raise CapsuleContractError("Capsule service shape has an invalid schema")
        try:
            runtime_abi = RuntimeABI.from_dict(value["runtime_abi"])
        except RuntimeABIError as exc:
            raise CapsuleContractError(str(exc)) from exc
        return cls(
            capsule_id=value["capsule_id"],
            bundle_id=value["bundle_id"],
            manifest_sha256=value["manifest_sha256"],
            qualification_receipt_sha256=value["qualification_receipt_sha256"],
            plan_hash=value["plan_hash"],
            runtime_abi=runtime_abi,
            model=target["model"],
            revision=target["revision"],
            hardware=target["hardware"],
            workload=target["workload"],
            precision=target["precision"],
            arch=target["arch"],
            capacity=service["capacity"],
            max_len=service["max_len"],
            compiler_specializations_sha256=(
                value["compiler_specializations_sha256"]
                if schema_version == 2
                else None
            ),
        )


@dataclass(frozen=True)
class CapsuleCatalogEntry:
    """Catalog lifecycle metadata; Capsule bytes remain immutable."""

    descriptor: CapsuleDescriptor
    status: CapsuleStatus
    uri: str
    aliases: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, CapsuleDescriptor):
            raise CapsuleContractError("descriptor must be a CapsuleDescriptor")
        if not isinstance(self.status, CapsuleStatus):
            raise CapsuleContractError("status must be a CapsuleStatus")
        _text(self.uri, "uri")
        if tuple(sorted(set(self.aliases))) != self.aliases:
            raise CapsuleContractError("aliases must be sorted and unique")
        for alias in self.aliases:
            _text(alias, "alias")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.engine-catalog-entry",
            "descriptor": self.descriptor.to_dict(),
            "status": self.status.value,
            "uri": self.uri,
            "aliases": list(self.aliases),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CapsuleCatalogEntry:
        if not isinstance(value, Mapping) or set(value) != {
            "schema_version",
            "kind",
            "descriptor",
            "status",
            "uri",
            "aliases",
        }:
            raise CapsuleContractError("Catalog entry has an invalid schema")
        if value["schema_version"] != 1 or value["kind"] != "enginetailor.engine-catalog-entry":
            raise CapsuleContractError("unsupported Catalog entry")
        aliases = value["aliases"]
        if not isinstance(aliases, list):
            raise CapsuleContractError("Catalog aliases must be an array")
        try:
            status = CapsuleStatus(value["status"])
        except (TypeError, ValueError) as exc:
            raise CapsuleContractError("Catalog status is invalid") from exc
        return cls(
            descriptor=CapsuleDescriptor.from_dict(value["descriptor"]),
            status=status,
            uri=value["uri"],
            aliases=tuple(aliases),
        )
