"""Strict compiler-specialization identity for immutable Engine Capsules."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..runtime.abi import RuntimeABI, RuntimeABIError

SPECIALIZATION_KIND = "enginetailor.compiler-specializations"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:+/@=-]*")
_DTYPE = re.compile(r"[a-z][a-z0-9_]*")
_STAGES = frozenset(
    {
        "source",
        "ttir",
        "ttgir",
        "llir",
        "ptx",
        "other-ir",
        "metadata",
        "cubin",
        "binary",
    }
)
_IR_STAGES = frozenset({"ttir", "ttgir", "llir", "ptx", "other-ir"})
_FINAL_STAGES = frozenset({"cubin", "binary"})
_BINDING_KINDS = frozenset({"constant", "flag", "source", "toolchain"})


class CompilerSpecializationError(ValueError):
    """A compiler-specialization manifest or artifact is malformed."""


def _text(value: Any, label: str, *, token: bool = False) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise CompilerSpecializationError(
            f"{label} must be a canonical non-empty string"
        )
    if any(character in value for character in ("\x00", "\n", "\r")):
        raise CompilerSpecializationError(f"{label} contains unsafe characters")
    if token and not _TOKEN.fullmatch(value):
        raise CompilerSpecializationError(f"{label} is not a canonical token")
    return value


def _digest(value: Any, label: str) -> str:
    value = _text(value, label)
    if not _SHA256.fullmatch(value):
        raise CompilerSpecializationError(f"{label} must be a lowercase SHA-256")
    return value


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise CompilerSpecializationError(f"{label} must be an integer >= 0")
    return value


def _positive_int(value: Any, label: str) -> int:
    value = _nonnegative_int(value, label)
    if value == 0:
        raise CompilerSpecializationError(f"{label} must be an integer >= 1")
    return value


def _relative_path(value: Any, label: str) -> str:
    value = _text(value, label)
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or value != path.as_posix()
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise CompilerSpecializationError(f"{label} must be a safe relative path")
    return value


def _strict_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise CompilerSpecializationError(f"{label} has an invalid schema")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class TensorABI:
    """One runtime tensor contract that participates in code specialization."""

    name: str
    dtype: str
    rank: int
    shape_class: str
    layout: str
    alignment_bytes: int
    index_width_bits: int

    def __post_init__(self) -> None:
        _text(self.name, "tensor ABI name", token=True)
        if not isinstance(self.dtype, str) or not _DTYPE.fullmatch(self.dtype):
            raise CompilerSpecializationError("tensor ABI dtype is invalid")
        _nonnegative_int(self.rank, "tensor ABI rank")
        _text(self.shape_class, "tensor ABI shape_class", token=True)
        _text(self.layout, "tensor ABI layout", token=True)
        alignment = _positive_int(self.alignment_bytes, "tensor ABI alignment_bytes")
        if alignment & (alignment - 1):
            raise CompilerSpecializationError(
                "tensor ABI alignment_bytes must be a power of two"
            )
        if self.index_width_bits not in {8, 16, 32, 64}:
            raise CompilerSpecializationError(
                "tensor ABI index_width_bits must be 8, 16, 32, or 64"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "dtype": self.dtype,
            "rank": self.rank,
            "shape_class": self.shape_class,
            "layout": self.layout,
            "alignment_bytes": self.alignment_bytes,
            "index_width_bits": self.index_width_bits,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> TensorABI:
        _strict_keys(
            value,
            {
                "name",
                "dtype",
                "rank",
                "shape_class",
                "layout",
                "alignment_bytes",
                "index_width_bits",
            },
            "tensor ABI",
        )
        return cls(**value)


@dataclass(frozen=True)
class CompilerBinding:
    """Canonical compiler input not represented by a runtime tensor."""

    kind: str
    name: str
    value: str

    def __post_init__(self) -> None:
        if self.kind not in _BINDING_KINDS:
            raise CompilerSpecializationError("compiler binding kind is invalid")
        _text(self.name, "compiler binding name", token=True)
        _text(self.value, "compiler binding value")

    def to_dict(self) -> dict[str, str]:
        return {"kind": self.kind, "name": self.name, "value": self.value}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompilerBinding:
        _strict_keys(value, {"kind", "name", "value"}, "compiler binding")
        return cls(**value)


@dataclass(frozen=True)
class CompilerArtifact:
    """One retained source, IR, metadata, or final executable artifact."""

    stage: str
    path: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        if self.stage not in _STAGES:
            raise CompilerSpecializationError("compiler artifact stage is invalid")
        _relative_path(self.path, "compiler artifact path")
        _digest(self.sha256, "compiler artifact sha256")
        _nonnegative_int(self.size, "compiler artifact size")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "path": self.path,
            "sha256": self.sha256,
            "size": self.size,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompilerArtifact:
        _strict_keys(value, {"stage", "path", "sha256", "size"}, "compiler artifact")
        return cls(**value)


@dataclass(frozen=True)
class CompilerResourceUsage:
    """Load-time resource identity for one final kernel binary."""

    registers_per_thread: int
    static_shared_memory_bytes: int
    dynamic_shared_memory_bytes: int
    local_memory_bytes: int
    spills: int
    threads_per_block: int

    def __post_init__(self) -> None:
        for name in (
            "registers_per_thread",
            "static_shared_memory_bytes",
            "dynamic_shared_memory_bytes",
            "local_memory_bytes",
            "spills",
        ):
            _nonnegative_int(getattr(self, name), f"compiler resource {name}")
        _positive_int(self.threads_per_block, "compiler resource threads_per_block")

    def to_dict(self) -> dict[str, int]:
        return {
            "registers_per_thread": self.registers_per_thread,
            "static_shared_memory_bytes": self.static_shared_memory_bytes,
            "dynamic_shared_memory_bytes": self.dynamic_shared_memory_bytes,
            "local_memory_bytes": self.local_memory_bytes,
            "spills": self.spills,
            "threads_per_block": self.threads_per_block,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompilerResourceUsage:
        expected = {
            "registers_per_thread",
            "static_shared_memory_bytes",
            "dynamic_shared_memory_bytes",
            "local_memory_bytes",
            "spills",
            "threads_per_block",
        }
        _strict_keys(value, expected, "compiler resource usage")
        return cls(**value)


@dataclass(frozen=True)
class CompilerSpecialization:
    """One exact compiler specialization selected by an ExecutionPlan."""

    specialization_id: str
    kernel: str
    target: str
    compiler: str
    compiler_version: str
    cache_key_sha256: str
    tensor_abi: tuple[TensorABI, ...]
    bindings: tuple[CompilerBinding, ...]
    artifacts: tuple[CompilerArtifact, ...]
    resources: CompilerResourceUsage

    def __post_init__(self) -> None:
        for name in (
            "specialization_id",
            "kernel",
            "target",
            "compiler",
            "compiler_version",
        ):
            _text(getattr(self, name), name, token=True)
        _digest(self.cache_key_sha256, "compiler specialization cache key")
        if not isinstance(self.resources, CompilerResourceUsage):
            raise CompilerSpecializationError(
                "compiler specialization resources are invalid"
            )
        tensor_keys = [item.name for item in self.tensor_abi]
        if tensor_keys != sorted(set(tensor_keys)) or not all(
            isinstance(item, TensorABI) for item in self.tensor_abi
        ):
            raise CompilerSpecializationError(
                "compiler specialization tensor ABI must be sorted and unique"
            )
        binding_keys = [(item.kind, item.name) for item in self.bindings]
        if binding_keys != sorted(set(binding_keys)) or not all(
            isinstance(item, CompilerBinding) for item in self.bindings
        ):
            raise CompilerSpecializationError(
                "compiler specialization bindings must be sorted and unique"
            )
        artifact_keys = [(item.stage, item.path) for item in self.artifacts]
        if artifact_keys != sorted(set(artifact_keys)) or not all(
            isinstance(item, CompilerArtifact) for item in self.artifacts
        ):
            raise CompilerSpecializationError(
                "compiler specialization artifacts must be sorted and unique"
            )
        stages = {item.stage for item in self.artifacts}
        if "source" not in stages or not stages & _IR_STAGES or not stages & _FINAL_STAGES:
            raise CompilerSpecializationError(
                "compiler specialization must retain source, IR, and final binary"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "specialization_id": self.specialization_id,
            "kernel": self.kernel,
            "target": self.target,
            "compiler": self.compiler,
            "compiler_version": self.compiler_version,
            "cache_key_sha256": self.cache_key_sha256,
            "tensor_abi": [item.to_dict() for item in self.tensor_abi],
            "bindings": [item.to_dict() for item in self.bindings],
            "artifacts": [item.to_dict() for item in self.artifacts],
            "resources": self.resources.to_dict(),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompilerSpecialization:
        expected = {
            "specialization_id",
            "kernel",
            "target",
            "compiler",
            "compiler_version",
            "cache_key_sha256",
            "tensor_abi",
            "bindings",
            "artifacts",
            "resources",
        }
        _strict_keys(value, expected, "compiler specialization")
        for name in ("tensor_abi", "bindings", "artifacts"):
            if not isinstance(value[name], list):
                raise CompilerSpecializationError(
                    f"compiler specialization {name} must be an array"
                )
        return cls(
            specialization_id=value["specialization_id"],
            kernel=value["kernel"],
            target=value["target"],
            compiler=value["compiler"],
            compiler_version=value["compiler_version"],
            cache_key_sha256=value["cache_key_sha256"],
            tensor_abi=tuple(TensorABI.from_dict(item) for item in value["tensor_abi"]),
            bindings=tuple(
                CompilerBinding.from_dict(item) for item in value["bindings"]
            ),
            artifacts=tuple(
                CompilerArtifact.from_dict(item) for item in value["artifacts"]
            ),
            resources=CompilerResourceUsage.from_dict(value["resources"]),
        )


@dataclass(frozen=True)
class CompilerSpecializationManifest:
    """Canonical, hashable set of compiled assets required by one Capsule."""

    runtime_abi: RuntimeABI
    specializations: tuple[CompilerSpecialization, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.runtime_abi, RuntimeABI):
            raise CompilerSpecializationError("runtime_abi must be a RuntimeABI")
        identifiers = [item.specialization_id for item in self.specializations]
        if not identifiers or identifiers != sorted(set(identifiers)) or not all(
            isinstance(item, CompilerSpecialization) for item in self.specializations
        ):
            raise CompilerSpecializationError(
                "compiler specializations must be non-empty, sorted, and unique"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": SPECIALIZATION_KIND,
            "runtime_abi": self.runtime_abi.to_dict(),
            "specializations": [item.to_dict() for item in self.specializations],
        }

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode()

    @property
    def manifest_sha256(self) -> str:
        return hashlib.sha256(self.to_json_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompilerSpecializationManifest:
        _strict_keys(
            value,
            {"schema_version", "kind", "runtime_abi", "specializations"},
            "compiler-specialization manifest",
        )
        if value["schema_version"] != 1 or value["kind"] != SPECIALIZATION_KIND:
            raise CompilerSpecializationError(
                "unsupported compiler-specialization manifest"
            )
        if not isinstance(value["specializations"], list):
            raise CompilerSpecializationError(
                "compiler-specialization manifest specializations must be an array"
            )
        try:
            runtime_abi = RuntimeABI.from_dict(value["runtime_abi"])
        except RuntimeABIError as exc:
            raise CompilerSpecializationError(str(exc)) from exc
        return cls(
            runtime_abi=runtime_abi,
            specializations=tuple(
                CompilerSpecialization.from_dict(item)
                for item in value["specializations"]
            ),
        )

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> CompilerSpecializationManifest:
        try:
            value = json.loads(raw)
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise CompilerSpecializationError(
                "compiler-specialization manifest is not valid JSON"
            ) from exc
        manifest = cls.from_dict(value)
        if raw != manifest.to_json_bytes():
            raise CompilerSpecializationError(
                "compiler-specialization manifest is not canonical JSON"
            )
        return manifest

    def verify_artifacts(self, root: str | Path) -> None:
        """Verify every retained artifact under one already trusted Capsule root."""
        unresolved_root = Path(root)
        if not unresolved_root.is_dir() or unresolved_root.is_symlink():
            raise CompilerSpecializationError(
                "compiler-specialization artifact root is missing or unsafe"
            )
        root_path = unresolved_root.resolve()
        seen: dict[str, CompilerArtifact] = {}
        for specialization in self.specializations:
            for record in specialization.artifacts:
                previous = seen.get(record.path)
                if previous is not None and previous != record:
                    raise CompilerSpecializationError(
                        f"compiler artifact path has conflicting identity: {record.path}"
                    )
                if previous is not None:
                    continue
                seen[record.path] = record
                path = root_path
                unsafe_component = False
                for part in PurePosixPath(record.path).parts:
                    path = path / part
                    if path.is_symlink():
                        unsafe_component = True
                        break
                if unsafe_component or not path.is_file():
                    raise CompilerSpecializationError(
                        f"compiler artifact is missing or unsafe: {record.path}"
                    )
                if path.stat().st_size != record.size:
                    raise CompilerSpecializationError(
                        f"compiler artifact size differs: {record.path}"
                    )
                digest = _sha256_file(path)
                if digest != record.sha256:
                    raise CompilerSpecializationError(
                        f"compiler artifact hash differs: {record.path}"
                    )
