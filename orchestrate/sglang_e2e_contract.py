#!/usr/bin/env python3
"""Pinned contract and read-only preflight for SGLang-style E2E trials."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from orchestrate.ecosystem_snapshot import ROLES as ECOSYSTEM_ROLES
from orchestrate.ecosystem_snapshot import DiscoveryTarget
from orchestrate.canonical import canonical_json_bytes, sha256_file
from orchestrate.optimization_intake import (
    OptimizationIntake,
    OptimizationIntakeError,
    load_intake,
)


SCHEMA_VERSION = 2
MANIFEST_KIND = "enginetailor.sglang-e2e-target"
METRIC_DIRECTIONS = {"lower", "higher"}
REPOSITORY_VARIANTS = {"baseline", "candidate", "shared"}
REPOSITORY_ROLES = frozenset(ECOSYSTEM_ROLES)

_HEX40_RE = re.compile(r"[0-9a-f]{40}\Z")
_HEX64_RE = re.compile(r"[0-9a-f]{64}\Z")
_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]*\Z")
_ENV_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_MODULE_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*\Z")
_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*\Z")
_IDENTITY_RE = re.compile(
    r"(?:git:[0-9a-f]{40}|(?:sha256|manifest-sha256):[0-9a-f]{64})\Z"
)
_WORKLOAD_RE = re.compile(r"[a-z0-9][a-z0-9._-]*@sha256:[0-9a-f]{64}\Z")
_SHELLS = {"bash", "dash", "fish", "ksh", "sh", "zsh"}
_SECRET_MARKERS = ("TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "API_KEY")
_RUNNER_ENV = {
    "ENGINETAILOR_RUNTIME_BASE_URL",
    "ENGINETAILOR_RUNTIME_HEALTH_URL",
    "ENGINETAILOR_RUNTIME_VARIANT",
}
_GLOB_META = frozenset("*?[]{}!")


class SGLangE2EError(ValueError):
    """The target cannot be executed faithfully or reproducibly."""


def _mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise SGLangE2EError(f"{label} must be a JSON object")
    return value


def _exact_keys(value: Mapping[str, Any], expected: set[str], label: str) -> None:
    actual = set(value)
    if actual == expected:
        return
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    detail = []
    if missing:
        detail.append("missing " + ", ".join(missing))
    if extra:
        detail.append("unknown " + ", ".join(extra))
    raise SGLangE2EError(f"{label} fields are not exact: {'; '.join(detail)}")


def _string(value: Any, label: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not value and not allow_empty):
        raise SGLangE2EError(f"{label} must be a string")
    if "\0" in value or any(ord(character) < 32 for character in value):
        raise SGLangE2EError(f"{label} contains a control character")
    return value


def _positive_number(value: Any, label: str, *, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SGLangE2EError(f"{label} must be numeric")
    result = float(value)
    if not 0 < result <= maximum:
        raise SGLangE2EError(f"{label} must be in (0, {maximum}]")
    return result


def _positive_int(value: Any, label: str, *, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 < value <= maximum:
        raise SGLangE2EError(f"{label} must be an integer in [1, {maximum}]")
    return value


def _canonical_path(value: Any, label: str, *, kind: str) -> Path:
    text = _string(value, label)
    path = Path(text)
    if not path.is_absolute() or path.as_posix() != text or any(
        part in (".", "..") for part in path.parts
    ):
        raise SGLangE2EError(f"{label} must be an absolute normalized path")
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise SGLangE2EError(f"{label} does not exist: {path}") from exc
    if resolved != path or path.is_symlink():
        raise SGLangE2EError(f"{label} must be canonical and must not be a symlink")
    if kind == "file" and not path.is_file():
        raise SGLangE2EError(f"{label} must be a regular file")
    if kind == "directory" and not path.is_dir():
        raise SGLangE2EError(f"{label} must be a directory")
    if kind == "executable" and (not path.is_file() or not os.access(path, os.X_OK)):
        raise SGLangE2EError(f"{label} must be an executable file")
    return path


def _relative_path(value: Any, label: str) -> str:
    text = _string(value, label)
    path = PurePosixPath(text)
    if (
        "\\" in text
        or text.startswith("/")
        or text.endswith("/")
        or any(character in text for character in _GLOB_META)
        or path.as_posix() != text
        or any(part in ("", ".", "..") for part in path.parts)
    ):
        raise SGLangE2EError(f"{label} must be one exact normalized relative file")
    return text


def _string_list(
    value: Any,
    label: str,
    *,
    allow_empty: bool = True,
) -> tuple[str, ...]:
    if not isinstance(value, list) or (not value and not allow_empty):
        qualifier = "non-empty " if not allow_empty else ""
        raise SGLangE2EError(f"{label} must be a {qualifier}list")
    result = tuple(_string(item, f"{label}[{index}]") for index, item in enumerate(value))
    if len(result) != len(set(result)):
        raise SGLangE2EError(f"{label} contains a duplicate")
    return result


@dataclass(frozen=True)
class FilePin:
    path: str
    sha256: str

    @classmethod
    def from_dict(cls, value: Any, *, label: str) -> "FilePin":
        data = _mapping(value, label)
        _exact_keys(data, {"path", "sha256"}, label)
        path = _canonical_path(data["path"], f"{label}.path", kind="file")
        digest = _string(data["sha256"], f"{label}.sha256")
        if not _HEX64_RE.fullmatch(digest):
            raise SGLangE2EError(f"{label}.sha256 must be lowercase 64-hex")
        return cls(str(path), digest)

    @classmethod
    def from_path(cls, path: str | Path) -> "FilePin":
        canonical = _canonical_path(str(Path(path).resolve()), "file pin", kind="file")
        return cls(str(canonical), sha256_file(canonical))

    def verify(self) -> None:
        actual = sha256_file(Path(self.path))
        if actual != self.sha256:
            raise SGLangE2EError(f"file pin mismatch for {self.path}: {actual} != {self.sha256}")

    def to_dict(self) -> dict[str, str]:
        return {"path": self.path, "sha256": self.sha256}


@dataclass(frozen=True)
class TargetSpec:
    target_id: str
    model: str
    model_revision: str
    weights_identity: str
    runtime: str
    runtime_revision: str
    accelerator: str
    accelerator_count: int
    compute_capability: str
    cuda_version: str
    precision: str
    workload: str
    architecture_features: tuple[str, ...]
    primary_metric: str
    metric_direction: str
    min_relative_gain: float

    @classmethod
    def from_dict(cls, value: Any) -> "TargetSpec":
        data = _mapping(value, "target")
        fields = {
            "id",
            "model",
            "model_revision",
            "weights_identity",
            "runtime",
            "runtime_revision",
            "accelerator",
            "accelerator_count",
            "compute_capability",
            "cuda_version",
            "precision",
            "workload",
            "architecture_features",
            "primary_metric",
            "metric_direction",
            "min_relative_gain",
        }
        _exact_keys(data, fields, "target")
        target_id = _string(data["id"], "target.id")
        if not _ID_RE.fullmatch(target_id):
            raise SGLangE2EError("target.id must be a safe lowercase identifier")
        runtime = _string(data["runtime"], "target.runtime").lower()
        if runtime != "sglang":
            raise SGLangE2EError("target.runtime must be 'sglang' for this contract")
        direction = _string(data["metric_direction"], "target.metric_direction")
        if direction not in METRIC_DIRECTIONS:
            raise SGLangE2EError(
                f"target.metric_direction must be one of {sorted(METRIC_DIRECTIONS)}"
            )
        features = _string_list(data["architecture_features"], "target.architecture_features")
        model_revision = _string(data["model_revision"], "target.model_revision")
        if not _HEX40_RE.fullmatch(model_revision):
            raise SGLangE2EError(
                "target.model_revision must be an immutable lowercase 40-hex commit"
            )
        weights_identity = _string(data["weights_identity"], "target.weights_identity")
        if not _IDENTITY_RE.fullmatch(weights_identity):
            raise SGLangE2EError(
                "target.weights_identity must be git:<40-hex>, sha256:<64-hex>, "
                "or manifest-sha256:<64-hex>"
            )
        runtime_revision = _string(data["runtime_revision"], "target.runtime_revision")
        if not _HEX40_RE.fullmatch(runtime_revision):
            raise SGLangE2EError(
                "target.runtime_revision must be an immutable lowercase 40-hex commit"
            )
        workload = _string(data["workload"], "target.workload")
        if not _WORKLOAD_RE.fullmatch(workload):
            raise SGLangE2EError(
                "target.workload must be <id>@sha256:<64-hex>"
            )
        return cls(
            target_id=target_id,
            model=_string(data["model"], "target.model"),
            model_revision=model_revision,
            weights_identity=weights_identity,
            runtime=runtime,
            runtime_revision=runtime_revision,
            accelerator=_string(data["accelerator"], "target.accelerator"),
            accelerator_count=_positive_int(
                data["accelerator_count"], "target.accelerator_count", maximum=1024
            ),
            compute_capability=_string(data["compute_capability"], "target.compute_capability"),
            cuda_version=_string(data["cuda_version"], "target.cuda_version"),
            precision=_string(data["precision"], "target.precision"),
            workload=workload,
            architecture_features=features,
            primary_metric=_string(data["primary_metric"], "target.primary_metric"),
            metric_direction=direction,
            min_relative_gain=_positive_number(
                data["min_relative_gain"], "target.min_relative_gain", maximum=10.0
            ),
        )

    def discovery_target(self) -> DiscoveryTarget:
        return DiscoveryTarget(
            model=self.model,
            model_revision=self.model_revision,
            runtime=self.runtime,
            runtime_revision=self.runtime_revision,
            accelerator=self.accelerator,
            accelerator_count=self.accelerator_count,
            hardware_features=(
                f"compute-capability={self.compute_capability}",
            ),
            software_stack=(f"cuda={self.cuda_version}",),
            precision=self.precision,
            workload=self.workload,
            architecture_features=self.architecture_features,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.target_id,
            "model": self.model,
            "model_revision": self.model_revision,
            "weights_identity": self.weights_identity,
            "runtime": self.runtime,
            "runtime_revision": self.runtime_revision,
            "accelerator": self.accelerator,
            "accelerator_count": self.accelerator_count,
            "compute_capability": self.compute_capability,
            "cuda_version": self.cuda_version,
            "precision": self.precision,
            "workload": self.workload,
            "architecture_features": list(self.architecture_features),
            "primary_metric": self.primary_metric,
            "metric_direction": self.metric_direction,
            "min_relative_gain": self.min_relative_gain,
        }


@dataclass(frozen=True)
class RepositoryPin:
    name: str
    role: str
    variant: str
    root: str
    base_revision: str
    revision: str
    allowed_change_paths: tuple[str, ...]
    discovery_candidate_id: str

    @classmethod
    def from_dict(cls, value: Any, *, index: int) -> "RepositoryPin":
        label = f"repositories[{index}]"
        data = _mapping(value, label)
        fields = {
            "name",
            "role",
            "variant",
            "root",
            "base_revision",
            "revision",
            "allowed_change_paths",
            "discovery_candidate_id",
        }
        _exact_keys(data, fields, label)
        name = _string(data["name"], f"{label}.name")
        if not _ID_RE.fullmatch(name):
            raise SGLangE2EError(f"{label}.name must be a safe lowercase identifier")
        role = _string(data["role"], f"{label}.role")
        if role not in REPOSITORY_ROLES:
            raise SGLangE2EError(f"{label}.role must be one of {sorted(REPOSITORY_ROLES)}")
        variant = _string(data["variant"], f"{label}.variant")
        if variant not in REPOSITORY_VARIANTS:
            raise SGLangE2EError(
                f"{label}.variant must be one of {sorted(REPOSITORY_VARIANTS)}"
            )
        base = _string(data["base_revision"], f"{label}.base_revision")
        revision = _string(data["revision"], f"{label}.revision")
        if not _HEX40_RE.fullmatch(base) or not _HEX40_RE.fullmatch(revision):
            raise SGLangE2EError(f"{label} revisions must be lowercase 40-hex commits")
        raw_paths = _string_list(data["allowed_change_paths"], f"{label}.allowed_change_paths")
        paths = tuple(
            _relative_path(path, f"{label}.allowed_change_paths[{i}]")
            for i, path in enumerate(raw_paths)
        )
        candidate_id = _string(
            data["discovery_candidate_id"],
            f"{label}.discovery_candidate_id",
            allow_empty=True,
        )
        if candidate_id and not _ID_RE.fullmatch(candidate_id):
            raise SGLangE2EError(f"{label}.discovery_candidate_id is invalid")
        return cls(
            name=name,
            role=role,
            variant=variant,
            root=str(_canonical_path(data["root"], f"{label}.root", kind="directory")),
            base_revision=base,
            revision=revision,
            allowed_change_paths=paths,
            discovery_candidate_id=candidate_id,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "role": self.role,
            "variant": self.variant,
            "root": self.root,
            "base_revision": self.base_revision,
            "revision": self.revision,
            "allowed_change_paths": list(self.allowed_change_paths),
            "discovery_candidate_id": self.discovery_candidate_id,
        }


@dataclass(frozen=True)
class CommandSpec:
    argv: tuple[str, ...]
    cwd: str
    env: tuple[tuple[str, str], ...]
    inherit_env: tuple[str, ...]
    timeout_seconds: float

    @classmethod
    def from_dict(cls, value: Any, *, label: str) -> "CommandSpec":
        data = _mapping(value, label)
        _exact_keys(data, {"argv", "cwd", "env", "inherit_env", "timeout_seconds"}, label)
        argv = _string_list(data["argv"], f"{label}.argv", allow_empty=False)
        executable = _canonical_path(argv[0], f"{label}.argv[0]", kind="executable")
        if executable.name in _SHELLS:
            raise SGLangE2EError(f"{label} must use direct argv, not a shell interpreter")
        environment = _mapping(data["env"], f"{label}.env")
        pairs: list[tuple[str, str]] = []
        for key, raw in environment.items():
            name = _string(key, f"{label}.env key")
            if not _ENV_RE.fullmatch(name):
                raise SGLangE2EError(f"{label}.env contains an invalid name: {name!r}")
            if any(marker in name.upper() for marker in _SECRET_MARKERS):
                raise SGLangE2EError(
                    f"{label}.env must not serialize secrets; inherit {name!r} by name"
                )
            if name in _RUNNER_ENV:
                raise SGLangE2EError(f"{label}.env may not override runner field {name}")
            pairs.append((name, _string(raw, f"{label}.env.{name}", allow_empty=True)))
        inherited = _string_list(data["inherit_env"], f"{label}.inherit_env")
        for name in inherited:
            if not _ENV_RE.fullmatch(name):
                raise SGLangE2EError(f"{label}.inherit_env contains invalid name {name!r}")
            if name in _RUNNER_ENV:
                raise SGLangE2EError(
                    f"{label}.inherit_env may not override runner field {name}"
                )
        if set(inherited) & {name for name, _ in pairs}:
            raise SGLangE2EError(f"{label}: env and inherit_env overlap")
        return cls(
            argv=(str(executable), *argv[1:]),
            cwd=str(_canonical_path(data["cwd"], f"{label}.cwd", kind="directory")),
            env=tuple(sorted(pairs)),
            inherit_env=inherited,
            timeout_seconds=_positive_number(
                data["timeout_seconds"], f"{label}.timeout_seconds", maximum=86400.0
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "cwd": self.cwd,
            "env": dict(self.env),
            "inherit_env": list(self.inherit_env),
            "timeout_seconds": self.timeout_seconds,
        }


@dataclass(frozen=True)
class ModuleAssertion:
    module: str
    expected_root: str
    expected_version: str

    @classmethod
    def from_dict(cls, value: Any, *, label: str) -> "ModuleAssertion":
        data = _mapping(value, label)
        _exact_keys(data, {"module", "expected_root", "expected_version"}, label)
        module = _string(data["module"], f"{label}.module")
        if not _MODULE_RE.fullmatch(module):
            raise SGLangE2EError(f"{label}.module is invalid")
        return cls(
            module=module,
            expected_root=str(
                _canonical_path(data["expected_root"], f"{label}.expected_root", kind="directory")
            ),
            expected_version=_string(
                data["expected_version"], f"{label}.expected_version", allow_empty=True
            ),
        )

    def to_dict(self) -> dict[str, str]:
        return {
            "module": self.module,
            "expected_root": self.expected_root,
            "expected_version": self.expected_version,
        }


@dataclass(frozen=True)
class ServerSpec:
    python_executable: str
    command: CommandSpec
    health_url: str
    ready_timeout_seconds: float
    shutdown_timeout_seconds: float
    import_assertions: tuple[ModuleAssertion, ...]
    artifact_pins: tuple[FilePin, ...]

    @classmethod
    def from_dict(cls, value: Any, *, label: str) -> "ServerSpec":
        data = _mapping(value, label)
        fields = {
            "python_executable",
            "command",
            "health_url",
            "ready_timeout_seconds",
            "shutdown_timeout_seconds",
            "import_assertions",
            "artifact_pins",
        }
        _exact_keys(data, fields, label)
        python = _canonical_path(
            data["python_executable"], f"{label}.python_executable", kind="executable"
        )
        command = CommandSpec.from_dict(data["command"], label=f"{label}.command")
        if command.argv[0] != str(python):
            raise SGLangE2EError(f"{label}.command must start with python_executable")
        parsed = urlsplit(_string(data["health_url"], f"{label}.health_url"))
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}
            or parsed.username
            or parsed.password
            or parsed.port is None
        ):
            raise SGLangE2EError(f"{label}.health_url must be a loopback HTTP URL with a port")
        raw_assertions = data["import_assertions"]
        if not isinstance(raw_assertions, list) or not raw_assertions:
            raise SGLangE2EError(f"{label}.import_assertions must be a non-empty list")
        assertions = tuple(
            ModuleAssertion.from_dict(item, label=f"{label}.import_assertions[{index}]")
            for index, item in enumerate(raw_assertions)
        )
        modules = [assertion.module for assertion in assertions]
        if "sglang" not in modules:
            raise SGLangE2EError(f"{label} must assert the imported sglang source root")
        if len(modules) != len(set(modules)):
            raise SGLangE2EError(f"{label}.import_assertions contains a duplicate module")
        raw_pins = data["artifact_pins"]
        if not isinstance(raw_pins, list):
            raise SGLangE2EError(f"{label}.artifact_pins must be a list")
        pins = tuple(
            FilePin.from_dict(item, label=f"{label}.artifact_pins[{index}]")
            for index, item in enumerate(raw_pins)
        )
        return cls(
            python_executable=str(python),
            command=command,
            health_url=parsed.geturl(),
            ready_timeout_seconds=_positive_number(
                data["ready_timeout_seconds"], f"{label}.ready_timeout_seconds", maximum=7200.0
            ),
            shutdown_timeout_seconds=_positive_number(
                data["shutdown_timeout_seconds"],
                f"{label}.shutdown_timeout_seconds",
                maximum=600.0,
            ),
            import_assertions=assertions,
            artifact_pins=pins,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "python_executable": self.python_executable,
            "command": self.command.to_dict(),
            "health_url": self.health_url,
            "ready_timeout_seconds": self.ready_timeout_seconds,
            "shutdown_timeout_seconds": self.shutdown_timeout_seconds,
            "import_assertions": [item.to_dict() for item in self.import_assertions],
            "artifact_pins": [item.to_dict() for item in self.artifact_pins],
        }


@dataclass(frozen=True)
class BenchmarkSpec:
    command: CommandSpec
    repeats: int
    metric_key: str
    correctness_key: str

    @classmethod
    def from_dict(cls, value: Any) -> "BenchmarkSpec":
        data = _mapping(value, "benchmark")
        _exact_keys(data, {"command", "repeats", "metric_key", "correctness_key"}, "benchmark")
        metric = _string(data["metric_key"], "benchmark.metric_key")
        correctness = _string(data["correctness_key"], "benchmark.correctness_key")
        if not _KEY_RE.fullmatch(metric) or not _KEY_RE.fullmatch(correctness):
            raise SGLangE2EError("benchmark result keys are invalid")
        return cls(
            command=CommandSpec.from_dict(data["command"], label="benchmark.command"),
            repeats=_positive_int(data["repeats"], "benchmark.repeats", maximum=100),
            metric_key=metric,
            correctness_key=correctness,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command.to_dict(),
            "repeats": self.repeats,
            "metric_key": self.metric_key,
            "correctness_key": self.correctness_key,
        }


@dataclass(frozen=True)
class SGLangE2EManifest:
    target: TargetSpec
    optimization_intake: FilePin
    repositories: tuple[RepositoryPin, ...]
    baseline: ServerSpec
    candidate: ServerSpec
    gate: CommandSpec
    negative_control: CommandSpec
    benchmark: BenchmarkSpec

    @classmethod
    def from_dict(cls, value: Any) -> "SGLangE2EManifest":
        data = _mapping(value, "manifest")
        fields = {
            "schema_version",
            "kind",
            "target",
            "optimization_intake",
            "repositories",
            "runtimes",
            "gate",
            "negative_control",
            "benchmark",
        }
        _exact_keys(data, fields, "manifest")
        if data["schema_version"] != SCHEMA_VERSION or data["kind"] != MANIFEST_KIND:
            raise SGLangE2EError("unsupported SGLang E2E manifest kind/version")
        raw_repositories = data["repositories"]
        if not isinstance(raw_repositories, list) or not raw_repositories:
            raise SGLangE2EError("repositories must be a non-empty list")
        repositories = tuple(
            RepositoryPin.from_dict(item, index=index)
            for index, item in enumerate(raw_repositories)
        )
        names = [repository.name for repository in repositories]
        if len(names) != len(set(names)):
            raise SGLangE2EError("repository names must be unique")
        runtimes = _mapping(data["runtimes"], "runtimes")
        _exact_keys(runtimes, {"baseline", "candidate"}, "runtimes")
        manifest = cls(
            target=TargetSpec.from_dict(data["target"]),
            optimization_intake=FilePin.from_dict(
                data["optimization_intake"], label="optimization_intake"
            ),
            repositories=repositories,
            baseline=ServerSpec.from_dict(runtimes["baseline"], label="runtimes.baseline"),
            candidate=ServerSpec.from_dict(runtimes["candidate"], label="runtimes.candidate"),
            gate=CommandSpec.from_dict(data["gate"], label="gate"),
            negative_control=CommandSpec.from_dict(
                data["negative_control"], label="negative_control"
            ),
            benchmark=BenchmarkSpec.from_dict(data["benchmark"]),
        )
        manifest._validate_relationships()
        return manifest

    def _validate_relationships(self) -> None:
        runtime_repositories = [
            repository for repository in self.repositories if repository.role == "runtime"
        ]
        by_variant = {
            variant: [
                repository
                for repository in runtime_repositories
                if repository.variant == variant
            ]
            for variant in ("baseline", "candidate")
        }
        for variant, repositories in by_variant.items():
            if len(repositories) != 1:
                raise SGLangE2EError(
                    f"repositories must contain exactly one {variant} runtime pin"
                )
        baseline_repo = by_variant["baseline"][0]
        candidate_repo = by_variant["candidate"][0]
        if baseline_repo.revision != self.target.runtime_revision:
            raise SGLangE2EError(
                "target.runtime_revision must equal the baseline runtime revision"
            )
        if baseline_repo.base_revision != baseline_repo.revision:
            raise SGLangE2EError("baseline runtime must not differ from its base revision")
        if candidate_repo.base_revision != baseline_repo.revision:
            raise SGLangE2EError(
                "candidate runtime must diff from the exact baseline runtime revision"
            )
        if (
            baseline_repo.root == candidate_repo.root
            and baseline_repo.revision != candidate_repo.revision
        ):
            raise SGLangE2EError(
                "different baseline/candidate runtime revisions require separate worktrees"
            )
        intake = self.load_optimization_intake()
        if intake.target != self.target.discovery_target():
            raise SGLangE2EError("optimization intake target does not match the E2E target")
        admitted = intake.admitted
        for repository in self.repositories:
            if not repository.discovery_candidate_id:
                continue
            candidate = admitted.get(repository.discovery_candidate_id)
            if candidate is None:
                raise SGLangE2EError(
                    f"repository {repository.name!r} references a candidate not admitted for trial"
                )
            if candidate.revision != repository.revision:
                raise SGLangE2EError(
                    f"repository {repository.name!r} revision differs from optimization intake"
                )
            if candidate.role != repository.role:
                raise SGLangE2EError(
                    f"repository {repository.name!r} role differs from optimization intake"
                )

    def load_optimization_intake(self) -> OptimizationIntake:
        self.optimization_intake.verify()
        try:
            return load_intake(
                self.optimization_intake.path,
                expected_sha256=self.optimization_intake.sha256,
            )
        except OptimizationIntakeError as exc:
            raise SGLangE2EError(str(exc)) from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": MANIFEST_KIND,
            "target": self.target.to_dict(),
            "optimization_intake": self.optimization_intake.to_dict(),
            "repositories": [repository.to_dict() for repository in self.repositories],
            "runtimes": {
                "baseline": self.baseline.to_dict(),
                "candidate": self.candidate.to_dict(),
            },
            "gate": self.gate.to_dict(),
            "negative_control": self.negative_control.to_dict(),
            "benchmark": self.benchmark.to_dict(),
        }


def canonical_manifest_bytes(manifest: SGLangE2EManifest) -> bytes:
    return canonical_json_bytes(manifest.to_dict())


def manifest_sha256(manifest: SGLangE2EManifest) -> str:
    return hashlib.sha256(canonical_manifest_bytes(manifest)).hexdigest()


def load_manifest(
    path: str | Path,
    *,
    expected_sha256: str | None = None,
    require_canonical: bool = True,
) -> SGLangE2EManifest:
    source = Path(path)
    raw = source.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual != expected_sha256:
        raise SGLangE2EError(f"manifest SHA-256 mismatch: {actual} != {expected_sha256}")
    try:
        data = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SGLangE2EError(f"invalid manifest JSON: {source}") from exc
    manifest = SGLangE2EManifest.from_dict(data)
    if require_canonical and raw != canonical_manifest_bytes(manifest):
        raise SGLangE2EError("SGLang E2E manifest is not canonical JSON")
    return manifest


def write_manifest(path: str | Path, manifest: SGLangE2EManifest) -> str:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise SGLangE2EError(f"refusing to overwrite manifest: {destination}")
    content = canonical_manifest_bytes(manifest)
    fd, temporary = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return hashlib.sha256(content).hexdigest()


def command_environment(
    command: CommandSpec,
    *,
    variant: str,
    environ: Mapping[str, str] | None = None,
) -> dict[str, str]:
    source = os.environ if environ is None else environ
    environment = {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "PYTHONHASHSEED": "0",
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "ENGINETAILOR_RUNTIME_VARIANT": variant,
    }
    for name in command.inherit_env:
        if name not in source:
            raise SGLangE2EError(f"required inherited environment variable is missing: {name}")
        environment[name] = source[name]
    environment.update(dict(command.env))
    return environment


def _git_environment() -> dict[str, str]:
    return {
        "PATH": os.defpath,
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
    }


def _git(git: str, repository: RepositoryPin, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            git,
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "core.fsmonitor=false",
            "-C",
            repository.root,
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_git_environment(),
    )


def _git_value(git: str, repository: RepositoryPin, *args: str) -> str:
    result = _git(git, repository, *args)
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[:400]
        raise SGLangE2EError(f"{repository.name}: Git probe failed: {detail}")
    return result.stdout.strip()


_IMPORT_PROBE = r"""
import importlib, json, pathlib, sys
module = importlib.import_module(sys.argv[1])
origin = getattr(module, "__file__", None)
if not origin:
    raise SystemExit("module has no __file__")
print(json.dumps({
    "origin": str(pathlib.Path(origin).resolve()),
    "version": str(getattr(module, "__version__", "")),
}, sort_keys=True))
""".strip()


def _probe_import(
    server: ServerSpec,
    assertion: ModuleAssertion,
    *,
    variant: str,
    environ: Mapping[str, str] | None,
) -> dict[str, str]:
    result = subprocess.run(
        [server.python_executable, "-c", _IMPORT_PROBE, assertion.module],
        cwd=server.command.cwd,
        env=command_environment(server.command, variant=variant, environ=environ),
        capture_output=True,
        text=True,
        check=False,
        timeout=min(server.command.timeout_seconds, 120.0),
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip()[:400]
        raise SGLangE2EError(f"{variant}: cannot import {assertion.module}: {detail}")
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        origin = Path(payload["origin"]).resolve(strict=True)
    except (IndexError, KeyError, OSError, json.JSONDecodeError) as exc:
        raise SGLangE2EError(f"{variant}: invalid import probe for {assertion.module}") from exc
    expected = Path(assertion.expected_root)
    try:
        origin.relative_to(expected)
    except ValueError as exc:
        raise SGLangE2EError(
            f"{variant}: {assertion.module} imported from {origin}, expected under {expected}"
        ) from exc
    version = str(payload.get("version", ""))
    if assertion.expected_version and version != assertion.expected_version:
        raise SGLangE2EError(
            f"{variant}: {assertion.module} version {version!r} != {assertion.expected_version!r}"
        )
    return {"module": assertion.module, "origin": str(origin), "version": version}


def preflight_manifest(
    manifest: SGLangE2EManifest,
    *,
    environ: Mapping[str, str] | None = None,
    git_executable: str | None = None,
) -> dict[str, Any]:
    """Verify source, imports, DSOs, and the advisory snapshot without mutation."""
    git_candidate = git_executable or shutil.which("git", path=os.defpath)
    if not git_candidate:
        raise SGLangE2EError("Git executable not found")
    git = str(Path(git_candidate).resolve(strict=True))
    repository_receipts = []
    for repository in manifest.repositories:
        top = Path(
            _git_value(git, repository, "rev-parse", "--path-format=absolute", "--show-toplevel")
        ).resolve(strict=True)
        if top != Path(repository.root):
            raise SGLangE2EError(f"{repository.name}: root is not the exact Git top-level")
        head = _git_value(git, repository, "rev-parse", "--verify", "HEAD^{commit}")
        if head != repository.revision:
            raise SGLangE2EError(
                f"{repository.name}: HEAD {head} != pinned revision {repository.revision}"
            )
        base = _git_value(
            git, repository, "rev-parse", "--verify", f"{repository.base_revision}^{{commit}}"
        )
        if base != repository.base_revision:
            raise SGLangE2EError(f"{repository.name}: base revision is not exact")
        ancestor = _git(
            git,
            repository,
            "merge-base",
            "--is-ancestor",
            repository.base_revision,
            repository.revision,
        )
        if ancestor.returncode != 0:
            raise SGLangE2EError(
                f"{repository.name}: revision is not descended from its pinned base"
            )
        status = _git_value(git, repository, "status", "--porcelain=v1", "--untracked-files=all")
        if status:
            raise SGLangE2EError(f"{repository.name}: worktree must be clean")
        changed_raw = subprocess.run(
            [
                git,
                "-c",
                "core.hooksPath=/dev/null",
                "-C",
                repository.root,
                "diff",
                "--no-ext-diff",
                "--no-textconv",
                "--name-only",
                "-z",
                repository.base_revision,
                repository.revision,
                "--",
            ],
            capture_output=True,
            check=False,
            env=_git_environment(),
        )
        if changed_raw.returncode != 0:
            raise SGLangE2EError(f"{repository.name}: cannot inspect committed source diff")
        try:
            changed = tuple(
                item.decode("utf-8")
                for item in changed_raw.stdout.split(b"\0")
                if item
            )
        except UnicodeDecodeError as exc:
            raise SGLangE2EError(f"{repository.name}: non-UTF-8 changed path") from exc
        forbidden = sorted(set(changed) - set(repository.allowed_change_paths))
        if forbidden:
            raise SGLangE2EError(
                f"{repository.name}: changed paths outside contract: {', '.join(forbidden)}"
            )
        repository_receipts.append(
            {
                "name": repository.name,
                "role": repository.role,
                "variant": repository.variant,
                "root": repository.root,
                "base_revision": repository.base_revision,
                "revision": repository.revision,
                "changed_paths": list(changed),
            }
        )

    import_receipts: dict[str, list[dict[str, str]]] = {}
    for variant, server in (("baseline", manifest.baseline), ("candidate", manifest.candidate)):
        for pin in server.artifact_pins:
            pin.verify()
        import_receipts[variant] = [
            _probe_import(server, assertion, variant=variant, environ=environ)
            for assertion in server.import_assertions
        ]

    intake = manifest.load_optimization_intake()
    core = {
        "kind": "enginetailor.sglang-e2e-preflight",
        "schema_version": 2,
        "target_id": manifest.target.target_id,
        "manifest_sha256": manifest_sha256(manifest),
        "optimization_intake": {
            "sha256": manifest.optimization_intake.sha256,
            "reviewed_at": intake.reviewed_at,
            "snapshot_stages": [item.stage for item in intake.snapshots],
            "candidate_count": len(intake.candidates),
            "admitted_for_trial": sorted(intake.admitted),
        },
        "repositories": repository_receipts,
        "imports": import_receipts,
    }
    return {**core, "preflight_sha256": hashlib.sha256(canonical_json_bytes(core)).hexdigest()}
