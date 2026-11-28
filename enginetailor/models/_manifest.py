"""Declarative per-family registration, read by the control plane.

Each ``enginetailor/models/<family>/family.py`` exports a module-level
``MANIFEST`` (a :class:`FamilyManifest`).  It declares everything the control
plane otherwise hard-codes for that family:

* ``gates``            module -> :class:`GateCapability` (acceptance authority),
* ``oracles``          module path -> frozen function names (the guard spec),
* ``protected_paths``  extra whole-file protected paths (change policy),
* ``model_family``     the runtime registry name and how to load it,
* ``exporter_profiles`` runtime source closures (only for exportable families).

Adding a model family is then one package plus its target: the gate registry,
oracle guard, change policy, exporter and runtime registry all read these
manifests rather than a central table.

A manifest is plain data.  Importing one must never import torch or mlx, and
the scanner itself imports only ``family.py`` under each family directory; the
fail-closed rule that an unclaimed ``../../models/<lane>/model*.py`` is a guard
violation lives where the guard reads :func:`oracle_specs`.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


@dataclass(frozen=True)
class ControlInvocation:
    argv_suffix: tuple[str, ...] = ("--negative-control",)
    expected_marker: str = "CONTROL PASS"

    def resolve(self, faithful_argv: list[str]) -> list[str]:
        return [*faithful_argv, *self.argv_suffix]


@dataclass(frozen=True)
class GateCapability:
    precisions: frozenset[str]
    allowed_flags: frozenset[str]
    value_flags: tuple[tuple[str, frozenset[str]], ...] = ()
    faithful_marker: str = "GATE PASS"
    control: ControlInvocation = ControlInvocation()
    precision_policy: str = "standard"
    max_shape_positionals: int = 1
    smoke_module: str = "enginetailor.smoke"
    # Owner-reviewed gates may be newer than an immutable existing-target seed.
    # Execute their registered module bytes from the trusted control checkout;
    # the candidate worktree remains the runtime source under test.
    trusted_entry: bool = False
    semantic_module: str | None = None
    required_flags: frozenset[str] = frozenset()
    default_timeout_seconds: int = 3600

    def __post_init__(self) -> None:
        if type(self.default_timeout_seconds) is not int or self.default_timeout_seconds <= 0:
            raise ValueError("gate timeout must be a positive integer number of seconds")
        if not self.required_flags <= self.allowed_flags:
            raise ValueError("required gate flags must be allowed")
        if self.precision_policy not in {"standard", "same_quant"}:
            raise ValueError("unsupported gate precision_policy")
        if self.semantic_module is not None and not re.fullmatch(
                r"enginetailor\.models\.[A-Za-z_][A-Za-z0-9_]*\.gate_[A-Za-z_][A-Za-z0-9_]*",
                self.semantic_module):
            raise ValueError("semantic_module must be an explicitly registered model gate adapter")
        if self.max_shape_positionals not in {0, 1}:
            raise ValueError("gate max_shape_positionals must be 0 or 1")
        value_names = [name for name, _ in self.value_flags]
        if len(value_names) != len(set(value_names)) or any(
            name not in self.allowed_flags or not values for name, values in self.value_flags
        ):
            raise ValueError("value_flags must name distinct allowed flags with values")
        if self.precision_policy == "same_quant":
            if len(self.precisions) != 1 or self.precisions & {"bf16", "fp8"}:
                raise ValueError(
                    "precision_policy=same_quant requires one explicit quant format"
                )
            if "--fp8-baseline-attr" in self.allowed_flags:
                raise ValueError(
                    "same-quant gates cannot accept --fp8-baseline-attr"
                )
        # A gate lives either directly under ``enginetailor`` (substrate-level) or inside
        # exactly one model lane (``enginetailor.models.<lane>.<module>``). Deeper paths
        # stay rejected so a gate cannot hide behind an arbitrary import chain.
        if not re.fullmatch(
            r"enginetailor\.(?:models\.[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*",
            self.smoke_module,
        ):
            raise ValueError("smoke_module must be an enginetailor or enginetailor.models.<lane> module")


@dataclass(frozen=True)
class ModelFamilySpec:
    """How the Runtime Host loads one family's model (``module:attribute``)."""

    name: str
    loader: str


@dataclass(frozen=True)
class ExporterProfile:
    """One exportable runtime's reviewed source closure and identity."""

    name: str
    arch: str
    source_files: tuple[str, ...]
    required_distributions: tuple[str, ...]
    observed_distributions: tuple[str, ...]
    source_swiglu_distributions: tuple[str, ...]
    capabilities: tuple[str, ...]
    gate_modules: tuple[str, ...]
    model_types: tuple[str, ...]
    execution_mode: str = "local-engine"
    model_module: str | None = None
    plan_module: str | None = None
    # Extraction-era legacy handling: when ``target_adapter`` is absent from an
    # old source commit, drop ``pre_extraction_sources`` from the closure.
    target_adapter: str | None = None
    pre_extraction_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class FamilyManifest:
    name: str
    gates: tuple[tuple[str, GateCapability], ...] = ()
    oracles: tuple[tuple[str, tuple[str, ...]], ...] = ()
    protected_paths: tuple[str, ...] = ()
    model_family: ModelFamilySpec | None = None
    exporter_profiles: tuple[ExporterProfile, ...] = ()


def models_dir() -> Path:
    return Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def family_manifests() -> tuple[FamilyManifest, ...]:
    """Import ``enginetailor/models/*/family.py`` and return their manifests."""
    discovered: list[FamilyManifest] = []
    for path in sorted(models_dir().glob("*/family.py")):
        name = path.parent.name
        module = importlib.import_module(f"enginetailor.models.{name}.family")
        manifest = getattr(module, "MANIFEST", None)
        if not isinstance(manifest, FamilyManifest) or manifest.name != name:
            raise ValueError(
                f"{path} must export a FamilyManifest named {name!r}"
            )
        discovered.append(manifest)
    return tuple(discovered)


def gates() -> dict[str, GateCapability]:
    registered: dict[str, GateCapability] = {}
    for manifest in family_manifests():
        for module, capability in manifest.gates:
            if module in registered:
                raise ValueError(f"{module!r} is registered by more than one family")
            registered[module] = capability
    return registered


def oracle_specs() -> dict[str, list[str]]:
    specs: dict[str, list[str]] = {}
    for manifest in family_manifests():
        for path, names in manifest.oracles:
            if path in specs:
                raise ValueError(f"oracle {path!r} is claimed by more than one family")
            specs[path] = list(names)
    return specs


def protected_paths() -> tuple[str, ...]:
    return tuple(path for m in family_manifests() for path in m.protected_paths)


def model_families() -> tuple[ModelFamilySpec, ...]:
    return tuple(m.model_family for m in family_manifests() if m.model_family)


def exporter_profiles() -> tuple[ExporterProfile, ...]:
    return tuple(
        profile for m in family_manifests() for profile in m.exporter_profiles
    )
