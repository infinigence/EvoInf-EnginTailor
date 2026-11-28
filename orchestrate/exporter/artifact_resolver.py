"""Catalog resolver for pre-materialized, signed local Engine Capsules."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from enginetailor.artifacts.capsule import CapsuleCatalogEntry
from enginetailor.artifacts.release_index import (
    MappingSignedReleaseStatementResolver,
    ReleaseIndexError,
    SignedReleaseStatementResolver,
)
from enginetailor.artifacts.supply_chain import SignedSupplyChainStatement
from enginetailor.control_plane.deployment import (
    CapsuleArtifactResolver,
    DeploymentControlError,
)
from enginetailor.runtime.host import CapsuleLoadSpec

from .artifact_materializer import SignedOciArtifactMaterializer
from .contract import ExportError
from .supply_chain import (
    read_signed_supply_chain,
    resolve_signed_capsule,
    resolve_signed_provider_capsule,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

_PROVIDER_STATEMENT = Path("payload/config/provider-plugin.json")


def _regular_file(path: str | Path, *, label: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise DeploymentControlError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise DeploymentControlError(f"{label} is not a regular file: {resolved}")
    return resolved


def _regular_directory(path: str | Path, *, label: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise DeploymentControlError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise DeploymentControlError(
            f"{label} is not a regular directory: {resolved}"
        )
    return resolved


def _oci_uri(signed: SignedSupplyChainStatement) -> str:
    provenance = signed.statement.provenance
    if provenance is None:
        raise DeploymentControlError(
            "Catalog deployment requires V2 supply-chain provenance"
        )
    return (
        f"oci://{provenance.image_reference}@{signed.statement.oci_digest}"
    )


@dataclass(frozen=True)
class LocalSignedCapsuleArtifact:
    """Operator-owned local material for one immutable Catalog entry."""

    capsule: Path
    model_dir: Path
    statement: Path
    wheelhouse: Path

    def __post_init__(self) -> None:
        for name in ("capsule", "model_dir", "statement", "wheelhouse"):
            if not isinstance(getattr(self, name), Path):
                raise TypeError(f"{name} must be a pathlib.Path")


class LocalSignedArtifactResolver(CapsuleArtifactResolver):
    """Resolve explicit local artifacts under external release trust roots.

    This resolver deliberately does not pull, install, or discover ambient
    artifacts. An operator materializes each release and registers its exact
    paths. Every resolve reopens and verifies the statement, Capsule, runtime
    wheelhouse, Catalog URI, and optional embedded Provider package.
    """

    def __init__(
        self,
        *,
        artifacts: Mapping[str, LocalSignedCapsuleArtifact],
        capsule_trust_store: Mapping[str, Ed25519PublicKey],
        provider_plugin_trust_store: Mapping[str, Ed25519PublicKey] | None = None,
    ) -> None:
        if not isinstance(artifacts, Mapping) or any(
            not isinstance(capsule_id, str)
            or not capsule_id.strip()
            or not isinstance(artifact, LocalSignedCapsuleArtifact)
            for capsule_id, artifact in artifacts.items()
        ):
            raise TypeError("artifacts must map Capsule ids to local signed artifacts")
        if not isinstance(capsule_trust_store, Mapping) or not capsule_trust_store:
            raise TypeError("capsule_trust_store must be a non-empty mapping")
        if provider_plugin_trust_store is not None and not isinstance(
            provider_plugin_trust_store,
            Mapping,
        ):
            raise TypeError("provider_plugin_trust_store must be a mapping or null")
        self._artifacts = dict(artifacts)
        self._capsule_trust_store = dict(capsule_trust_store)
        self._provider_plugin_trust_store = dict(
            provider_plugin_trust_store or {}
        )

    def resolve(self, entry: CapsuleCatalogEntry) -> CapsuleLoadSpec:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        capsule_id = entry.descriptor.capsule_id
        try:
            artifact = self._artifacts[capsule_id]
        except KeyError as exc:
            raise DeploymentControlError(
                f"no local artifact is registered for Capsule: {capsule_id}"
            ) from exc

        capsule = _regular_directory(artifact.capsule, label="Capsule artifact")
        model_dir = _regular_directory(artifact.model_dir, label="model directory")
        statement_path = _regular_file(
            artifact.statement,
            label="Capsule supply-chain statement",
        )
        wheelhouse = _regular_directory(
            artifact.wheelhouse,
            label="Capsule wheelhouse",
        )
        try:
            signed = read_signed_supply_chain(statement_path)
            if signed.statement.descriptor != entry.descriptor:
                raise DeploymentControlError(
                    "Catalog descriptor differs from the signed local artifact"
                )
            expected_uri = _oci_uri(signed)
            if entry.uri != expected_uri:
                raise DeploymentControlError(
                    "Catalog URI differs from signed OCI provenance: "
                    f"expected {expected_uri}"
                )
            provider_statement = capsule / _PROVIDER_STATEMENT
            if provider_statement.exists():
                if not self._provider_plugin_trust_store:
                    raise DeploymentControlError(
                        "Provider Capsule requires a non-empty plugin trust store"
                    )
                load_spec, _bootstrap = resolve_signed_provider_capsule(
                    capsule,
                    model_dir=model_dir,
                    signed=signed,
                    wheelhouse=wheelhouse,
                    trust_store=self._capsule_trust_store,
                    plugin_trust_store=self._provider_plugin_trust_store,
                )
            else:
                load_spec = resolve_signed_capsule(
                    capsule,
                    model_dir=model_dir,
                    signed=signed,
                    wheelhouse=wheelhouse,
                    trust_store=self._capsule_trust_store,
                )
        except ExportError as exc:
            raise DeploymentControlError(
                f"signed local artifact resolution failed: {exc}"
            ) from exc
        if load_spec.descriptor != entry.descriptor:
            raise DeploymentControlError(
                "resolved Capsule descriptor differs from the Catalog entry"
            )
        return load_spec


class OciSignedArtifactResolver(CapsuleArtifactResolver):
    """Resolve Catalog entries through a digest-pinned verified OCI cache."""

    def __init__(
        self,
        *,
        model_dirs: Mapping[str, Path],
        materializer: SignedOciArtifactMaterializer,
        capsule_trust_store: Mapping[str, Ed25519PublicKey],
        provider_plugin_trust_store: Mapping[str, Ed25519PublicKey] | None = None,
        releases: Mapping[str, SignedSupplyChainStatement] | None = None,
        release_resolver: SignedReleaseStatementResolver | None = None,
    ) -> None:
        if not isinstance(model_dirs, Mapping) or any(
            not isinstance(capsule_id, str) or not isinstance(path, Path)
            for capsule_id, path in model_dirs.items()
        ):
            raise TypeError("model_dirs must map Capsule ids to pathlib.Paths")
        if not isinstance(materializer, SignedOciArtifactMaterializer):
            raise TypeError("materializer must be a SignedOciArtifactMaterializer")
        if not isinstance(capsule_trust_store, Mapping) or not capsule_trust_store:
            raise TypeError("capsule_trust_store must be a non-empty mapping")
        if provider_plugin_trust_store is not None and not isinstance(
            provider_plugin_trust_store,
            Mapping,
        ):
            raise TypeError("provider_plugin_trust_store must be a mapping or null")
        if (releases is None) == (release_resolver is None):
            raise ValueError("supply exactly one of releases or release_resolver")
        if releases is not None:
            mapping_release_resolver = MappingSignedReleaseStatementResolver(
                releases,
                trust_store=capsule_trust_store,
            )
            if set(releases) != set(model_dirs):
                raise ValueError(
                    "releases and model_dirs must contain the same Capsule ids"
                )
            selected_release_resolver: SignedReleaseStatementResolver = (
                mapping_release_resolver
            )
        else:
            assert release_resolver is not None
            if not isinstance(release_resolver, SignedReleaseStatementResolver):
                raise TypeError(
                    "release_resolver must implement SignedReleaseStatementResolver"
                )
            selected_release_resolver = release_resolver
        self._model_dirs = dict(model_dirs)
        self._materializer = materializer
        self._release_resolver = selected_release_resolver
        self._capsule_trust_store = dict(capsule_trust_store)
        self._provider_plugin_trust_store = dict(
            provider_plugin_trust_store or {}
        )

    def resolve(self, entry: CapsuleCatalogEntry) -> CapsuleLoadSpec:
        if not isinstance(entry, CapsuleCatalogEntry):
            raise TypeError("entry must be a CapsuleCatalogEntry")
        capsule_id = entry.descriptor.capsule_id
        try:
            model_dir = self._model_dirs[capsule_id]
        except KeyError as exc:
            raise DeploymentControlError(
                f"no model directory is registered for Capsule: {capsule_id}"
            ) from exc
        try:
            signed = self._release_resolver.resolve(entry)
            materialized = self._materializer.materialize(signed)
        except ReleaseIndexError as exc:
            raise DeploymentControlError(
                f"signed release discovery failed: {exc}"
            ) from exc
        except ExportError as exc:
            raise DeploymentControlError(
                f"OCI artifact materialization failed: {exc}"
            ) from exc
        local = LocalSignedArtifactResolver(
            artifacts={
                capsule_id: LocalSignedCapsuleArtifact(
                    capsule=materialized.capsule,
                    model_dir=model_dir,
                    statement=materialized.statement,
                    wheelhouse=materialized.wheelhouse,
                )
            },
            capsule_trust_store=self._capsule_trust_store,
            provider_plugin_trust_store=self._provider_plugin_trust_store,
        )
        return local.resolve(entry)


__all__ = [
    "LocalSignedArtifactResolver",
    "LocalSignedCapsuleArtifact",
    "OciSignedArtifactResolver",
]
