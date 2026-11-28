"""Digest-pinned OCI materialization into a verified local artifact cache."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from enginetailor.artifacts.supply_chain import (
    SignedSupplyChainStatement,
    SupplyChainError,
    verify_supply_chain_statement,
)

from .common import atomic_directory
from .contract import ExportError
from .supply_chain import verify_capsule_supply_chain

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

_DIGEST = re.compile(r"sha256:([0-9a-f]{64})\Z")
_CACHE_COMPONENT = re.compile(r"[0-9a-f]{64}\Z")
_CAPSULE_PATH = Path("capsule")
_WHEELHOUSE_PATH = Path("wheelhouse")
_STATEMENT_PATH = Path("supply-chain.signed.json")


def _detail(output: str | None) -> str:
    value = (output or "").strip()
    return value[-2000:] if len(value) > 2000 else value


def _executable(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"OCI transport executable must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise ExportError(f"OCI transport executable is not executable: {resolved}")
    return resolved


def _cache_root(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"artifact cache root must not be a symlink: {candidate}")
    root = candidate.parent.resolve() / candidate.name
    root.mkdir(parents=True, exist_ok=True)
    if root.is_symlink() or not root.is_dir():
        raise ExportError(f"artifact cache root is not a regular directory: {root}")
    return root.resolve()


@runtime_checkable
class OciArtifactTransport(Protocol):
    """Materialize the retained release snapshot from one exact OCI image."""

    def materialize(
        self,
        *,
        image: str,
        platform: str,
        destination: Path,
    ) -> None: ...


class DockerOciArtifactTransport:
    """Production OCI transport using a caller-selected Docker BuildKit CLI."""

    def __init__(
        self,
        docker_executable: str | Path,
        *,
        environment: Mapping[str, str] | None = None,
    ) -> None:
        self._docker = _executable(docker_executable)
        if environment is not None and (
            not isinstance(environment, Mapping)
            or any(
                not isinstance(name, str) or not isinstance(value, str)
                for name, value in environment.items()
            )
        ):
            raise TypeError("environment must be a string mapping or null")
        self._environment = None if environment is None else dict(environment)

    def _run(self, command: list[str], *, label: str) -> subprocess.CompletedProcess[str]:
        try:
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=self._environment,
            )
        except OSError as exc:
            raise ExportError(f"{label}: {exc}") from exc
        if completed.returncode != 0:
            detail = _detail(completed.stdout)
            raise ExportError(label + (f": {detail}" if detail else ""))
        return completed

    def materialize(
        self,
        *,
        image: str,
        platform: str,
        destination: Path,
    ) -> None:
        if not destination.is_absolute() or not destination.is_dir():
            raise ExportError("OCI transport destination must be an absolute directory")
        digest_match = re.search(r"@(sha256:[0-9a-f]{64})\Z", image)
        if digest_match is None:
            raise ExportError("OCI materialization requires an image pinned by digest")
        digest = digest_match.group(1)
        inspected = self._run(
            [
                str(self._docker),
                "buildx",
                "imagetools",
                "inspect",
                image,
                "--format",
                "{{json .Manifest.Digest}}",
            ],
            label="OCI image inspection failed",
        )
        try:
            observed_digest = json.loads((inspected.stdout or "").strip())
        except (json.JSONDecodeError, TypeError) as exc:
            raise ExportError("OCI image inspection returned an invalid digest") from exc
        if observed_digest != digest:
            raise ExportError("OCI Registry digest differs from the requested release")

        with tempfile.TemporaryDirectory(prefix="enginetailor-oci-materialize-") as temporary:
            context = Path(temporary).resolve()
            dockerfile = context / "Dockerfile"
            dockerfile.write_text(
                f"FROM {image} AS release\n"
                "FROM scratch\n"
                "COPY --from=release /opt/enginetailor-release/capsule /capsule\n"
                "COPY --from=release /opt/enginetailor-release/wheelhouse /wheelhouse\n",
                encoding="utf-8",
            )
            self._run(
                [
                    str(self._docker),
                    "buildx",
                    "build",
                    "--file",
                    str(dockerfile),
                    "--platform",
                    platform,
                    "--output",
                    "type=local,dest=" + str(destination),
                    str(context),
                ],
                label="OCI release snapshot extraction failed",
            )


@dataclass(frozen=True)
class MaterializedOciArtifact:
    cache_entry: Path
    capsule: Path
    wheelhouse: Path
    statement: Path


class SignedOciArtifactMaterializer:
    """Verify, fetch, cache, and re-verify one signed OCI release snapshot."""

    def __init__(
        self,
        *,
        cache_root: str | Path,
        transport: OciArtifactTransport,
        trust_store: Mapping[str, Ed25519PublicKey],
    ) -> None:
        if not isinstance(transport, OciArtifactTransport):
            raise TypeError("transport must implement OciArtifactTransport")
        if not isinstance(trust_store, Mapping) or not trust_store:
            raise TypeError("trust_store must be a non-empty mapping")
        self._root = _cache_root(cache_root)
        self._transport = transport
        self._trust_store = dict(trust_store)
        (self._root / ".locks").mkdir(exist_ok=True)
        (self._root / "sha256").mkdir(exist_ok=True)

    def _release(self, signed: SignedSupplyChainStatement):
        if not isinstance(signed, SignedSupplyChainStatement):
            raise TypeError("signed must be a SignedSupplyChainStatement")
        try:
            statement = verify_supply_chain_statement(signed, self._trust_store)
        except SupplyChainError as exc:
            raise ExportError(f"OCI materialization trust verification failed: {exc}") from exc
        provenance = statement.provenance
        if provenance is None:
            raise ExportError("OCI materialization requires V2 supply-chain provenance")
        match = _DIGEST.fullmatch(statement.oci_digest)
        assert match is not None
        return statement, provenance, match.group(1)

    def _validate(
        self,
        entry: Path,
        signed: SignedSupplyChainStatement,
    ) -> MaterializedOciArtifact:
        if entry.is_symlink() or not entry.is_dir():
            raise ExportError(f"artifact cache entry is not a regular directory: {entry}")
        capsule = entry / _CAPSULE_PATH
        wheelhouse = entry / _WHEELHOUSE_PATH
        statement_path = entry / _STATEMENT_PATH
        if statement_path.is_symlink() or not statement_path.is_file():
            raise ExportError("artifact cache entry lacks its signed statement")
        if statement_path.read_bytes() != signed.to_json_bytes():
            raise ExportError("artifact cache statement differs from the requested release")
        verify_capsule_supply_chain(
            capsule,
            signed=signed,
            wheelhouse=wheelhouse,
            trust_store=self._trust_store,
        )
        return MaterializedOciArtifact(entry, capsule, wheelhouse, statement_path)

    def materialize(
        self,
        signed: SignedSupplyChainStatement,
    ) -> MaterializedOciArtifact:
        statement, provenance, digest_hex = self._release(signed)
        entry = self._root / "sha256" / digest_hex
        lock_path = self._root / ".locks" / (digest_hex + ".lock")
        with lock_path.open("a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if os.path.lexists(entry):
                return self._validate(entry, signed)
            image = f"{provenance.image_reference}@{statement.oci_digest}"
            with atomic_directory(entry) as staging:
                self._transport.materialize(
                    image=image,
                    platform=provenance.platform,
                    destination=staging.resolve(),
                )
                verify_capsule_supply_chain(
                    staging / _CAPSULE_PATH,
                    signed=signed,
                    wheelhouse=staging / _WHEELHOUSE_PATH,
                    trust_store=self._trust_store,
                )
                (staging / _STATEMENT_PATH).write_bytes(signed.to_json_bytes())
            return self._validate(entry, signed)

    def prune(
        self,
        *,
        retain_digests: set[str] | frozenset[str],
        max_remove: int,
    ) -> tuple[str, ...]:
        """Remove at most ``max_remove`` verified cache identities not retained."""
        if (
            not isinstance(retain_digests, (set, frozenset))
            or any(_DIGEST.fullmatch(value) is None for value in retain_digests)
        ):
            raise TypeError("retain_digests must contain canonical sha256 digests")
        if (
            isinstance(max_remove, bool)
            or not isinstance(max_remove, int)
            or not 0 <= max_remove <= 100
        ):
            raise ValueError("max_remove must be an integer in [0, 100]")
        retained = {value.split(":", 1)[1] for value in retain_digests}
        removed: list[str] = []
        digest_root = self._root / "sha256"
        for entry in sorted(digest_root.iterdir(), key=lambda item: item.name):
            if len(removed) >= max_remove:
                break
            if (
                entry.name in retained
                or _CACHE_COMPONENT.fullmatch(entry.name) is None
            ):
                continue
            if entry.is_symlink() or not entry.is_dir():
                raise ExportError(f"unsafe artifact cache entry: {entry}")
            lock_path = self._root / ".locks" / (entry.name + ".lock")
            with lock_path.open("a+b") as lock_file:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                if entry.exists():
                    shutil.rmtree(entry)
                    removed.append("sha256:" + entry.name)
        return tuple(removed)


__all__ = [
    "DockerOciArtifactTransport",
    "MaterializedOciArtifact",
    "OciArtifactTransport",
    "SignedOciArtifactMaterializer",
]
