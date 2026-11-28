"""Publish and verify signed supply-chain evidence for Engine Capsules."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from enginetailor.artifacts import (
    SignedSupplyChainStatement,
    SupplyChainError,
    SupplyChainProvenance,
    SupplyChainStatement,
    WheelhouseLock,
    sign_supply_chain_statement,
    verify_supply_chain_statement,
)
from enginetailor.artifacts.plugin_package import (
    PluginPackageError,
    PluginPackageManifest,
    SignedPluginPackageManifest,
    inspect_engine_provider_package_bundle,
    sign_plugin_package_manifest,
)

from .capsule import resolve_capsule, verify_capsule
from .common import atomic_directory, copy_regular_tree
from .contract import ExportError

_CAPSULE_PROVIDER_STATEMENT = Path("payload/config/provider-plugin.json")
_CAPSULE_PROVIDER_WHEELHOUSE = Path("payload/plugins/wheelhouse")

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

    from enginetailor.plugin_sdk import EngineProviderBootstrap
    from enginetailor.runtime import (
        DeploymentPolicy,
        HostedEngineInstance,
        LocalRuntimeHost,
        RuntimeABI,
        TraceSink,
    )
    from enginetailor.runtime.host import CapsuleLoadSpec


def _read_regular_file(path: str | Path, *, label: str) -> bytes:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise ExportError(f"{label} is not a regular file: {resolved}")
    try:
        return resolved.read_bytes()
    except OSError as exc:
        raise ExportError(f"cannot read {label}: {exc}") from exc


def _regular_directory(path: str | Path, *, label: str) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_dir():
        raise ExportError(f"{label} is not a regular directory: {resolved}")
    return resolved


def load_ed25519_private_key(path: str | Path) -> Ed25519PrivateKey:
    """Load one unencrypted PEM Ed25519 release key from an explicit path."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey as PrivateKeyType,
        )
    except ImportError as exc:
        raise ExportError("Ed25519 signing requires cryptography") from exc
    encoded = _read_regular_file(path, label="private key")
    try:
        key = serialization.load_pem_private_key(encoded, password=None)
    except (TypeError, ValueError) as exc:
        raise ExportError("private key is not an unencrypted PEM key") from exc
    if not isinstance(key, PrivateKeyType):
        raise ExportError("private key is not Ed25519")
    return key


def load_ed25519_public_key(path: str | Path) -> Ed25519PublicKey:
    """Load one PEM Ed25519 trust key from an explicit path."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey as PublicKeyType,
        )
    except ImportError as exc:
        raise ExportError("Ed25519 verification requires cryptography") from exc
    encoded = _read_regular_file(path, label="public key")
    try:
        key = serialization.load_pem_public_key(encoded)
    except (TypeError, ValueError) as exc:
        raise ExportError("public key is not a PEM public key") from exc
    if not isinstance(key, PublicKeyType):
        raise ExportError("public key is not Ed25519")
    return key


def _package_index_url(value: str) -> str:
    from urllib.parse import urlsplit

    if not isinstance(value, str) or not value or value != value.strip():
        raise ExportError("package index URL must be non-empty canonical text")
    parsed = urlsplit(value)
    if (
        parsed.scheme != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
    ):
        raise ExportError(
            "package index URL must be credential-free HTTPS without query/fragment"
        )
    return value


def materialize_capsule_wheelhouse(
    capsule: str | Path,
    output: str | Path,
    *,
    index_url: str,
    python_executable: str | Path = sys.executable,
) -> tuple[Path, WheelhouseLock]:
    """Download the Capsule's verified, exact dependency closure atomically.

    The command uses pip's isolated mode, disables dependency re-resolution,
    and accepts only binary wheels. The resulting bytes are validated by the
    same strict lock contract later embedded in the signed release statement.
    """
    candidate = Path(capsule).expanduser()
    verify_capsule(candidate)
    root = candidate.resolve()
    requirements = root / "payload" / "locks" / "requirements-runtime.txt"
    if requirements.is_symlink() or not requirements.is_file():
        raise ExportError("verified Capsule lacks a regular runtime requirements lock")
    executable = Path(python_executable).expanduser().resolve()
    if not executable.is_file():
        raise ExportError(f"Python executable is not a regular file: {executable}")
    destination = Path(output).expanduser().resolve()
    if destination.is_relative_to(root):
        raise ExportError("wheelhouse output must not mutate the immutable Capsule")
    index = _package_index_url(index_url)
    requirements_bytes = requirements.read_bytes()
    with tempfile.TemporaryDirectory(prefix="enginetailor-wheelhouse-lock-") as scratch:
        frozen_requirements = Path(scratch) / requirements.name
        frozen_requirements.write_bytes(requirements_bytes)
        with atomic_directory(destination) as staging:
            command = [
                str(executable),
                "-m",
                "pip",
                "download",
                "--isolated",
                "--disable-pip-version-check",
                "--no-deps",
                "--only-binary=:all:",
                "--index-url",
                index,
                "--requirement",
                str(frozen_requirements),
                "--dest",
                str(staging),
            ]
            completed = subprocess.run(
                command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if completed.returncode != 0:
                detail = (completed.stdout or "").strip()
                if len(detail) > 2000:
                    detail = detail[-2000:]
                raise ExportError(
                    "wheelhouse materialization failed"
                    + (f": {detail}" if detail else "")
                )
            lock = WheelhouseLock.from_directory(staging.resolve())
            if not lock.records:
                raise ExportError("wheelhouse materialization produced no wheels")
    return destination, lock


def _regular_executable(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise ExportError(f"builder executable must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise ExportError(f"builder executable is not executable: {resolved}")
    return resolved


def _oci_release_dockerfile(provenance: SupplyChainProvenance) -> str:
    """Render the runnable image while retaining its signed release inputs."""
    return (
        f"FROM {provenance.base_image}\n"
        "COPY wheelhouse /opt/enginetailor-release/wheelhouse\n"
        "COPY capsule /opt/enginetailor-release/capsule\n"
        "WORKDIR /opt/enginetailor-release/capsule/payload\n"
        "RUN python -m pip --isolated install --no-index --no-deps "
        "--find-links=/opt/enginetailor-release/wheelhouse "
        "-r /opt/enginetailor-release/capsule/payload/locks/requirements-runtime.txt\n"
        "ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1\n"
        'ENTRYPOINT ["python", "engine.py", "serve"]\n'
    )


def build_and_push_capsule_oci(
    capsule: str | Path,
    *,
    wheelhouse: str | Path,
    package_index_url: str,
    base_image: str,
    image_reference: str,
    platform: str,
    builder_executable: str | Path,
    max_push_attempts: int = 1,
) -> str:
    """Build and push one release image, returning the builder-emitted digest."""
    if (
        isinstance(max_push_attempts, bool)
        or not isinstance(max_push_attempts, int)
        or not 1 <= max_push_attempts <= 5
    ):
        raise ExportError("max_push_attempts must be an integer in [1, 5]")
    capsule_candidate = Path(capsule).expanduser()
    descriptor_before = verify_capsule(capsule_candidate)
    capsule_root = capsule_candidate.resolve()
    wheelhouse_root = _regular_directory(
        wheelhouse,
        label="OCI release wheelhouse",
    )
    try:
        wheel_lock = WheelhouseLock.from_directory(wheelhouse_root)
    except SupplyChainError as exc:
        raise ExportError(f"invalid OCI release wheelhouse: {exc}") from exc
    if not wheel_lock.records:
        raise ExportError("OCI release requires a non-empty wheelhouse")
    try:
        provenance = SupplyChainProvenance(
            package_index_url=package_index_url,
            base_image=base_image,
            image_reference=image_reference,
            platform=platform,
        )
    except SupplyChainError as exc:
        raise ExportError(f"invalid OCI release provenance: {exc}") from exc
    builder = _regular_executable(builder_executable)

    with tempfile.TemporaryDirectory(prefix="enginetailor-oci-build-") as temporary:
        scratch = Path(temporary).resolve()
        context = scratch / "context"
        context.mkdir()
        capsule_snapshot = context / "capsule"
        try:
            copy_regular_tree(capsule_root / "payload", capsule_snapshot / "payload")
            (capsule_snapshot / "capsule.json").write_bytes(
                (capsule_root / "capsule.json").read_bytes()
            )
            copy_regular_tree(wheelhouse_root, context / "wheelhouse")
            if verify_capsule(capsule_snapshot) != descriptor_before:
                raise ExportError("Capsule changed while staging the OCI build context")
            wheel_lock.verify((context / "wheelhouse").resolve())
        except (OSError, ValueError, SupplyChainError) as exc:
            raise ExportError(f"cannot stage OCI release context: {exc}") from exc
        dockerfile = context / "Dockerfile"
        dockerfile.write_text(
            _oci_release_dockerfile(provenance),
            encoding="utf-8",
        )
        metadata_path = scratch / "build-metadata.json"
        build_command = [
            str(builder),
            "buildx",
            "build",
            "--file",
            str(dockerfile),
            "--platform",
            provenance.platform,
            "--tag",
            provenance.image_reference,
            "--provenance=mode=max",
            "--sbom=true",
            "--push",
            "--metadata-file",
            str(metadata_path),
            str(context),
        ]
        completed = None
        for _attempt in range(max_push_attempts):
            metadata_path.unlink(missing_ok=True)
            completed = subprocess.run(
                build_command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            if completed.returncode == 0:
                break
        assert completed is not None
        if completed.returncode != 0:
            detail = (completed.stdout or "").strip()
            if len(detail) > 2000:
                detail = detail[-2000:]
            raise ExportError(
                f"OCI build/push failed after {max_push_attempts} attempt(s)"
                + (f": {detail}" if detail else "")
            )
        try:
            metadata = json.loads(metadata_path.read_bytes())
            digest = metadata["containerimage.digest"]
        except (
            OSError,
            UnicodeError,
            json.JSONDecodeError,
            KeyError,
            TypeError,
        ) as exc:
            raise ExportError("OCI builder did not emit a valid image digest") from exc
        try:
            SupplyChainStatement(
                descriptor=verify_capsule(capsule_root),
                wheelhouse=wheel_lock,
                oci_digest=digest,
                provenance=provenance,
            )
        except SupplyChainError as exc:
            raise ExportError("OCI builder emitted an invalid image digest") from exc

        inspected = subprocess.run(
            [
                str(builder),
                "buildx",
                "imagetools",
                "inspect",
                f"{provenance.image_reference}@{digest}",
                "--format",
                "{{json .Manifest.Digest}}",
            ],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        if inspected.returncode != 0:
            detail = (inspected.stdout or "").strip()
            if len(detail) > 2000:
                detail = detail[-2000:]
            raise ExportError(
                "post-push OCI manifest verification failed"
                + (f": {detail}" if detail else "")
            )
        try:
            observed_digest = json.loads((inspected.stdout or "").strip())
        except (json.JSONDecodeError, TypeError) as exc:
            raise ExportError(
                "post-push OCI registry returned an invalid manifest digest"
            ) from exc
        if observed_digest != digest:
            raise ExportError(
                "post-push OCI manifest digest differs from builder metadata"
            )
    if verify_capsule(capsule_root) != descriptor_before:
        raise ExportError("Capsule changed during OCI publication")
    wheel_lock.verify(wheelhouse_root)
    return digest


@runtime_checkable
class OciPublisher(Protocol):
    """Compatibility adapter returning the digest it actually published."""

    def publish(self, *, capsule: Path, wheelhouse: Path) -> str: ...


def build_publish_and_sign_capsule(
    capsule: str | Path,
    *,
    wheelhouse: str | Path,
    publisher: OciPublisher,
    key_id: str,
    private_key: Ed25519PrivateKey,
    statement_output: str | Path,
) -> tuple[SignedSupplyChainStatement, Path]:
    """Compatibility release seam for an operator-supplied OCI publisher."""
    if not isinstance(publisher, OciPublisher):
        raise TypeError("publisher must implement OciPublisher")
    output = Path(statement_output).expanduser()
    output = output.parent.resolve() / output.name
    if os.path.lexists(output):
        raise FileExistsError(f"output already exists: {output}")
    capsule_candidate = Path(capsule).expanduser()
    descriptor_before = verify_capsule(capsule_candidate)
    root = capsule_candidate.resolve()
    wheelhouse_path = _regular_directory(
        wheelhouse,
        label="Capsule wheelhouse",
    )
    try:
        wheelhouse_before = WheelhouseLock.from_directory(wheelhouse_path)
    except SupplyChainError as exc:
        raise ExportError(f"cannot publish Capsule wheelhouse: {exc}") from exc
    try:
        digest = publisher.publish(capsule=root, wheelhouse=wheelhouse_path)
    except Exception as exc:
        raise ExportError(f"OCI build/publish adapter failed: {exc}") from exc
    signed = sign_capsule_supply_chain(
        root,
        wheelhouse=wheelhouse_path,
        oci_digest=digest,
        key_id=key_id,
        private_key=private_key,
    )
    if (
        signed.statement.descriptor != descriptor_before
        or signed.statement.wheelhouse != wheelhouse_before
    ):
        raise ExportError("Capsule or wheelhouse changed during OCI publication")
    return signed, publish_signed_supply_chain(signed, output)


def sign_capsule_supply_chain(
    capsule: str | Path,
    *,
    wheelhouse: str | Path,
    oci_digest: str,
    key_id: str,
    private_key: Ed25519PrivateKey,
    provenance: SupplyChainProvenance | None = None,
) -> SignedSupplyChainStatement:
    """Verify a Capsule, lock its wheels, and sign the complete release identity."""
    descriptor = verify_capsule(capsule)
    try:
        statement = SupplyChainStatement(
            descriptor=descriptor,
            wheelhouse=WheelhouseLock.from_directory(
                _regular_directory(wheelhouse, label="Capsule wheelhouse")
            ),
            oci_digest=oci_digest,
            provenance=provenance,
        )
        return sign_supply_chain_statement(
            statement,
            key_id=key_id,
            private_key=private_key,
        )
    except SupplyChainError as exc:
        raise ExportError(f"cannot sign Capsule supply chain: {exc}") from exc


def build_push_and_sign_capsule_release(
    capsule: str | Path,
    *,
    wheelhouse: str | Path,
    package_index_url: str,
    base_image: str,
    image_reference: str,
    platform: str,
    builder_executable: str | Path,
    key_id: str,
    private_key: Ed25519PrivateKey,
    output: str | Path,
    max_push_attempts: int = 1,
) -> tuple[Path, SignedSupplyChainStatement]:
    """Feed a real pushed-image digest directly into the signed release proof."""
    index = _package_index_url(package_index_url)
    requested_output = Path(output).expanduser()
    requested_output = requested_output.parent.resolve() / requested_output.name
    if os.path.lexists(requested_output):
        raise FileExistsError(f"output already exists: {requested_output}")
    descriptor_before = verify_capsule(capsule)
    try:
        wheelhouse_before = WheelhouseLock.from_directory(
            _regular_directory(wheelhouse, label="release wheelhouse")
        )
    except SupplyChainError as exc:
        raise ExportError(f"invalid release wheelhouse: {exc}") from exc
    digest = build_and_push_capsule_oci(
        capsule,
        wheelhouse=wheelhouse,
        package_index_url=index,
        base_image=base_image,
        image_reference=image_reference,
        platform=platform,
        builder_executable=builder_executable,
        max_push_attempts=max_push_attempts,
    )
    try:
        provenance = SupplyChainProvenance(
            package_index_url=index,
            base_image=base_image,
            image_reference=image_reference,
            platform=platform,
        )
    except SupplyChainError as exc:
        raise ExportError(f"invalid release provenance: {exc}") from exc
    signed = sign_capsule_supply_chain(
        capsule,
        wheelhouse=wheelhouse,
        oci_digest=digest,
        key_id=key_id,
        private_key=private_key,
        provenance=provenance,
    )
    if (
        signed.statement.descriptor != descriptor_before
        or signed.statement.wheelhouse != wheelhouse_before
    ):
        raise ExportError("Capsule or wheelhouse changed during OCI publication")
    return publish_signed_supply_chain(signed, requested_output), signed


def read_signed_supply_chain(path: str | Path) -> SignedSupplyChainStatement:
    try:
        return SignedSupplyChainStatement.from_json_bytes(
            _read_regular_file(path, label="signed supply-chain statement")
        )
    except SupplyChainError as exc:
        raise ExportError(f"invalid signed supply-chain statement: {exc}") from exc


def read_plugin_package_manifest(path: str | Path) -> PluginPackageManifest:
    try:
        return PluginPackageManifest.from_json_bytes(
            _read_regular_file(path, label="plugin package manifest")
        )
    except PluginPackageError as exc:
        raise ExportError(f"invalid plugin package manifest: {exc}") from exc


def read_signed_plugin_package(path: str | Path) -> SignedPluginPackageManifest:
    try:
        return SignedPluginPackageManifest.from_json_bytes(
            _read_regular_file(path, label="signed plugin package")
        )
    except PluginPackageError as exc:
        raise ExportError(f"invalid signed plugin package: {exc}") from exc


def publish_signed_supply_chain(
    signed: SignedSupplyChainStatement,
    output: str | Path,
) -> Path:
    """Atomically publish canonical signed evidence without overwriting a file."""
    if not isinstance(signed, SignedSupplyChainStatement):
        raise TypeError("signed must be a SignedSupplyChainStatement")
    requested = Path(output).expanduser()
    requested.parent.mkdir(parents=True, exist_ok=True)
    destination = requested.parent.resolve() / requested.name
    if os.path.lexists(destination):
        raise FileExistsError(f"output already exists: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(signed.to_json_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def publish_signed_plugin_package(
    signed: SignedPluginPackageManifest,
    output: str | Path,
) -> Path:
    """Atomically publish a canonical plugin signature without overwrite."""

    if not isinstance(signed, SignedPluginPackageManifest):
        raise TypeError("signed must be a SignedPluginPackageManifest")
    requested = Path(output).expanduser()
    requested.parent.mkdir(parents=True, exist_ok=True)
    destination = requested.parent.resolve() / requested.name
    if os.path.lexists(destination):
        raise FileExistsError(f"output already exists: {destination}")
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(signed.to_json_bytes())
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, destination)
        directory_fd = os.open(destination.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def sign_plugin_package(
    manifest: PluginPackageManifest,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedPluginPackageManifest:
    try:
        return sign_plugin_package_manifest(
            manifest,
            key_id=key_id,
            private_key=private_key,
        )
    except PluginPackageError as exc:
        raise ExportError(f"cannot sign plugin package: {exc}") from exc


def verify_capsule_supply_chain(
    capsule: str | Path,
    *,
    signed: SignedSupplyChainStatement,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
) -> SupplyChainStatement:
    """Verify signature, Capsule identity, and the exact wheelhouse closure."""
    descriptor = verify_capsule(capsule)
    try:
        statement = verify_supply_chain_statement(signed, trust_store)
        if statement.descriptor != descriptor:
            raise SupplyChainError(
                "signed descriptor differs from the verified Capsule"
            )
        statement.wheelhouse.verify(
            _regular_directory(wheelhouse, label="Capsule wheelhouse")
        )
        return statement
    except SupplyChainError as exc:
        raise ExportError(f"Capsule supply-chain verification failed: {exc}") from exc


def resolve_signed_capsule(
    capsule: str | Path,
    *,
    model_dir: str | Path,
    signed: SignedSupplyChainStatement,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
) -> CapsuleLoadSpec:
    """Resolve a verified signed release into the Runtime Host load contract."""
    wheelhouse_path = _regular_directory(
        wheelhouse,
        label="Capsule wheelhouse",
    )
    verify_capsule_supply_chain(
        capsule,
        signed=signed,
        wheelhouse=wheelhouse_path,
        trust_store=trust_store,
    )
    load_spec = resolve_capsule(capsule, model_dir=model_dir)
    return replace(
        load_spec,
        supply_chain=signed,
        wheelhouse_dir=str(wheelhouse_path),
    )


def _read_embedded_provider_package(
    capsule: str | Path,
) -> tuple[SignedPluginPackageManifest, Path]:
    """Read the Provider package already bound into a verified Capsule."""

    root = Path(capsule).expanduser().resolve()
    statement_path = root / _CAPSULE_PROVIDER_STATEMENT
    wheelhouse_path = root / _CAPSULE_PROVIDER_WHEELHOUSE
    wheelhouse_path = _regular_directory(
        wheelhouse_path,
        label="Provider Capsule embedded wheelhouse",
    )
    try:
        raw = _read_regular_file(
            statement_path,
            label="embedded Provider plugin statement",
        )
        signed = SignedPluginPackageManifest.from_json_bytes(raw)
        inspected = inspect_engine_provider_package_bundle(
            raw,
            wheelhouse=wheelhouse_path,
        )
    except PluginPackageError as exc:
        raise ExportError(
            f"Provider Capsule embedded package is invalid: {exc}"
        ) from exc
    if inspected != signed.manifest:
        raise ExportError("Provider Capsule embedded package semantics differ")
    return signed, wheelhouse_path


def resolve_signed_provider_capsule(
    capsule: str | Path,
    *,
    model_dir: str | Path,
    signed: SignedSupplyChainStatement,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
    signed_plugin: SignedPluginPackageManifest | None = None,
    plugin_wheelhouse: str | Path | None = None,
    plugin_trust_store: Mapping[str, Ed25519PublicKey],
) -> tuple[CapsuleLoadSpec, EngineProviderBootstrap]:
    """Resolve an external Provider only after both trust roots verify.

    Capsule verification is deliberately first and non-executing. Plugin
    discovery then verifies its publisher signature, locked wheelhouse, code
    inventory, and installed origin before returning any target objects. Only
    then may the model-plan codec be activated and the full plan parsed.
    """
    capsule_wheelhouse = _regular_directory(
        wheelhouse,
        label="Capsule wheelhouse",
    )
    verify_capsule_supply_chain(
        capsule,
        signed=signed,
        wheelhouse=capsule_wheelhouse,
        trust_store=trust_store,
    )
    embedded_plugin, embedded_wheelhouse = _read_embedded_provider_package(capsule)
    if signed_plugin is not None and signed_plugin != embedded_plugin:
        raise ExportError(
            "supplied Provider plugin statement differs from the verified Capsule"
        )
    plugin_wheelhouse_path = (
        embedded_wheelhouse
        if plugin_wheelhouse is None
        else _regular_directory(
            plugin_wheelhouse,
            label="Provider plugin wheelhouse",
        )
    )
    try:
        embedded_plugin.manifest.dependency_lock.verify(plugin_wheelhouse_path)
    except SupplyChainError as exc:
        raise ExportError(
            "supplied Provider wheelhouse differs from the verified Capsule: "
            f"{exc}"
        ) from exc
    # The first pass authorizes reading the embedded, non-executing package
    # statement. Recheck the complete Capsule after that read and immediately
    # before any target import so a mixed-time payload cannot authorize code.
    verify_capsule_supply_chain(
        capsule,
        signed=signed,
        wheelhouse=capsule_wheelhouse,
        trust_store=trust_store,
    )
    try:
        from enginetailor.plugin_sdk import (
            PluginConformanceError,
            discover_plugin_package,
            resolve_engine_provider_bootstrap,
        )
        from enginetailor.runtime.contracts import RuntimeContractError
        from enginetailor.runtime.providers import require_engine_provider_support

        discovered = discover_plugin_package(
            embedded_plugin,
            wheelhouse=plugin_wheelhouse_path,
            trust_store=plugin_trust_store,
        )
        bootstrap = resolve_engine_provider_bootstrap(discovered)
        load_spec = resolve_capsule(
            capsule,
            model_dir=model_dir,
            model_plan_plugin=bootstrap.model_plan,
        )
        require_engine_provider_support(
            bootstrap.engine_provider,
            load_spec.execution_plan,
        )
    except (PluginPackageError, PluginConformanceError, RuntimeContractError) as exc:
        raise ExportError(f"Provider Capsule admission failed: {exc}") from exc
    return (
        replace(
            load_spec,
            supply_chain=signed,
            wheelhouse_dir=str(capsule_wheelhouse),
            provider_package=embedded_plugin,
            provider_wheelhouse_dir=str(plugin_wheelhouse_path),
        ),
        bootstrap,
    )


def admit_signed_provider_capsule(
    capsule: str | Path,
    *,
    model_dir: str | Path,
    signed: SignedSupplyChainStatement,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
    signed_plugin: SignedPluginPackageManifest | None = None,
    plugin_wheelhouse: str | Path | None = None,
    plugin_trust_store: Mapping[str, Ed25519PublicKey],
    policy: DeploymentPolicy,
    runtime_abi: RuntimeABI | None = None,
    trace_sink: TraceSink | None = None,
) -> tuple[LocalRuntimeHost, HostedEngineInstance, EngineProviderBootstrap]:
    """Create a Host and load one Provider Capsule after both trust joins.

    This is the production convenience seam for the complete admission order.
    Provider construction remains inside ``LocalRuntimeHost.load``; the Host
    independently re-verifies the Capsule statement and wheelhouse before that
    constructor can run. A failed load closes the newly created Host.
    """
    from enginetailor.runtime import CURRENT_RUNTIME_ABI, LocalRuntimeHost

    load_spec, bootstrap = resolve_signed_provider_capsule(
        capsule,
        model_dir=model_dir,
        signed=signed,
        wheelhouse=wheelhouse,
        trust_store=trust_store,
        signed_plugin=signed_plugin,
        plugin_wheelhouse=plugin_wheelhouse,
        plugin_trust_store=plugin_trust_store,
    )
    host = LocalRuntimeHost(
        runtime_abi=CURRENT_RUNTIME_ABI if runtime_abi is None else runtime_abi,
        trace_sink=trace_sink,
        supply_chain_trust_store=trust_store,
        provider_plugin_trust_store=plugin_trust_store,
        require_signed_capsules=True,
    )
    try:
        instance = host.load(load_spec, policy)
    except BaseException:
        host.close()
        raise
    return host, instance, bootstrap


__all__ = [
    "OciPublisher",
    "admit_signed_provider_capsule",
    "build_and_push_capsule_oci",
    "build_publish_and_sign_capsule",
    "build_push_and_sign_capsule_release",
    "load_ed25519_private_key",
    "load_ed25519_public_key",
    "materialize_capsule_wheelhouse",
    "publish_signed_plugin_package",
    "publish_signed_supply_chain",
    "read_plugin_package_manifest",
    "read_signed_plugin_package",
    "read_signed_supply_chain",
    "resolve_signed_capsule",
    "resolve_signed_provider_capsule",
    "sign_capsule_supply_chain",
    "sign_plugin_package",
    "verify_capsule_supply_chain",
]
