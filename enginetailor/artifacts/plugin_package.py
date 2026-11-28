"""Signed, explicit external plugin-package discovery without ambient scanning."""

from __future__ import annotations

import base64
import importlib
import importlib.metadata
import importlib.util
import json
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from ..runtime.abi import RuntimeABI, RuntimeABIError
from .capsule import CapsuleContractError, _text
from .supply_chain import SupplyChainError, WheelhouseLock, WheelRecord

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

_DISTRIBUTION = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ENTRYPOINT_KINDS = frozenset(
    {
        "authentication",
        "catalog_storage",
        "engine_provider",
        "model_family",
        "model_plan",
        "paged_decode",
        "structured_output",
        "trace_sink",
    }
)
_CODE_SUFFIXES = (".dll", ".dylib", ".pth", ".py", ".pyi", ".pyd", ".so")


class PluginPackageError(CapsuleContractError):
    pass


class PluginPackageSignatureError(PluginPackageError):
    pass


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class PluginEntrypoint:
    kind: str
    name: str
    module: str
    attribute: str

    def __post_init__(self) -> None:
        if self.kind not in _ENTRYPOINT_KINDS:
            raise PluginPackageError("plugin entrypoint kind is unsupported")
        _text(self.name, "plugin entrypoint name")
        if not self.module.isidentifier():
            raise PluginPackageError(
                "plugin bootstrap module must be one explicit top-level identifier"
            )
        if not self.attribute.isidentifier():
            raise PluginPackageError("plugin entrypoint attribute is invalid")

    def to_dict(self) -> dict[str, str]:
        return {
            "kind": self.kind,
            "name": self.name,
            "module": self.module,
            "attribute": self.attribute,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PluginEntrypoint:
        expected = {"kind", "name", "module", "attribute"}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise PluginPackageError("plugin entrypoint has an invalid schema")
        return cls(**{name: value[name] for name in expected})


@dataclass(frozen=True)
class PluginPackageManifest:
    distribution: str
    version: str
    sdk_version: str
    runtime_abi: RuntimeABI
    dependency_lock: WheelhouseLock
    wheel: WheelRecord
    entrypoints: tuple[PluginEntrypoint, ...]

    def __post_init__(self) -> None:
        if (
            not isinstance(self.distribution, str)
            or _DISTRIBUTION.fullmatch(self.distribution) is None
        ):
            raise PluginPackageError("plugin distribution name is invalid")
        _text(self.version, "plugin distribution version")
        _text(self.sdk_version, "plugin SDK version")
        if not isinstance(self.runtime_abi, RuntimeABI):
            raise PluginPackageError("plugin runtime_abi must be a RuntimeABI")
        if not isinstance(self.dependency_lock, WheelhouseLock):
            raise PluginPackageError("plugin dependency_lock must be a WheelhouseLock")
        if not isinstance(self.wheel, WheelRecord):
            raise PluginPackageError("plugin wheel must be a WheelRecord")
        if self.wheel not in self.dependency_lock.records:
            raise PluginPackageError(
                "plugin wheel must belong to its signed dependency lock"
            )
        if (
            not isinstance(self.entrypoints, tuple)
            or not self.entrypoints
            or any(
                not isinstance(entrypoint, PluginEntrypoint)
                for entrypoint in self.entrypoints
            )
        ):
            raise PluginPackageError("plugin entrypoints must be a non-empty tuple")
        identities = tuple(
            (entrypoint.kind, entrypoint.name) for entrypoint in self.entrypoints
        )
        if identities != tuple(sorted(set(identities))):
            raise PluginPackageError(
                "plugin entrypoints must be sorted and unique by kind/name"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.plugin-package-manifest",
            "distribution": self.distribution,
            "version": self.version,
            "sdk_version": self.sdk_version,
            "runtime_abi": self.runtime_abi.to_dict(),
            "dependency_lock": self.dependency_lock.to_dict(),
            "wheel": self.wheel.to_dict(),
            "entrypoints": [entrypoint.to_dict() for entrypoint in self.entrypoints],
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> PluginPackageManifest:
        expected = {
            "schema_version",
            "kind",
            "distribution",
            "version",
            "sdk_version",
            "runtime_abi",
            "dependency_lock",
            "wheel",
            "entrypoints",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise PluginPackageError("plugin package manifest has an invalid schema")
        if (
            value["schema_version"] != 1
            or value["kind"] != "enginetailor.plugin-package-manifest"
            or not isinstance(value["entrypoints"], list)
        ):
            raise PluginPackageError("unsupported plugin package manifest")
        try:
            runtime_abi = RuntimeABI.from_dict(value["runtime_abi"])
        except RuntimeABIError as exc:
            raise PluginPackageError("plugin package runtime ABI is invalid") from exc
        try:
            wheel = WheelRecord.from_dict(value["wheel"])
        except SupplyChainError as exc:
            raise PluginPackageError("plugin package wheel record is invalid") from exc
        try:
            dependency_lock = WheelhouseLock.from_dict(value["dependency_lock"])
        except SupplyChainError as exc:
            raise PluginPackageError(
                "plugin package dependency lock is invalid"
            ) from exc
        return cls(
            distribution=value["distribution"],
            version=value["version"],
            sdk_version=value["sdk_version"],
            runtime_abi=runtime_abi,
            dependency_lock=dependency_lock,
            wheel=wheel,
            entrypoints=tuple(
                PluginEntrypoint.from_dict(item) for item in value["entrypoints"]
            ),
        )

    @classmethod
    def from_json_bytes(cls, value: bytes) -> PluginPackageManifest:
        if not isinstance(value, bytes):
            raise TypeError("plugin package manifest JSON must be bytes")
        try:
            parsed = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PluginPackageError("plugin package manifest JSON is invalid") from exc
        manifest = cls.from_dict(parsed)
        if value != manifest.canonical_bytes():
            raise PluginPackageError("plugin package manifest JSON is not canonical")
        return manifest


@dataclass(frozen=True)
class SignedPluginPackageManifest:
    manifest: PluginPackageManifest
    key_id: str
    signature: str

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, PluginPackageManifest):
            raise PluginPackageError("manifest must be a PluginPackageManifest")
        _text(self.key_id, "plugin signature key_id")
        if not isinstance(self.signature, str):
            raise PluginPackageError("plugin signature must be base64 text")
        try:
            decoded = base64.b64decode(self.signature, validate=True)
        except ValueError as exc:
            raise PluginPackageError(
                "plugin signature must be canonical base64"
            ) from exc
        if len(decoded) != 64 or base64.b64encode(decoded).decode() != self.signature:
            raise PluginPackageError(
                "plugin signature must be a canonical Ed25519 signature"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.signed-plugin-package",
            "algorithm": "ed25519",
            "key_id": self.key_id,
            "manifest": self.manifest.to_dict(),
            "signature": self.signature,
        }

    def to_json_bytes(self) -> bytes:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_json_bytes(cls, value: bytes) -> SignedPluginPackageManifest:
        if not isinstance(value, bytes):
            raise TypeError("signed plugin package JSON must be bytes")
        try:
            parsed = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise PluginPackageError("signed plugin package JSON is invalid") from exc
        expected = {
            "schema_version",
            "kind",
            "algorithm",
            "key_id",
            "manifest",
            "signature",
        }
        if not isinstance(parsed, Mapping) or set(parsed) != expected:
            raise PluginPackageError("signed plugin package has an invalid schema")
        if (
            parsed["schema_version"] != 1
            or parsed["kind"] != "enginetailor.signed-plugin-package"
            or parsed["algorithm"] != "ed25519"
        ):
            raise PluginPackageError("unsupported signed plugin package")
        signed = cls(
            PluginPackageManifest.from_dict(parsed["manifest"]),
            parsed["key_id"],
            parsed["signature"],
        )
        if value != signed.to_json_bytes():
            raise PluginPackageError("signed plugin package JSON is not canonical")
        return signed


@dataclass(frozen=True)
class DiscoveredPlugin:
    kind: str
    name: str
    value: Any


def sign_plugin_package_manifest(
    manifest: PluginPackageManifest,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedPluginPackageManifest:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey as PrivateKeyType,
        )
    except ImportError as exc:
        raise PluginPackageError("plugin signing requires cryptography") from exc
    if not isinstance(manifest, PluginPackageManifest):
        raise TypeError("manifest must be a PluginPackageManifest")
    _text(key_id, "plugin signature key_id")
    if not isinstance(private_key, PrivateKeyType):
        raise TypeError("private_key must be an Ed25519PrivateKey")
    signature = base64.b64encode(private_key.sign(manifest.canonical_bytes())).decode()
    return SignedPluginPackageManifest(manifest, key_id, signature)


def verify_plugin_package_manifest(
    signed: SignedPluginPackageManifest,
    trust_store: Mapping[str, Ed25519PublicKey],
) -> PluginPackageManifest:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey as PublicKeyType,
        )
    except ImportError as exc:
        raise PluginPackageError("plugin verification requires cryptography") from exc
    if not isinstance(signed, SignedPluginPackageManifest):
        raise TypeError("signed must be a SignedPluginPackageManifest")
    if not isinstance(trust_store, Mapping):
        raise TypeError("trust_store must be a mapping")
    key = trust_store.get(signed.key_id)
    if not isinstance(key, PublicKeyType):
        raise PluginPackageSignatureError("plugin signature key is not trusted")
    try:
        key.verify(
            base64.b64decode(signed.signature, validate=True),
            signed.manifest.canonical_bytes(),
        )
    except InvalidSignature as exc:
        raise PluginPackageSignatureError("plugin signature is invalid") from exc
    return signed.manifest


def _wheel_bootstrap_bytes(wheel: Path, module: str, package: bool) -> bytes:
    member = f"{module}/__init__.py" if package else f"{module}.py"
    try:
        with zipfile.ZipFile(wheel) as archive:
            info = archive.getinfo(member)
            if info.is_dir() or info.external_attr >> 16 & 0o170000 == 0o120000:
                raise PluginPackageError("plugin wheel bootstrap is not a regular file")
            return archive.read(info)
    except (KeyError, OSError, zipfile.BadZipFile) as exc:
        raise PluginPackageError(
            f"plugin wheel lacks the explicit bootstrap module: {module}"
        ) from exc


def _is_code_path(path: str) -> bool:
    return path.lower().endswith(_CODE_SUFFIXES)


def _wheel_code_inventory(wheel: Path) -> dict[str, bytes]:
    """Return canonical installed paths for every executable wheel payload."""

    inventory: dict[str, bytes] = {}
    try:
        with zipfile.ZipFile(wheel) as archive:
            for info in archive.infolist():
                member = PurePosixPath(info.filename)
                if info.is_dir() or member.is_absolute() or ".." in member.parts:
                    if not info.is_dir():
                        raise PluginPackageError(
                            "plugin wheel contains an unsafe member path"
                        )
                    continue
                if info.external_attr >> 16 & 0o170000 == 0o120000:
                    raise PluginPackageError("plugin wheel contains a symlink")
                parts = member.parts
                if len(parts) >= 3 and parts[0].endswith(".data"):
                    if parts[1] not in {"purelib", "platlib"}:
                        continue
                    installed = PurePosixPath(*parts[2:]).as_posix()
                else:
                    installed = member.as_posix()
                if installed.lower().endswith(".pth"):
                    raise PluginPackageError(
                        "plugin wheel contains a startup .pth file"
                    )
                if not _is_code_path(installed):
                    continue
                if installed in inventory:
                    raise PluginPackageError(
                        "plugin wheel has duplicate installed code paths"
                    )
                inventory[installed] = archive.read(info)
    except (OSError, zipfile.BadZipFile) as exc:
        raise PluginPackageError("plugin wheel is not a readable archive") from exc
    return inventory


def discover_signed_plugin_package(
    signed: SignedPluginPackageManifest,
    *,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
    sdk_version: str,
    host_runtime_abi: RuntimeABI,
) -> tuple[DiscoveredPlugin, ...]:
    """Resolve only signed explicit bootstraps; never enumerate ambient plugins."""
    manifest = verify_plugin_package_manifest(signed, trust_store)
    if manifest.sdk_version != sdk_version:
        raise PluginPackageError("plugin package SDK version is incompatible")
    try:
        host_runtime_abi.require_supports(manifest.runtime_abi)
    except RuntimeABIError as exc:
        raise PluginPackageError("plugin package Runtime ABI is incompatible") from exc

    wheelhouse_path = Path(wheelhouse).expanduser().resolve()
    try:
        lock = WheelhouseLock.from_directory(wheelhouse_path)
    except SupplyChainError as exc:
        raise PluginPackageError("plugin wheelhouse verification failed") from exc
    if lock != manifest.dependency_lock:
        raise PluginPackageError(
            "plugin wheelhouse differs from its signed dependency lock"
        )
    wheel_path = wheelhouse_path / manifest.wheel.filename

    try:
        distribution = importlib.metadata.distribution(manifest.distribution)
    except importlib.metadata.PackageNotFoundError as exc:
        raise PluginPackageError("signed plugin distribution is not installed") from exc
    if distribution.version != manifest.version:
        raise PluginPackageError("installed plugin distribution version differs")
    files = distribution.files
    if files is None:
        raise PluginPackageError("installed plugin distribution has no file inventory")
    owned: dict[Path, str] = {}
    installed_code: dict[str, Path] = {}
    for item in files:
        path = Path(distribution.locate_file(item))
        if path.is_symlink():
            raise PluginPackageError("installed plugin distribution contains a symlink")
        if path.is_file():
            relative = str(item).replace("\\", "/")
            resolved = path.resolve()
            owned[resolved] = relative
            if _is_code_path(relative):
                installed_code[relative] = resolved

    wheel_code = _wheel_code_inventory(wheel_path)
    if set(installed_code) != set(wheel_code):
        raise PluginPackageError(
            "installed plugin code inventory differs from its signed wheel"
        )
    for relative, expected in wheel_code.items():
        if installed_code[relative].read_bytes() != expected:
            raise PluginPackageError(
                "installed plugin code differs from its signed wheel"
            )

    prepared: list[tuple[PluginEntrypoint, Path]] = []
    for entrypoint in manifest.entrypoints:
        try:
            spec = importlib.util.find_spec(entrypoint.module)
        except (ImportError, AttributeError, ValueError) as exc:
            raise PluginPackageError("cannot resolve plugin bootstrap module") from exc
        if spec is None or spec.origin is None or spec.origin in {"built-in", "frozen"}:
            raise PluginPackageError("plugin bootstrap module has no file origin")
        origin = Path(spec.origin).resolve()
        if origin not in owned:
            raise PluginPackageError(
                "plugin bootstrap resolves outside its signed distribution"
            )
        expected = _wheel_bootstrap_bytes(
            wheel_path,
            entrypoint.module,
            spec.submodule_search_locations is not None,
        )
        try:
            installed_bytes = origin.read_bytes()
        except OSError as exc:
            raise PluginPackageError("cannot read installed plugin bootstrap") from exc
        if installed_bytes != expected:
            raise PluginPackageError(
                "installed plugin bootstrap differs from its signed wheel"
            )
        prepared.append((entrypoint, origin))

    modules: dict[str, Any] = {}
    discovered = []
    for entrypoint, origin in prepared:
        module = modules.get(entrypoint.module)
        if module is None:
            module = importlib.import_module(entrypoint.module)
            module_origin = getattr(module, "__file__", None)
            if module_origin is None or Path(module_origin).resolve() != origin:
                raise PluginPackageError("loaded plugin bootstrap origin changed")
            modules[entrypoint.module] = module
        try:
            value = getattr(module, entrypoint.attribute)
        except AttributeError as exc:
            raise PluginPackageError(
                "plugin bootstrap attribute does not exist"
            ) from exc
        discovered.append(DiscoveredPlugin(entrypoint.kind, entrypoint.name, value))
    return tuple(discovered)


def inspect_engine_provider_package_bundle(
    signed_statement: bytes,
    *,
    wheelhouse: str | Path,
) -> PluginPackageManifest:
    """Check an embedded Provider package without trusting or importing it.

    This is the bundle-verifier half of the trust boundary. It establishes
    canonical statement bytes, the exact wheel closure, and the expected
    entrypoint shape. It intentionally does *not* verify the Ed25519 signature;
    callers must use :func:`discover_signed_plugin_package` with an explicit
    trust store before any target code is imported.
    """
    signed = SignedPluginPackageManifest.from_json_bytes(signed_statement)
    manifest = signed.manifest
    try:
        manifest.dependency_lock.verify(Path(wheelhouse).expanduser().resolve())
    except SupplyChainError as exc:
        raise PluginPackageError(
            "embedded plugin wheelhouse differs from its signed lock"
        ) from exc
    kinds = tuple(entrypoint.kind for entrypoint in manifest.entrypoints)
    if kinds != ("engine_provider", "model_plan"):
        raise PluginPackageError(
            "engine-provider bundle requires exactly one engine_provider and "
            "one model_plan entrypoint"
        )
    provider, model_plan = manifest.entrypoints
    if provider.name == "local" or provider.module != model_plan.module:
        raise PluginPackageError(
            "engine-provider bundle entrypoints have an invalid identity"
        )
    return manifest


__all__ = [
    "DiscoveredPlugin",
    "PluginEntrypoint",
    "PluginPackageError",
    "PluginPackageManifest",
    "PluginPackageSignatureError",
    "SignedPluginPackageManifest",
    "discover_signed_plugin_package",
    "inspect_engine_provider_package_bundle",
    "sign_plugin_package_manifest",
    "verify_plugin_package_manifest",
]
