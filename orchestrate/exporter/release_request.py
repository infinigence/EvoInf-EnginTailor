"""Owner-controlled fulfillment of target-produced Provider release requests."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from enginetailor.artifacts.plugin_package import (
    PluginPackageError,
    PluginPackageManifest,
    SignedPluginPackageManifest,
)
from enginetailor.artifacts.supply_chain import SupplyChainError

from .common import ensure_relative_path, sha256_file
from .contract import ExportError
from .supply_chain import publish_signed_plugin_package, sign_plugin_package

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

_REQUEST_KIND = "enginetailor.provider-plugin-signing-request"
_REQUEST_STATUS = "awaiting-owner-signature"
_PRIVATE_KEY_POLICY = "external-owner-controlled-never-stored-by-target-agent"
_OWNER_KEY_PLACEHOLDER = "<owner-assigned>"
_NEXT_STEPS = (
    "owner signs the exact canonical plugin-package manifest",
    "Export-V3 binds the signed statement and explicit trusted public key",
    "unchanged schema-v4 qualification produces the immutable bundle",
    "owner seals and signs the Capsule/OCI statement under its release role",
    "dual-trust admission enters LocalRuntimeHost before Provider construction",
)
_TOP_LEVEL = {
    "schema_version",
    "kind",
    "status",
    "product_win",
    "plugin_package",
    "requested_signature",
    "next_steps",
}
_PLUGIN_FIELDS = {
    "manifest_path",
    "manifest_sha256",
    "wheelhouse_path",
    "distribution",
    "version",
    "runtime_abi",
    "dependency_lock",
    "entrypoints",
}
_SIGNATURE_FIELDS = {
    "algorithm",
    "key_id",
    "key_role",
    "output_path",
    "private_key_policy",
}
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _canonical_json_bytes(value: object) -> bytes:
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


def _mapping(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExportError(f"{label} must be an object")
    return value


def _relative(value: object, *, label: str) -> Path:
    if not isinstance(value, str) or not value or "\\" in value:
        raise ExportError(f"{label} must be a canonical relative path")
    try:
        relative = ensure_relative_path(value, label=label)
    except ValueError as exc:
        raise ExportError(str(exc)) from exc
    if relative.as_posix() != value:
        raise ExportError(f"{label} must be a canonical relative path")
    return relative


def _regular(path: Path, *, label: str) -> Path:
    candidate = path.expanduser()
    if candidate.is_symlink():
        raise ExportError(f"{label} must not be a symlink: {candidate}")
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise ExportError(f"{label} must be a regular file: {resolved}")
    return resolved


def _reject_symlink_components(root: Path, relative: Path, *, label: str) -> None:
    candidate = root
    for part in relative.parts:
        candidate /= part
        if candidate.is_symlink():
            raise ExportError(f"{label} must not traverse a symlink: {candidate}")


@dataclass(frozen=True)
class ProviderPluginReleaseRequest:
    """Verified handoff from a target producer to an external release owner."""

    path: Path
    manifest_path: Path
    wheelhouse_path: Path
    output_path: Path
    manifest: PluginPackageManifest
    key_role: str
    product_win: bool
    digest: str

    def summary(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": _REQUEST_KIND,
            "status": _REQUEST_STATUS,
            "request_sha256": self.digest,
            "manifest_sha256": sha256_file(self.manifest_path),
            "distribution": self.manifest.distribution,
            "version": self.manifest.version,
            "runtime_abi": self.manifest.runtime_abi.to_dict(),
            "wheel_count": len(self.manifest.dependency_lock.records),
            "entrypoints": [item.to_dict() for item in self.manifest.entrypoints],
            "key_role": self.key_role,
            "requested_output": self.output_path.as_posix(),
            "product_win": self.product_win,
            "private_key_policy": _PRIVATE_KEY_POLICY,
        }


def load_provider_plugin_release_request(
    path: str | Path,
) -> ProviderPluginReleaseRequest:
    """Validate a canonical request and every target-produced byte it names.

    This operation is non-executing. It does not discover/import the plugin and
    does not treat the unsigned request's key placeholder as a trust root.
    """

    request_path = _regular(
        Path(path),
        label="Provider release request",
    )
    try:
        raw = request_path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ExportError(f"cannot read Provider release request: {exc}") from exc
    request = _mapping(value, "Provider release request")
    if raw != _canonical_json_bytes(request):
        raise ExportError("Provider release request JSON is not canonical")
    if set(request) != _TOP_LEVEL:
        raise ExportError("Provider release request has an invalid schema")
    if (
        request.get("schema_version") != 1
        or request.get("kind") != _REQUEST_KIND
        or request.get("status") != _REQUEST_STATUS
        or request.get("product_win") is not False
        or request.get("next_steps") != list(_NEXT_STEPS)
    ):
        raise ExportError("Provider release request has invalid authority fields")

    plugin = _mapping(request.get("plugin_package"), "plugin_package")
    signature = _mapping(request.get("requested_signature"), "requested_signature")
    if set(plugin) != _PLUGIN_FIELDS or set(signature) != _SIGNATURE_FIELDS:
        raise ExportError("Provider release request nested schema is invalid")
    if (
        signature.get("algorithm") != "ed25519"
        or signature.get("key_id") != _OWNER_KEY_PLACEHOLDER
        or signature.get("key_role") != "provider-plugin-publisher"
        or signature.get("private_key_policy") != _PRIVATE_KEY_POLICY
    ):
        raise ExportError("Provider release request signature policy is invalid")

    manifest_relative = _relative(
        plugin.get("manifest_path"), label="plugin manifest path"
    )
    wheelhouse_relative = _relative(
        plugin.get("wheelhouse_path"), label="plugin wheelhouse path"
    )
    output_relative = _relative(
        signature.get("output_path"), label="signed plugin output path"
    )
    root = request_path.parent
    _reject_symlink_components(root, manifest_relative, label="plugin manifest path")
    _reject_symlink_components(root, wheelhouse_relative, label="plugin wheelhouse path")
    _reject_symlink_components(root, output_relative, label="signed plugin output path")
    manifest_path = _regular(root / manifest_relative, label="plugin package manifest")
    wheelhouse_candidate = root / wheelhouse_relative
    if wheelhouse_candidate.is_symlink():
        raise ExportError(
            f"plugin wheelhouse must not be a symlink: {wheelhouse_candidate}"
        )
    wheelhouse_path = wheelhouse_candidate.resolve()
    if not wheelhouse_path.is_dir():
        raise ExportError(
            f"plugin wheelhouse must be a regular directory: {wheelhouse_path}"
        )
    if not manifest_path.is_relative_to(root) or not wheelhouse_path.is_relative_to(root):
        raise ExportError("Provider release inputs must remain under the request root")
    if output_relative == manifest_relative or output_relative == Path(request_path.name):
        raise ExportError("signed plugin output overlaps a release input")
    output_path = (root / output_relative).resolve()
    if not output_path.is_relative_to(root):
        raise ExportError("signed plugin output must remain under the request root")
    if output_path.is_relative_to(wheelhouse_path):
        raise ExportError("signed plugin output must not mutate the locked wheelhouse")
    requested_hash = plugin.get("manifest_sha256")
    if (
        not isinstance(requested_hash, str)
        or _SHA256.fullmatch(requested_hash) is None
        or requested_hash != sha256_file(manifest_path)
    ):
        raise ExportError("plugin manifest hash differs from the release request")
    try:
        manifest = PluginPackageManifest.from_json_bytes(manifest_path.read_bytes())
        manifest.dependency_lock.verify(wheelhouse_path)
    except (OSError, PluginPackageError, SupplyChainError) as exc:
        raise ExportError(f"Provider release package closure is invalid: {exc}") from exc
    expected_plugin = {
        "manifest_path": manifest_relative.as_posix(),
        "manifest_sha256": requested_hash,
        "wheelhouse_path": wheelhouse_relative.as_posix(),
        "distribution": manifest.distribution,
        "version": manifest.version,
        "runtime_abi": manifest.runtime_abi.to_dict(),
        "dependency_lock": manifest.dependency_lock.to_dict(),
        "entrypoints": [item.to_dict() for item in manifest.entrypoints],
    }
    if plugin != expected_plugin:
        raise ExportError(
            "plugin package semantics differ from the Provider release request"
        )
    return ProviderPluginReleaseRequest(
        path=request_path,
        manifest_path=manifest_path,
        wheelhouse_path=wheelhouse_path,
        output_path=output_relative,
        manifest=manifest,
        key_role=signature["key_role"],
        product_win=request["product_win"],
        digest=hashlib.sha256(raw).hexdigest(),
    )


def fulfill_provider_plugin_release_request(
    request: str | Path,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
    output: str | Path,
) -> tuple[Path, SignedPluginPackageManifest]:
    """Sign one verified request without copying or serializing its private key."""

    admitted = load_provider_plugin_release_request(request)
    if key_id == _OWNER_KEY_PLACEHOLDER:
        raise ExportError("owner must replace the release-request key placeholder")
    requested_destination = Path(output).expanduser()
    destination = requested_destination.parent.resolve() / requested_destination.name
    expected_destination = admitted.path.parent / admitted.output_path
    if destination != expected_destination:
        raise ExportError(
            "signed output path differs from the Provider release request: "
            f"expected {expected_destination}"
        )
    if destination == admitted.path or destination == admitted.manifest_path:
        raise ExportError("signed output overlaps a release input")
    if destination.is_relative_to(admitted.wheelhouse_path):
        raise ExportError("signed output must not mutate the locked wheelhouse")
    signed = sign_plugin_package(
        admitted.manifest,
        key_id=key_id,
        private_key=private_key,
    )
    # Re-open every unsigned input immediately before publication. A concurrent
    # target mutation invalidates the handoff instead of producing mixed-time
    # release evidence.
    if load_provider_plugin_release_request(request) != admitted:
        raise ExportError("Provider release request changed before publication")
    published = publish_signed_plugin_package(signed, destination)
    try:
        if SignedPluginPackageManifest.from_json_bytes(published.read_bytes()) != signed:
            raise ExportError("published plugin statement differs after publication")
    except (OSError, PluginPackageError) as exc:
        raise ExportError(f"cannot verify published plugin statement: {exc}") from exc
    return published, signed


__all__ = [
    "ProviderPluginReleaseRequest",
    "fulfill_provider_plugin_release_request",
    "load_provider_plugin_release_request",
]
