"""Canonical host-owned configuration for the OpenAI Gateway listener."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .artifacts.server_runtime import (
    read_service_bearer_token_file,
    regular_file,
)
from .control_plane import (
    DeploymentControlError,
    DeploymentHealthConfig,
)
from .openai_gateway import (
    OpenAIGatewayAlias,
    OpenAIGatewayAsgiApplication,
    OpenAIGenerationGateway,
)
from .runtime import (
    AuthenticatedPrincipal,
    StaticTokenAuthenticator,
    TenantAdmissionController,
    TenantPolicy,
)

_SCHEMA = "enginetailor.inference-listener.v1"
_MAX_MANIFEST_BYTES = 1024 * 1024


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DeploymentControlError(f"{label} must be canonical non-empty text")
    return value


def _absolute_path(value: object, label: str) -> Path:
    text = _text(value, label)
    path = Path(text)
    if not path.is_absolute():
        raise DeploymentControlError(f"{label} must be absolute")
    return path


def _object(value: object, fields: set[str], label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or set(value) != fields:
        raise DeploymentControlError(f"{label} has an invalid schema")
    return value


@dataclass(frozen=True)
class InferencePrincipalFile:
    """One externally stored bearer credential and its admitted identity."""

    subject: str
    tenant_id: str
    scopes: tuple[str, ...]
    bearer_token_file: Path

    def __post_init__(self) -> None:
        _text(self.subject, "inference principal subject")
        _text(self.tenant_id, "inference principal tenant_id")
        if (
            not isinstance(self.scopes, tuple)
            or not self.scopes
            or any(not isinstance(scope, str) or not scope for scope in self.scopes)
            or self.scopes != tuple(sorted(set(self.scopes)))
        ):
            raise DeploymentControlError(
                "inference principal scopes must be sorted, unique, and non-empty"
            )
        if not isinstance(self.bearer_token_file, Path) or not (
            self.bearer_token_file.is_absolute()
        ):
            raise DeploymentControlError(
                "inference principal bearer_token_file must be absolute"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "bearer_token_file": str(self.bearer_token_file),
            "scopes": list(self.scopes),
            "subject": self.subject,
            "tenant_id": self.tenant_id,
        }

    @classmethod
    def from_dict(cls, value: object) -> InferencePrincipalFile:
        data = _object(
            value,
            {"bearer_token_file", "scopes", "subject", "tenant_id"},
            "inference principal",
        )
        scopes = data["scopes"]
        if not isinstance(scopes, list):
            raise DeploymentControlError("inference principal scopes must be an array")
        return cls(
            subject=_text(data["subject"], "inference principal subject"),
            tenant_id=_text(data["tenant_id"], "inference principal tenant_id"),
            scopes=tuple(scopes),
            bearer_token_file=_absolute_path(
                data["bearer_token_file"],
                "inference principal bearer_token_file",
            ),
        )


@dataclass(frozen=True)
class InferenceTenantPolicy:
    tenant_id: str
    max_concurrent_requests: int
    requests_per_second: float
    burst: int
    required_scope: str = "inference.generate"

    def __post_init__(self) -> None:
        _text(self.tenant_id, "inference tenant_id")
        try:
            TenantPolicy(
                max_concurrent_requests=self.max_concurrent_requests,
                requests_per_second=self.requests_per_second,
                burst=self.burst,
                required_scope=self.required_scope,
            )
        except (TypeError, ValueError) as exc:
            raise DeploymentControlError("inference tenant policy is invalid") from exc

    def runtime_policy(self) -> TenantPolicy:
        return TenantPolicy(
            max_concurrent_requests=self.max_concurrent_requests,
            requests_per_second=self.requests_per_second,
            burst=self.burst,
            required_scope=self.required_scope,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "burst": self.burst,
            "max_concurrent_requests": self.max_concurrent_requests,
            "requests_per_second": self.requests_per_second,
            "required_scope": self.required_scope,
            "tenant_id": self.tenant_id,
        }

    @classmethod
    def from_dict(cls, value: object) -> InferenceTenantPolicy:
        data = _object(
            value,
            {
                "burst",
                "max_concurrent_requests",
                "requests_per_second",
                "required_scope",
                "tenant_id",
            },
            "inference tenant policy",
        )
        return cls(
            tenant_id=data["tenant_id"],
            max_concurrent_requests=data["max_concurrent_requests"],
            requests_per_second=data["requests_per_second"],
            burst=data["burst"],
            required_scope=data["required_scope"],
        )


@dataclass(frozen=True)
class InferenceListenerManifest:
    """Credential-free immutable wiring for one inference listener."""

    aliases: tuple[OpenAIGatewayAlias, ...]
    principals: tuple[InferencePrincipalFile, ...]
    tenant_policies: tuple[InferenceTenantPolicy, ...]
    listener: DeploymentHealthConfig
    default_alias: str | None = None
    max_request_bytes: int = 1024 * 1024

    def __post_init__(self) -> None:
        if (
            not isinstance(self.aliases, tuple)
            or not self.aliases
            or any(not isinstance(item, OpenAIGatewayAlias) for item in self.aliases)
            or tuple(item.alias for item in self.aliases)
            != tuple(sorted({item.alias for item in self.aliases}))
        ):
            raise DeploymentControlError(
                "inference aliases must be sorted and unique"
            )
        if self.default_alias is not None and self.default_alias not in {
            item.alias for item in self.aliases
        }:
            raise DeploymentControlError(
                "inference default_alias must name a configured alias"
            )
        if (
            not isinstance(self.principals, tuple)
            or not self.principals
            or any(
                not isinstance(item, InferencePrincipalFile)
                for item in self.principals
            )
        ):
            raise DeploymentControlError(
                "inference principals must be sorted and unique"
            )
        principal_keys = tuple(
            (item.tenant_id, item.subject) for item in self.principals
        )
        if (
            principal_keys != tuple(sorted(set(principal_keys)))
            or len({item.bearer_token_file for item in self.principals})
            != len(self.principals)
        ):
            raise DeploymentControlError(
                "inference principals must be sorted and unique"
            )
        if (
            not isinstance(self.tenant_policies, tuple)
            or not self.tenant_policies
            or any(
                not isinstance(item, InferenceTenantPolicy)
                for item in self.tenant_policies
            )
        ):
            raise DeploymentControlError(
                "inference tenant policies must be sorted and unique"
            )
        policy_ids = tuple(item.tenant_id for item in self.tenant_policies)
        if policy_ids != tuple(sorted(set(policy_ids))):
            raise DeploymentControlError(
                "inference tenant policies must be sorted and unique"
            )
        if {item.tenant_id for item in self.principals} != set(policy_ids):
            raise DeploymentControlError(
                "inference principals and tenant policies must cover the same tenants"
            )
        policies = {item.tenant_id: item for item in self.tenant_policies}
        for tenant_id, policy in policies.items():
            required = policy.required_scope
            if not any(
                item.tenant_id == tenant_id and required in item.scopes
                for item in self.principals
            ):
                raise DeploymentControlError(
                    "each inference tenant requires a principal with its serving scope"
                )
        if not isinstance(self.listener, DeploymentHealthConfig):
            raise DeploymentControlError("inference listener config is invalid")
        if (
            isinstance(self.max_request_bytes, bool)
            or not isinstance(self.max_request_bytes, int)
            or not 1 <= self.max_request_bytes <= 64 * 1024 * 1024
        ):
            raise DeploymentControlError(
                "inference max_request_bytes must be in [1, 67108864]"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "aliases": [item.to_dict() for item in self.aliases],
            "default_alias": self.default_alias,
            "listener": self.listener.to_dict(),
            "max_request_bytes": self.max_request_bytes,
            "principals": [item.to_dict() for item in self.principals],
            "schema": _SCHEMA,
            "tenant_policies": [item.to_dict() for item in self.tenant_policies],
        }

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> InferenceListenerManifest:
        if not isinstance(raw, bytes):
            raise TypeError("inference listener manifest must be bytes")
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise DeploymentControlError(
                "inference listener manifest exceeds the size limit"
            )
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeploymentControlError(
                "inference listener manifest is not valid JSON"
            ) from exc
        data = _object(
            value,
            {
                "aliases",
                "default_alias",
                "listener",
                "max_request_bytes",
                "principals",
                "schema",
                "tenant_policies",
            },
            "inference listener manifest",
        )
        if data["schema"] != _SCHEMA:
            raise DeploymentControlError("inference listener schema is unsupported")
        for name in ("aliases", "principals", "tenant_policies"):
            if not isinstance(data[name], list):
                raise DeploymentControlError(f"inference {name} must be an array")
        if data["default_alias"] is not None and not isinstance(
            data["default_alias"], str
        ):
            raise DeploymentControlError(
                "inference default_alias must be null or text"
            )
        manifest = cls(
            aliases=tuple(
                OpenAIGatewayAlias.from_dict(item) for item in data["aliases"]
            ),
            principals=tuple(
                InferencePrincipalFile.from_dict(item)
                for item in data["principals"]
            ),
            tenant_policies=tuple(
                InferenceTenantPolicy.from_dict(item)
                for item in data["tenant_policies"]
            ),
            listener=DeploymentHealthConfig.from_dict(data["listener"]),
            default_alias=data["default_alias"],
            max_request_bytes=data["max_request_bytes"],
        )
        if raw != manifest.to_json_bytes():
            raise DeploymentControlError(
                "inference listener manifest JSON is not canonical"
            )
        return manifest


@dataclass(frozen=True)
class InferenceListenerAssembly:
    app: OpenAIGatewayAsgiApplication
    admission: TenantAdmissionController
    listener: DeploymentHealthConfig


@dataclass(frozen=True)
class PreparedInferenceListener:
    """Locally admitted listener state awaiting a deployment Gateway."""

    manifest: InferenceListenerManifest
    admission: TenantAdmissionController

    def bind(self, gateway: OpenAIGenerationGateway) -> InferenceListenerAssembly:
        if not isinstance(gateway, OpenAIGenerationGateway):
            raise TypeError("gateway must implement OpenAIGenerationGateway")
        app = OpenAIGatewayAsgiApplication(
            gateway,
            aliases=self.manifest.aliases,
            admission=self.admission,
            default_alias=self.manifest.default_alias,
            max_request_bytes=self.manifest.max_request_bytes,
        )
        return InferenceListenerAssembly(
            app,
            self.admission,
            self.manifest.listener,
        )


def prepare_inference_listener(
    manifest: InferenceListenerManifest,
) -> PreparedInferenceListener:
    """Read all local credentials/TLS inputs before any remote deployment I/O."""
    if not isinstance(manifest, InferenceListenerManifest):
        raise TypeError("manifest must be an InferenceListenerManifest")
    credentials: dict[str, AuthenticatedPrincipal] = {}
    for item in manifest.principals:
        token = read_service_bearer_token_file(
            item.bearer_token_file,
            service_name="Inference listener",
        )
        if token in credentials:
            raise DeploymentControlError(
                "inference bearer-token files must contain unique credentials"
            )
        credentials[token] = AuthenticatedPrincipal(
            subject=item.subject,
            tenant_id=item.tenant_id,
            scopes=frozenset(item.scopes),
        )
    if manifest.listener.tls_certificate is not None:
        regular_file(
            manifest.listener.tls_certificate,
            label="Inference listener TLS certificate",
            owner_only=False,
        )
        regular_file(
            manifest.listener.tls_private_key,
            label="Inference listener TLS private key",
            owner_only=True,
        )
    admission = TenantAdmissionController(
        authenticator=StaticTokenAuthenticator(credentials),
        policies={
            item.tenant_id: item.runtime_policy()
            for item in manifest.tenant_policies
        },
    )
    return PreparedInferenceListener(manifest, admission)


def assemble_inference_listener(
    manifest: InferenceListenerManifest,
    gateway: OpenAIGenerationGateway,
) -> InferenceListenerAssembly:
    """Validate every local secret/TLS input before constructing HTTP state."""
    return prepare_inference_listener(manifest).bind(gateway)


__all__ = [
    "InferenceListenerAssembly",
    "InferenceListenerManifest",
    "InferencePrincipalFile",
    "InferenceTenantPolicy",
    "PreparedInferenceListener",
    "assemble_inference_listener",
    "prepare_inference_listener",
]
