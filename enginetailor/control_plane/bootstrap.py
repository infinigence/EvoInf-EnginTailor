"""Canonical owner configuration for a deployable ENGINETAILOR control-plane unit."""

from __future__ import annotations

import ipaddress
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from ..runtime.contracts import DeploymentPolicy, RuntimeContractError
from .deployment import DeploymentControlError
from .service import DeploymentServiceConfig

_SCHEMA_V1 = "enginetailor.deployment-bootstrap.v1"
_SCHEMA_V2 = "enginetailor.deployment-bootstrap.v2"
_SCHEMA_V3 = "enginetailor.deployment-bootstrap.v3"
_MAX_MANIFEST_BYTES = 1024 * 1024


def _object(value: object, expected: set[str], label: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping) or set(value) != expected:
        raise DeploymentControlError(f"{label} has an invalid schema")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        raise DeploymentControlError(f"{label} must be non-empty canonical text")
    return value


def _absolute_path(value: object, label: str) -> Path:
    path = Path(_text(value, label))
    if not path.is_absolute():
        raise DeploymentControlError(f"{label} must be an absolute path")
    return path


def _positive_int(value: object, label: str, *, maximum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 1 <= value <= maximum
    ):
        raise DeploymentControlError(f"{label} must be an integer in [1, {maximum}]")
    return value


@dataclass(frozen=True)
class RemoteAuthorityConfig:
    """One credential-file-backed HTTPS read authority."""

    base_url: str
    bearer_token_file: Path
    timeout_ms: int = 10_000
    max_response_bytes: int = 8 * 1024 * 1024
    allow_insecure: bool = False

    def __post_init__(self) -> None:
        _text(self.base_url, "authority base_url")
        parsed = urlsplit(self.base_url)
        allowed_schemes = {"https", "http"} if self.allow_insecure else {"https"}
        if (
            parsed.scheme not in allowed_schemes
            or not parsed.netloc
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise DeploymentControlError(
                "authority base_url must be an HTTPS origin/path without credentials, "
                "query, or fragment"
            )
        if (
            not isinstance(self.bearer_token_file, Path)
            or not self.bearer_token_file.is_absolute()
        ):
            raise DeploymentControlError(
                "authority bearer_token_file must be an absolute pathlib.Path"
            )
        _positive_int(self.timeout_ms, "authority timeout_ms", maximum=3_600_000)
        _positive_int(
            self.max_response_bytes,
            "authority max_response_bytes",
            maximum=64 * 1024 * 1024,
        )
        if not isinstance(self.allow_insecure, bool):
            raise DeploymentControlError("authority allow_insecure must be boolean")

    def to_dict(self) -> dict[str, object]:
        return {
            "allow_insecure": self.allow_insecure,
            "base_url": self.base_url,
            "bearer_token_file": str(self.bearer_token_file),
            "max_response_bytes": self.max_response_bytes,
            "timeout_ms": self.timeout_ms,
        }

    @classmethod
    def from_dict(cls, value: object) -> RemoteAuthorityConfig:
        data = _object(
            value,
            {
                "allow_insecure",
                "base_url",
                "bearer_token_file",
                "max_response_bytes",
                "timeout_ms",
            },
            "remote authority config",
        )
        return cls(
            base_url=_text(data["base_url"], "authority base_url"),
            bearer_token_file=_absolute_path(
                data["bearer_token_file"],
                "authority bearer_token_file",
            ),
            timeout_ms=_positive_int(
                data["timeout_ms"],
                "authority timeout_ms",
                maximum=3_600_000,
            ),
            max_response_bytes=_positive_int(
                data["max_response_bytes"],
                "authority max_response_bytes",
                maximum=64 * 1024 * 1024,
            ),
            allow_insecure=data["allow_insecure"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ReplicaClientConfig:
    """Credential-free manifest paths for membership and remote data-plane join."""

    membership_authority: RemoteAuthorityConfig
    gateway_bearer_token_file: Path
    tls_ca_certificate: Path | None = None
    poll_interval_ms: int = 1_000
    timeout_ms: int = 10_000
    max_response_bytes: int = 1024 * 1024
    max_event_bytes: int = 1024 * 1024
    max_stream_bytes: int = 64 * 1024 * 1024
    circuit_failure_threshold: int = 3
    circuit_reset_ms: int = 5_000
    max_affinity_entries: int = 65_536

    def __post_init__(self) -> None:
        if not isinstance(self.membership_authority, RemoteAuthorityConfig):
            raise DeploymentControlError("replica membership authority is invalid")
        if not isinstance(self.gateway_bearer_token_file, Path) or not (
            self.gateway_bearer_token_file.is_absolute()
        ):
            raise DeploymentControlError(
                "replica client gateway_bearer_token_file must be an absolute "
                "pathlib.Path"
            )
        if self.tls_ca_certificate is not None and (
            not isinstance(self.tls_ca_certificate, Path)
            or not self.tls_ca_certificate.is_absolute()
        ):
            raise DeploymentControlError(
                "replica client tls_ca_certificate must be an absolute pathlib.Path"
            )
        _positive_int(
            self.poll_interval_ms,
            "replica poll_interval_ms",
            maximum=3_600_000,
        )
        _positive_int(self.timeout_ms, "replica timeout_ms", maximum=3_600_000)
        for name in ("max_response_bytes", "max_event_bytes", "max_stream_bytes"):
            _positive_int(
                getattr(self, name),
                f"replica {name}",
                maximum=64 * 1024 * 1024,
            )
        _positive_int(
            self.circuit_failure_threshold,
            "replica circuit_failure_threshold",
            maximum=1_000_000,
        )
        _positive_int(
            self.circuit_reset_ms,
            "replica circuit_reset_ms",
            maximum=3_600_000,
        )
        _positive_int(
            self.max_affinity_entries,
            "replica max_affinity_entries",
            maximum=1_000_000,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "circuit_failure_threshold": self.circuit_failure_threshold,
            "circuit_reset_ms": self.circuit_reset_ms,
            "gateway_bearer_token_file": str(self.gateway_bearer_token_file),
            "max_affinity_entries": self.max_affinity_entries,
            "max_event_bytes": self.max_event_bytes,
            "max_response_bytes": self.max_response_bytes,
            "max_stream_bytes": self.max_stream_bytes,
            "membership_authority": self.membership_authority.to_dict(),
            "poll_interval_ms": self.poll_interval_ms,
            "timeout_ms": self.timeout_ms,
            "tls_ca_certificate": (
                None
                if self.tls_ca_certificate is None
                else str(self.tls_ca_certificate)
            ),
        }

    @classmethod
    def from_dict(cls, value: object) -> ReplicaClientConfig:
        fields = {
            "circuit_failure_threshold",
            "circuit_reset_ms",
            "gateway_bearer_token_file",
            "max_affinity_entries",
            "max_event_bytes",
            "max_response_bytes",
            "max_stream_bytes",
            "membership_authority",
            "poll_interval_ms",
            "timeout_ms",
            "tls_ca_certificate",
        }
        data = _object(value, fields, "replica client config")
        ca = data["tls_ca_certificate"]
        if ca is not None and not isinstance(ca, str):
            raise DeploymentControlError(
                "replica tls_ca_certificate must be null or text"
            )
        return cls(
            membership_authority=RemoteAuthorityConfig.from_dict(
                data["membership_authority"]
            ),
            gateway_bearer_token_file=_absolute_path(
                data["gateway_bearer_token_file"],
                "replica gateway bearer_token_file",
            ),
            tls_ca_certificate=(
                None
                if ca is None
                else _absolute_path(ca, "replica TLS CA certificate")
            ),
            poll_interval_ms=_positive_int(
                data["poll_interval_ms"],
                "replica poll_interval_ms",
                maximum=3_600_000,
            ),
            timeout_ms=_positive_int(
                data["timeout_ms"], "replica timeout_ms", maximum=3_600_000
            ),
            max_response_bytes=_positive_int(
                data["max_response_bytes"],
                "replica max_response_bytes",
                maximum=64 * 1024 * 1024,
            ),
            max_event_bytes=_positive_int(
                data["max_event_bytes"],
                "replica max_event_bytes",
                maximum=64 * 1024 * 1024,
            ),
            max_stream_bytes=_positive_int(
                data["max_stream_bytes"],
                "replica max_stream_bytes",
                maximum=64 * 1024 * 1024,
            ),
            circuit_failure_threshold=_positive_int(
                data["circuit_failure_threshold"],
                "replica circuit_failure_threshold",
                maximum=1_000_000,
            ),
            circuit_reset_ms=_positive_int(
                data["circuit_reset_ms"],
                "replica circuit_reset_ms",
                maximum=3_600_000,
            ),
            max_affinity_entries=_positive_int(
                data["max_affinity_entries"],
                "replica max_affinity_entries",
                maximum=1_000_000,
            ),
        )


@dataclass(frozen=True)
class TrustedKeyFile:
    key_id: str
    path: Path

    def __post_init__(self) -> None:
        _text(self.key_id, "trusted key id")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise DeploymentControlError(
                "trusted public-key path must be an absolute pathlib.Path"
            )

    def to_dict(self) -> dict[str, str]:
        return {"key_id": self.key_id, "path": str(self.path)}

    @classmethod
    def from_dict(cls, value: object) -> TrustedKeyFile:
        data = _object(value, {"key_id", "path"}, "trusted key record")
        return cls(
            _text(data["key_id"], "trusted key id"),
            _absolute_path(data["path"], "trusted public-key path"),
        )


@dataclass(frozen=True)
class CapsuleModelDirectory:
    capsule_id: str
    path: Path

    def __post_init__(self) -> None:
        _text(self.capsule_id, "model-directory Capsule id")
        if not isinstance(self.path, Path) or not self.path.is_absolute():
            raise DeploymentControlError(
                "model-directory path must be an absolute pathlib.Path"
            )

    def to_dict(self) -> dict[str, str]:
        return {"capsule_id": self.capsule_id, "path": str(self.path)}

    @classmethod
    def from_dict(cls, value: object) -> CapsuleModelDirectory:
        data = _object(value, {"capsule_id", "path"}, "model-directory record")
        return cls(
            _text(data["capsule_id"], "model-directory Capsule id"),
            _absolute_path(data["path"], "model-directory path"),
        )


@dataclass(frozen=True)
class AliasDeploymentPolicy:
    alias: str
    policy: DeploymentPolicy

    def __post_init__(self) -> None:
        _text(self.alias, "deployment alias")
        if not isinstance(self.policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")

    def to_dict(self) -> dict[str, object]:
        return {"alias": self.alias, "policy": self.policy.to_dict()}

    @classmethod
    def from_dict(cls, value: object) -> AliasDeploymentPolicy:
        data = _object(value, {"alias", "policy"}, "alias policy record")
        try:
            policy = DeploymentPolicy.from_dict(data["policy"])
        except RuntimeContractError as exc:
            raise DeploymentControlError("alias deployment policy is invalid") from exc
        return cls(_text(data["alias"], "deployment alias"), policy)


@dataclass(frozen=True)
class OciBootstrapConfig:
    cache_root: Path
    docker_executable: Path
    environment_file: Path
    model_directories: tuple[CapsuleModelDirectory, ...]

    def __post_init__(self) -> None:
        for name in ("cache_root", "docker_executable", "environment_file"):
            path = getattr(self, name)
            if not isinstance(path, Path) or not path.is_absolute():
                raise DeploymentControlError(
                    f"OCI {name} must be an absolute pathlib.Path"
                )
        if not isinstance(self.model_directories, tuple) or any(
            not isinstance(item, CapsuleModelDirectory)
            for item in self.model_directories
        ):
            raise DeploymentControlError(
                "OCI model_directories must contain CapsuleModelDirectory values"
            )
        capsule_ids = tuple(item.capsule_id for item in self.model_directories)
        if capsule_ids != tuple(sorted(set(capsule_ids))):
            raise DeploymentControlError(
                "OCI model directories must be sorted and unique by Capsule id"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "cache_root": str(self.cache_root),
            "docker_executable": str(self.docker_executable),
            "environment_file": str(self.environment_file),
            "model_directories": [item.to_dict() for item in self.model_directories],
        }

    @classmethod
    def from_dict(cls, value: object) -> OciBootstrapConfig:
        data = _object(
            value,
            {
                "cache_root",
                "docker_executable",
                "environment_file",
                "model_directories",
            },
            "OCI bootstrap config",
        )
        records = data["model_directories"]
        if not isinstance(records, list):
            raise DeploymentControlError("OCI model_directories must be an array")
        return cls(
            cache_root=_absolute_path(data["cache_root"], "OCI cache_root"),
            docker_executable=_absolute_path(
                data["docker_executable"],
                "OCI docker_executable",
            ),
            environment_file=_absolute_path(
                data["environment_file"],
                "OCI environment_file",
            ),
            model_directories=tuple(
                CapsuleModelDirectory.from_dict(item) for item in records
            ),
        )


@dataclass(frozen=True)
class DeploymentHealthConfig:
    host: str = "127.0.0.1"
    port: int = 8082
    tls_certificate: Path | None = None
    tls_private_key: Path | None = None
    allow_insecure_public: bool = False

    def __post_init__(self) -> None:
        host = _text(self.host, "health host")
        _positive_int(self.port, "health port", maximum=65_535)
        if (self.tls_certificate is None) != (self.tls_private_key is None):
            raise DeploymentControlError(
                "health TLS certificate and private key must be supplied together"
            )
        for name in ("tls_certificate", "tls_private_key"):
            path = getattr(self, name)
            if path is not None and (
                not isinstance(path, Path) or not path.is_absolute()
            ):
                raise DeploymentControlError(
                    f"health {name} must be null or an absolute pathlib.Path"
                )
        if not isinstance(self.allow_insecure_public, bool):
            raise DeploymentControlError("health allow_insecure_public must be boolean")
        try:
            loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
        except ValueError:
            loopback = False
        if (
            not loopback
            and self.tls_certificate is None
            and not self.allow_insecure_public
        ):
            raise DeploymentControlError(
                "non-loopback health listener requires TLS or explicit insecure opt-in"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "allow_insecure_public": self.allow_insecure_public,
            "host": self.host,
            "port": self.port,
            "tls_certificate": (
                None if self.tls_certificate is None else str(self.tls_certificate)
            ),
            "tls_private_key": (
                None if self.tls_private_key is None else str(self.tls_private_key)
            ),
        }

    @classmethod
    def from_dict(cls, value: object) -> DeploymentHealthConfig:
        data = _object(
            value,
            {
                "allow_insecure_public",
                "host",
                "port",
                "tls_certificate",
                "tls_private_key",
            },
            "deployment health config",
        )
        for name in ("tls_certificate", "tls_private_key"):
            if data[name] is not None and not isinstance(data[name], str):
                raise DeploymentControlError(f"health {name} must be null or text")
        return cls(
            host=_text(data["host"], "health host"),
            port=_positive_int(data["port"], "health port", maximum=65_535),
            tls_certificate=(
                None
                if data["tls_certificate"] is None
                else _absolute_path(data["tls_certificate"], "health TLS certificate")
            ),
            tls_private_key=(
                None
                if data["tls_private_key"] is None
                else _absolute_path(data["tls_private_key"], "health TLS private key")
            ),
            allow_insecure_public=data["allow_insecure_public"],  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class ReplicaGatewayListenerConfig:
    """Owner paths and bounds for one worker's internal generation listener."""

    listener: DeploymentHealthConfig
    bearer_token_file: Path
    max_request_bytes: int = 1024 * 1024
    max_event_bytes: int = 1024 * 1024
    max_stream_bytes: int = 64 * 1024 * 1024
    max_route_leases: int = 65_536
    route_ttl_ms: int = 10_000

    def __post_init__(self) -> None:
        if not isinstance(self.listener, DeploymentHealthConfig):
            raise DeploymentControlError("replica gateway listener is invalid")
        if not isinstance(self.bearer_token_file, Path) or not (
            self.bearer_token_file.is_absolute()
        ):
            raise DeploymentControlError(
                "replica gateway bearer_token_file must be an absolute pathlib.Path"
            )
        for name in ("max_request_bytes", "max_event_bytes", "max_stream_bytes"):
            _positive_int(
                getattr(self, name),
                f"replica listener {name}",
                maximum=64 * 1024 * 1024,
            )
        _positive_int(
            self.max_route_leases,
            "replica listener max_route_leases",
            maximum=1_000_000,
        )
        _positive_int(
            self.route_ttl_ms,
            "replica listener route_ttl_ms",
            maximum=3_600_000,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "bearer_token_file": str(self.bearer_token_file),
            "listener": self.listener.to_dict(),
            "max_event_bytes": self.max_event_bytes,
            "max_request_bytes": self.max_request_bytes,
            "max_route_leases": self.max_route_leases,
            "max_stream_bytes": self.max_stream_bytes,
            "route_ttl_ms": self.route_ttl_ms,
        }

    @classmethod
    def from_dict(cls, value: object) -> ReplicaGatewayListenerConfig:
        fields = {
            "bearer_token_file",
            "listener",
            "max_event_bytes",
            "max_request_bytes",
            "max_route_leases",
            "max_stream_bytes",
            "route_ttl_ms",
        }
        data = _object(value, fields, "replica gateway listener config")
        return cls(
            listener=DeploymentHealthConfig.from_dict(data["listener"]),
            bearer_token_file=_absolute_path(
                data["bearer_token_file"],
                "replica gateway bearer_token_file",
            ),
            max_request_bytes=_positive_int(
                data["max_request_bytes"],
                "replica listener max_request_bytes",
                maximum=64 * 1024 * 1024,
            ),
            max_event_bytes=_positive_int(
                data["max_event_bytes"],
                "replica listener max_event_bytes",
                maximum=64 * 1024 * 1024,
            ),
            max_stream_bytes=_positive_int(
                data["max_stream_bytes"],
                "replica listener max_stream_bytes",
                maximum=64 * 1024 * 1024,
            ),
            max_route_leases=_positive_int(
                data["max_route_leases"],
                "replica listener max_route_leases",
                maximum=1_000_000,
            ),
            route_ttl_ms=_positive_int(
                data["route_ttl_ms"],
                "replica listener route_ttl_ms",
                maximum=3_600_000,
            ),
        )


@dataclass(frozen=True)
class DeploymentBootstrapManifest:
    """Complete credential-free wiring manifest for one deployment process."""

    catalog: RemoteAuthorityConfig
    release_index: RemoteAuthorityConfig
    capsule_trust_keys: tuple[TrustedKeyFile, ...]
    provider_plugin_trust_keys: tuple[TrustedKeyFile, ...]
    oci: OciBootstrapConfig
    policies: tuple[AliasDeploymentPolicy, ...]
    service: DeploymentServiceConfig
    health: DeploymentHealthConfig
    policy_authority: RemoteAuthorityConfig | None = None
    replica_client: ReplicaClientConfig | None = None
    replica_gateway_listener: ReplicaGatewayListenerConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.catalog, RemoteAuthorityConfig) or not isinstance(
            self.release_index, RemoteAuthorityConfig
        ):
            raise DeploymentControlError("bootstrap authorities are invalid")
        for name in ("capsule_trust_keys", "provider_plugin_trust_keys"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or any(
                not isinstance(item, TrustedKeyFile) for item in values
            ):
                raise DeploymentControlError(f"bootstrap {name} is invalid")
            key_ids = tuple(item.key_id for item in values)
            if key_ids != tuple(sorted(set(key_ids))):
                raise DeploymentControlError(
                    f"bootstrap {name} must be sorted and unique by key id"
                )
        if not self.capsule_trust_keys:
            raise DeploymentControlError(
                "bootstrap requires at least one Capsule trust key"
            )
        if not isinstance(self.oci, OciBootstrapConfig):
            raise DeploymentControlError("bootstrap OCI config is invalid")
        if not isinstance(self.policies, tuple) or any(
            not isinstance(item, AliasDeploymentPolicy) for item in self.policies
        ):
            raise DeploymentControlError("bootstrap policies are invalid")
        aliases = tuple(item.alias for item in self.policies)
        if aliases != tuple(sorted(set(aliases))):
            raise DeploymentControlError(
                "bootstrap policies must be sorted and unique by alias"
            )
        if not isinstance(self.service, DeploymentServiceConfig):
            raise DeploymentControlError("bootstrap service config is invalid")
        if not isinstance(self.health, DeploymentHealthConfig):
            raise DeploymentControlError("bootstrap health config is invalid")
        if self.policy_authority is not None and not isinstance(
            self.policy_authority, RemoteAuthorityConfig
        ):
            raise DeploymentControlError("bootstrap policy authority is invalid")
        if self.policy_authority is not None and self.policies:
            raise DeploymentControlError(
                "remote policy authority and inline static policies are mutually exclusive"
            )
        if self.replica_client is not None and not isinstance(
            self.replica_client, ReplicaClientConfig
        ):
            raise DeploymentControlError("bootstrap replica client is invalid")
        if self.replica_gateway_listener is not None and not isinstance(
            self.replica_gateway_listener, ReplicaGatewayListenerConfig
        ):
            raise DeploymentControlError(
                "bootstrap replica gateway listener is invalid"
            )
        if (
            self.replica_gateway_listener is not None
            and self.replica_gateway_listener.listener.port == self.health.port
        ):
            raise DeploymentControlError(
                "health and replica gateway listeners must use different ports"
            )

    def to_dict(self) -> dict[str, object]:
        replica_enabled = (
            self.replica_client is not None
            or self.replica_gateway_listener is not None
        )
        value = {
            "catalog": self.catalog.to_dict(),
            "health": self.health.to_dict(),
            "oci": self.oci.to_dict(),
            "policies": [item.to_dict() for item in self.policies],
            "release_index": self.release_index.to_dict(),
            "schema": (
                _SCHEMA_V3
                if replica_enabled
                else _SCHEMA_V1
                if self.policy_authority is None
                else _SCHEMA_V2
            ),
            "service": self.service.to_dict(),
            "trust": {
                "capsule": [item.to_dict() for item in self.capsule_trust_keys],
                "provider_plugin": [
                    item.to_dict() for item in self.provider_plugin_trust_keys
                ],
            },
        }
        if replica_enabled:
            value["policy_authority"] = (
                None
                if self.policy_authority is None
                else self.policy_authority.to_dict()
            )
            value["replica_client"] = (
                None if self.replica_client is None else self.replica_client.to_dict()
            )
            value["replica_gateway_listener"] = (
                None
                if self.replica_gateway_listener is None
                else self.replica_gateway_listener.to_dict()
            )
        elif self.policy_authority is not None:
            value["policy_authority"] = self.policy_authority.to_dict()
        return value

    def to_json_bytes(self) -> bytes:
        return (
            json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        ).encode()

    @classmethod
    def from_json_bytes(cls, raw: bytes) -> DeploymentBootstrapManifest:
        if not isinstance(raw, bytes):
            raise TypeError("bootstrap manifest must be bytes")
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise DeploymentControlError("bootstrap manifest exceeds the size limit")
        try:
            value = json.loads(raw)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DeploymentControlError(
                "bootstrap manifest is not valid JSON"
            ) from exc
        if not isinstance(value, Mapping):
            raise DeploymentControlError(
                "deployment bootstrap manifest has an invalid schema"
            )
        schema = value.get("schema")
        if schema == _SCHEMA_V1:
            expected = {
                "catalog",
                "health",
                "oci",
                "policies",
                "release_index",
                "schema",
                "service",
                "trust",
            }
        elif schema == _SCHEMA_V2:
            expected = {
                "catalog",
                "health",
                "oci",
                "policies",
                "policy_authority",
                "release_index",
                "schema",
                "service",
                "trust",
            }
        elif schema == _SCHEMA_V3:
            expected = {
                "catalog",
                "health",
                "oci",
                "policies",
                "policy_authority",
                "release_index",
                "replica_client",
                "replica_gateway_listener",
                "schema",
                "service",
                "trust",
            }
        else:
            raise DeploymentControlError("deployment bootstrap schema is unsupported")
        data = _object(value, expected, "deployment bootstrap manifest")
        trust = _object(
            data["trust"],
            {"capsule", "provider_plugin"},
            "deployment trust config",
        )
        for label, values in (
            ("capsule trust keys", trust["capsule"]),
            ("provider plugin trust keys", trust["provider_plugin"]),
            ("deployment policies", data["policies"]),
        ):
            if not isinstance(values, list):
                raise DeploymentControlError(f"{label} must be an array")
        try:
            service = DeploymentServiceConfig.from_dict(data["service"])
        except (DeploymentControlError, TypeError, ValueError) as exc:
            raise DeploymentControlError(
                "deployment service config is invalid"
            ) from exc
        manifest = cls(
            catalog=RemoteAuthorityConfig.from_dict(data["catalog"]),
            release_index=RemoteAuthorityConfig.from_dict(data["release_index"]),
            capsule_trust_keys=tuple(
                TrustedKeyFile.from_dict(item) for item in trust["capsule"]
            ),
            provider_plugin_trust_keys=tuple(
                TrustedKeyFile.from_dict(item) for item in trust["provider_plugin"]
            ),
            oci=OciBootstrapConfig.from_dict(data["oci"]),
            policies=tuple(
                AliasDeploymentPolicy.from_dict(item) for item in data["policies"]
            ),
            service=service,
            health=DeploymentHealthConfig.from_dict(data["health"]),
            policy_authority=(
                None
                if schema == _SCHEMA_V1 or data["policy_authority"] is None
                else RemoteAuthorityConfig.from_dict(data["policy_authority"])
            ),
            replica_client=(
                None
                if schema != _SCHEMA_V3 or data["replica_client"] is None
                else ReplicaClientConfig.from_dict(data["replica_client"])
            ),
            replica_gateway_listener=(
                None
                if schema != _SCHEMA_V3
                or data["replica_gateway_listener"] is None
                else ReplicaGatewayListenerConfig.from_dict(
                    data["replica_gateway_listener"]
                )
            ),
        )
        if raw != manifest.to_json_bytes():
            raise DeploymentControlError("bootstrap manifest JSON is not canonical")
        return manifest


__all__ = [
    "AliasDeploymentPolicy",
    "CapsuleModelDirectory",
    "DeploymentBootstrapManifest",
    "DeploymentHealthConfig",
    "OciBootstrapConfig",
    "RemoteAuthorityConfig",
    "ReplicaClientConfig",
    "ReplicaGatewayListenerConfig",
    "TrustedKeyFile",
]
