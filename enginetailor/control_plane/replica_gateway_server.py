"""Hardened listener assembly for the internal ReplicaGateway data plane."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..artifacts.server_runtime import (
    read_service_bearer_token_file,
    run_hardened_asgi_server,
)
from .replica_gateway_http import ReplicaGatewayAsgiApplication
from .replica_set import ReplicaGateway


def read_replica_gateway_bearer_token_file(path: str | Path) -> str:
    """Read the owner-only service credential kept outside membership intent."""
    return read_service_bearer_token_file(path, service_name="ReplicaGateway")


def create_replica_gateway_app(
    gateway: ReplicaGateway,
    *,
    bearer_token_file: str | Path,
    max_request_bytes: int = 1024 * 1024,
    max_event_bytes: int = 1024 * 1024,
    max_stream_bytes: int = 64 * 1024 * 1024,
    max_route_leases: int = 65_536,
    route_ttl_seconds: float = 10.0,
) -> ReplicaGatewayAsgiApplication:
    """Bind one already-assembled local Gateway to an authenticated wire app."""
    return ReplicaGatewayAsgiApplication(
        gateway,
        bearer_token=read_replica_gateway_bearer_token_file(bearer_token_file),
        max_request_bytes=max_request_bytes,
        max_event_bytes=max_event_bytes,
        max_stream_bytes=max_stream_bytes,
        max_route_leases=max_route_leases,
        route_ttl_seconds=route_ttl_seconds,
    )


def run_replica_gateway_server(
    gateway: ReplicaGateway,
    *,
    bearer_token_file: str | Path,
    host: str = "127.0.0.1",
    port: int = 8085,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    allow_insecure_public: bool = False,
    max_request_bytes: int = 1024 * 1024,
    max_event_bytes: int = 1024 * 1024,
    max_stream_bytes: int = 64 * 1024 * 1024,
    max_route_leases: int = 65_536,
    route_ttl_seconds: float = 10.0,
    log_level: str = "info",
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run one single-worker internal data plane with fail-closed TLS defaults."""
    run_hardened_asgi_server(
        lambda: create_replica_gateway_app(
            gateway,
            bearer_token_file=bearer_token_file,
            max_request_bytes=max_request_bytes,
            max_event_bytes=max_event_bytes,
            max_stream_bytes=max_stream_bytes,
            max_route_leases=max_route_leases,
            route_ttl_seconds=route_ttl_seconds,
        ),
        service_name="ReplicaGateway",
        host=host,
        port=port,
        tls_certificate=tls_certificate,
        tls_private_key=tls_private_key,
        allow_insecure_public=allow_insecure_public,
        log_level=log_level,
        runner=runner,
    )


__all__ = [
    "create_replica_gateway_app",
    "read_replica_gateway_bearer_token_file",
    "run_replica_gateway_server",
]
