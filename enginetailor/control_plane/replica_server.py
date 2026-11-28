"""Production entry point for the Replica Membership authority."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..artifacts.capsule import CapsuleContractError
from ..artifacts.server_runtime import (
    read_service_bearer_token_file,
    run_hardened_asgi_server,
)
from .replica_authority import LocalReplicaMembershipStorage, ReplicaAuthorityError
from .replica_http import ReplicaMembershipAsgiApplication


def read_replica_membership_bearer_token_file(path: str | Path) -> str:
    """Read an owner-only bearer token without retaining it in membership intent."""
    return read_service_bearer_token_file(
        path,
        service_name="ReplicaMembership",
    )


def create_replica_membership_app(
    storage_root: str | Path,
    *,
    bearer_token_file: str | Path,
    max_request_bytes: int = 1024 * 1024,
) -> ReplicaMembershipAsgiApplication:
    """Construct one authenticated authority over durable membership history."""
    token = read_replica_membership_bearer_token_file(bearer_token_file)
    storage = LocalReplicaMembershipStorage(storage_root)
    storage.load()
    return ReplicaMembershipAsgiApplication(
        storage, bearer_token=token, max_request_bytes=max_request_bytes
    )


def run_replica_membership_server(
    storage_root: str | Path,
    *,
    bearer_token_file: str | Path,
    host: str = "127.0.0.1",
    port: int = 8084,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    allow_insecure_public: bool = False,
    max_request_bytes: int = 1024 * 1024,
    log_level: str = "info",
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run the authority with fail-closed listener and secret defaults."""
    run_hardened_asgi_server(
        lambda: create_replica_membership_app(
            storage_root,
            bearer_token_file=bearer_token_file,
            max_request_bytes=max_request_bytes,
        ),
        service_name="ReplicaMembership",
        host=host,
        port=port,
        tls_certificate=tls_certificate,
        tls_private_key=tls_private_key,
        allow_insecure_public=allow_insecure_public,
        log_level=log_level,
        runner=runner,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m enginetailor.control_plane.replica_server",
        description="run the authenticated ENGINETAILOR ReplicaMembership authority",
    )
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--bearer-token-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8084)
    parser.add_argument("--tls-certificate", type=Path)
    parser.add_argument("--tls-private-key", type=Path)
    parser.add_argument("--allow-insecure-public", action="store_true")
    parser.add_argument("--max-request-bytes", type=int, default=1024 * 1024)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug"),
        default="info",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_replica_membership_server(
            args.storage_root,
            bearer_token_file=args.bearer_token_file,
            host=args.host,
            port=args.port,
            tls_certificate=args.tls_certificate,
            tls_private_key=args.tls_private_key,
            allow_insecure_public=args.allow_insecure_public,
            max_request_bytes=args.max_request_bytes,
            log_level=args.log_level,
        )
    except (CapsuleContractError, ReplicaAuthorityError, OSError, ValueError) as exc:
        print(f"ReplicaMembership server: FAIL — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "create_replica_membership_app",
    "main",
    "read_replica_membership_bearer_token_file",
    "run_replica_membership_server",
]
