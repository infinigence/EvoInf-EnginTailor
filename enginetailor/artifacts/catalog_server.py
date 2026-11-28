"""Production-oriented process entry point for the Capsule Catalog authority."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from .capsule import CapsuleContractError
from .catalog import LocalCatalogStorage
from .catalog_http import CatalogAsgiApplication
from .server_runtime import (
    read_service_bearer_token_file,
    run_hardened_asgi_server,
)


def read_bearer_token_file(path: str | Path) -> str:
    """Read a canonical token without accepting symlinks or broad permissions."""
    return read_service_bearer_token_file(
        path,
        service_name="Catalog",
    )


def create_catalog_app(
    storage_root: str | Path,
    *,
    bearer_token_file: str | Path,
    max_request_bytes: int = 8 * 1024 * 1024,
) -> CatalogAsgiApplication:
    """Construct one authenticated ASGI authority over durable local storage."""
    token = read_bearer_token_file(bearer_token_file)
    requested_root = Path(storage_root).expanduser()
    if not requested_root.is_absolute():
        raise CapsuleContractError("Catalog storage root must be absolute")
    if requested_root.is_symlink():
        raise CapsuleContractError("Catalog storage root must not be a symlink")
    storage = LocalCatalogStorage(requested_root.resolve())
    return CatalogAsgiApplication(
        storage,
        bearer_token=token,
        max_request_bytes=max_request_bytes,
    )


def run_catalog_server(
    storage_root: str | Path,
    *,
    bearer_token_file: str | Path,
    host: str = "127.0.0.1",
    port: int = 8081,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    allow_insecure_public: bool = False,
    max_request_bytes: int = 8 * 1024 * 1024,
    log_level: str = "info",
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run the Catalog with fail-closed network and secret defaults."""
    run_hardened_asgi_server(
        lambda: create_catalog_app(
            storage_root,
            bearer_token_file=bearer_token_file,
            max_request_bytes=max_request_bytes,
        ),
        service_name="Catalog",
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
        prog="python -m enginetailor.artifacts.catalog_server",
        description="run the authenticated ENGINETAILOR Capsule Catalog authority",
    )
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--bearer-token-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--tls-certificate", type=Path)
    parser.add_argument("--tls-private-key", type=Path)
    parser.add_argument("--allow-insecure-public", action="store_true")
    parser.add_argument("--max-request-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug"),
        default="info",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_catalog_server(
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
    except (CapsuleContractError, OSError, ValueError) as exc:
        print(f"Catalog server: FAIL — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "create_catalog_app",
    "main",
    "read_bearer_token_file",
    "run_catalog_server",
]
