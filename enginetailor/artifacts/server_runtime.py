"""Shared hardened process runtime for operator-owned artifact services."""

from __future__ import annotations

import ipaddress
import stat
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .capsule import CapsuleContractError, _text


def regular_file(
    path: str | Path,
    *,
    label: str,
    owner_only: bool,
) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_symlink():
        raise CapsuleContractError(f"{label} must not be a symlink")
    resolved = candidate.resolve()
    if not resolved.is_file():
        raise CapsuleContractError(f"{label} is not a regular file: {resolved}")
    if owner_only and stat.S_IMODE(resolved.stat().st_mode) & 0o077:
        raise CapsuleContractError(f"{label} must not be accessible by group or others")
    return resolved


def read_service_bearer_token_file(
    path: str | Path,
    *,
    service_name: str,
) -> str:
    """Read one owner-only canonical bearer token for an artifact service."""
    resolved = regular_file(
        path,
        label=f"{service_name} bearer-token file",
        owner_only=True,
    )
    try:
        token = resolved.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as exc:
        raise CapsuleContractError(
            f"cannot read {service_name} bearer-token file"
        ) from exc
    token = token.removesuffix("\n")
    token = _text(token, f"{service_name} bearer token")
    if len(token) < 32:
        raise CapsuleContractError(
            f"{service_name} bearer token must contain at least 32 characters"
        )
    return token


def _loopback_host(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def run_hardened_asgi_server(
    app_factory: Callable[[], Any],
    *,
    service_name: str,
    host: str,
    port: int,
    tls_certificate: str | Path | None,
    tls_private_key: str | Path | None,
    allow_insecure_public: bool,
    log_level: str,
    runner: Callable[..., Any] | None,
) -> None:
    """Validate listener/secrets before constructing and running one ASGI app."""
    if not callable(app_factory):
        raise TypeError("app_factory must be callable")
    _text(service_name, "artifact service name")
    _text(host, f"{service_name} bind host")
    if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65_535:
        raise CapsuleContractError(
            f"{service_name} port must be an integer in [1, 65535]"
        )
    if not isinstance(allow_insecure_public, bool):
        raise TypeError("allow_insecure_public must be a boolean")
    if log_level not in {"critical", "error", "warning", "info", "debug"}:
        raise CapsuleContractError(f"{service_name} log_level is invalid")
    if (tls_certificate is None) != (tls_private_key is None):
        raise CapsuleContractError(
            f"{service_name} TLS certificate and private key must be supplied together"
        )
    if (
        not _loopback_host(host)
        and tls_certificate is None
        and not allow_insecure_public
    ):
        raise CapsuleContractError(
            f"non-loopback {service_name} listeners require TLS or allow_insecure_public"
        )

    certificate_path = None
    private_key_path = None
    if tls_certificate is not None:
        certificate_path = regular_file(
            tls_certificate,
            label=f"{service_name} TLS certificate",
            owner_only=False,
        )
        private_key_path = regular_file(
            tls_private_key,
            label=f"{service_name} TLS private key",
            owner_only=True,
        )

    app = app_factory()
    selected_runner = runner
    if selected_runner is None:
        try:
            import uvicorn
        except ImportError as exc:
            raise CapsuleContractError(
                f"running the {service_name} server requires uvicorn"
            ) from exc
        selected_runner = uvicorn.run
    selected_runner(
        app,
        host=host,
        port=port,
        log_level=log_level,
        proxy_headers=False,
        server_header=False,
        date_header=False,
        ssl_certfile=None if certificate_path is None else str(certificate_path),
        ssl_keyfile=None if private_key_path is None else str(private_key_path),
        workers=1,
    )


__all__ = [
    "read_service_bearer_token_file",
    "regular_file",
    "run_hardened_asgi_server",
]
