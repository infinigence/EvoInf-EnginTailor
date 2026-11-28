"""Production process entry point for the signed Capsule release index."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .capsule import CapsuleContractError, _text
from .release_index import (
    LocalSignedReleaseIndex,
    ReleaseIndexAsgiApplication,
    ReleaseIndexError,
)
from .server_runtime import (
    read_service_bearer_token_file,
    regular_file,
    run_hardened_asgi_server,
)

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey


def read_release_index_bearer_token_file(path: str | Path) -> str:
    return read_service_bearer_token_file(path, service_name="Release index")


def load_release_trust_store(
    trusted_key_specs: Sequence[str],
) -> dict[str, Ed25519PublicKey]:
    """Load explicit ``KEY_ID=PEM_PATH`` Ed25519 release trust roots."""
    if not isinstance(trusted_key_specs, Sequence) or isinstance(
        trusted_key_specs,
        (str, bytes),
    ):
        raise TypeError("trusted_key_specs must be a sequence")
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey as PublicKeyType,
        )
    except ImportError as exc:
        raise CapsuleContractError(
            "Release index trust verification requires cryptography"
        ) from exc
    result: dict[str, Ed25519PublicKey] = {}
    for spec in trusted_key_specs:
        if not isinstance(spec, str):
            raise TypeError("trusted key specifications must be strings")
        key_id, separator, path = spec.partition("=")
        if (
            not separator
            or not key_id
            or key_id != key_id.strip()
            or any(character.isspace() for character in key_id)
            or not path
        ):
            raise CapsuleContractError(
                "trusted release key must use canonical KEY_ID=PEM_PATH syntax"
            )
        _text(key_id, "release trust key id")
        if key_id in result:
            raise CapsuleContractError(f"duplicate release trust key id: {key_id}")
        key_path = regular_file(
            path,
            label=f"Release trust key {key_id}",
            owner_only=False,
        )
        try:
            key = serialization.load_pem_public_key(key_path.read_bytes())
        except (OSError, TypeError, ValueError) as exc:
            raise CapsuleContractError(
                f"Release trust key {key_id} is not a valid PEM public key"
            ) from exc
        if not isinstance(key, PublicKeyType):
            raise CapsuleContractError(
                f"Release trust key {key_id} is not Ed25519"
            )
        result[key_id] = key
    if not result:
        raise CapsuleContractError("Release index requires at least one trust key")
    return result


def create_release_index_app(
    index_root: str | Path,
    *,
    bearer_token_file: str | Path,
    trust_store: Mapping[str, Ed25519PublicKey],
    max_statement_bytes: int = 1024 * 1024,
) -> ReleaseIndexAsgiApplication:
    token = read_release_index_bearer_token_file(bearer_token_file)
    requested_root = Path(index_root).expanduser()
    if not requested_root.is_absolute():
        raise ReleaseIndexError("release index root must be absolute")
    if requested_root.is_symlink():
        raise ReleaseIndexError("release index root must not be a symlink")
    index = LocalSignedReleaseIndex(
        requested_root.resolve(),
        trust_store=trust_store,
        max_statement_bytes=max_statement_bytes,
    )
    index.check_ready()
    return ReleaseIndexAsgiApplication(index, bearer_token=token)


def run_release_index_server(
    index_root: str | Path,
    *,
    bearer_token_file: str | Path,
    trusted_key_specs: Sequence[str],
    host: str = "127.0.0.1",
    port: int = 8082,
    tls_certificate: str | Path | None = None,
    tls_private_key: str | Path | None = None,
    allow_insecure_public: bool = False,
    max_statement_bytes: int = 1024 * 1024,
    log_level: str = "info",
    runner: Callable[..., Any] | None = None,
) -> None:
    """Run the release index with external trust roots and hardened defaults."""
    trust_store = load_release_trust_store(trusted_key_specs)
    run_hardened_asgi_server(
        lambda: create_release_index_app(
            index_root,
            bearer_token_file=bearer_token_file,
            trust_store=trust_store,
            max_statement_bytes=max_statement_bytes,
        ),
        service_name="Release index",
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
        prog="python -m enginetailor.artifacts.release_index_server",
        description="run the authenticated ENGINETAILOR signed release index",
    )
    parser.add_argument("--index-root", type=Path, required=True)
    parser.add_argument("--bearer-token-file", type=Path, required=True)
    parser.add_argument(
        "--trusted-key",
        action="append",
        dest="trusted_key_specs",
        required=True,
        metavar="KEY_ID=PEM_PATH",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8082)
    parser.add_argument("--tls-certificate", type=Path)
    parser.add_argument("--tls-private-key", type=Path)
    parser.add_argument("--allow-insecure-public", action="store_true")
    parser.add_argument("--max-statement-bytes", type=int, default=1024 * 1024)
    parser.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug"),
        default="info",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_release_index_server(
            args.index_root,
            bearer_token_file=args.bearer_token_file,
            trusted_key_specs=args.trusted_key_specs,
            host=args.host,
            port=args.port,
            tls_certificate=args.tls_certificate,
            tls_private_key=args.tls_private_key,
            allow_insecure_public=args.allow_insecure_public,
            max_statement_bytes=args.max_statement_bytes,
            log_level=args.log_level,
        )
    except (CapsuleContractError, OSError, TypeError, ValueError) as exc:
        print(f"Release index server: FAIL — {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "build_parser",
    "create_release_index_app",
    "load_release_trust_store",
    "main",
    "read_release_index_bearer_token_file",
    "run_release_index_server",
]
