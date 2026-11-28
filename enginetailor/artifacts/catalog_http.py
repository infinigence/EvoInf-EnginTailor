"""Capsule Catalog adapter for the shared versioned-snapshot HTTP protocol."""

from __future__ import annotations

from ..versioned_snapshot_http import VersionedSnapshotAsgiApplication
from .capsule import CapsuleContractError, _text
from .catalog import (
    CatalogConflictError,
    CatalogNotFoundError,
    CatalogSnapshot,
    CatalogStorage,
)


class CatalogAsgiApplication(VersionedSnapshotAsgiApplication):
    """Authenticated read/CAS service over a CatalogStorage authority."""

    current_path = "/v1/catalog/current"
    revision_prefix = "/v1/catalog/revisions/"
    snapshot_type = CatalogSnapshot
    snapshot_error = CapsuleContractError
    conflict_error = CatalogConflictError
    not_found_error = CatalogNotFoundError
    storage_errors = (CapsuleContractError, OSError)
    scope_error = "CatalogAsgiApplication only supports ASGI HTTP"
    read_unavailable = (500, b'{"error":"catalog unavailable"}\n')
    commit_unavailable = (503, b'{"error":"catalog unavailable"}\n')

    def __init__(
        self,
        storage: CatalogStorage,
        *,
        bearer_token: str | None = None,
        max_request_bytes: int = 8 * 1024 * 1024,
    ) -> None:
        if not isinstance(storage, CatalogStorage):
            raise TypeError("storage must implement CatalogStorage")
        if bearer_token is not None:
            _text(bearer_token, "Catalog bearer token")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes < 1
        ):
            raise CapsuleContractError("max_request_bytes must be an integer >= 1")
        super().__init__(
            storage,
            bearer_token=bearer_token,
            max_request_bytes=max_request_bytes,
        )


__all__ = ["CatalogAsgiApplication"]
