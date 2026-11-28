"""ReplicaMembership adapter for the shared versioned-snapshot HTTP protocol."""

from __future__ import annotations

from ..versioned_snapshot_http import VersionedSnapshotAsgiApplication
from .replica_authority import (
    ReplicaAuthorityConflictError,
    ReplicaAuthorityError,
    ReplicaAuthorityNotFoundError,
    ReplicaMembershipSnapshot,
    ReplicaMembershipStorage,
)


class ReplicaMembershipAsgiApplication(VersionedSnapshotAsgiApplication):
    """Authenticated read/CAS service over ReplicaMembershipStorage."""

    current_path = "/v1/replica-memberships/current"
    revision_prefix = "/v1/replica-memberships/revisions/"
    snapshot_type = ReplicaMembershipSnapshot
    snapshot_error = ReplicaAuthorityError
    conflict_error = ReplicaAuthorityConflictError
    not_found_error = ReplicaAuthorityNotFoundError
    storage_errors = (ReplicaAuthorityError, OSError)
    scope_error = "ReplicaMembershipAsgiApplication requires ASGI HTTP"
    read_unavailable = (503, b'{"error":"unavailable"}\n')
    commit_unavailable = (503, b'{"error":"unavailable"}\n')

    def __init__(
        self,
        storage: ReplicaMembershipStorage,
        *,
        bearer_token: str | None = None,
        max_request_bytes: int = 1024 * 1024,
    ) -> None:
        if not isinstance(storage, ReplicaMembershipStorage):
            raise TypeError("storage must implement ReplicaMembershipStorage")
        if bearer_token is not None and (
            not isinstance(bearer_token, str) or not bearer_token.strip()
        ):
            raise ReplicaAuthorityError("replica bearer token must be non-empty")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or not 1 <= max_request_bytes <= 64 * 1024 * 1024
        ):
            raise ReplicaAuthorityError(
                "max_request_bytes must be in [1, 67108864]"
            )
        super().__init__(
            storage,
            bearer_token=bearer_token,
            max_request_bytes=max_request_bytes,
        )


__all__ = ["ReplicaMembershipAsgiApplication"]
