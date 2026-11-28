"""DeploymentPolicy adapter for the shared versioned-snapshot HTTP protocol."""

from __future__ import annotations

from ..versioned_snapshot_http import VersionedSnapshotAsgiApplication
from .policy import (
    DeploymentPolicyConflictError,
    DeploymentPolicyError,
    DeploymentPolicyNotFoundError,
    DeploymentPolicySnapshot,
    DeploymentPolicyStorage,
)


class DeploymentPolicyAsgiApplication(VersionedSnapshotAsgiApplication):
    """Authenticated read/CAS service over a DeploymentPolicyStorage."""

    current_path = "/v1/deployment-policies/current"
    revision_prefix = "/v1/deployment-policies/revisions/"
    snapshot_type = DeploymentPolicySnapshot
    snapshot_error = DeploymentPolicyError
    conflict_error = DeploymentPolicyConflictError
    not_found_error = DeploymentPolicyNotFoundError
    storage_errors = (DeploymentPolicyError, OSError)
    scope_error = "DeploymentPolicyAsgiApplication requires ASGI HTTP"
    read_unavailable = (500, b'{"error":"policy unavailable"}\n')
    commit_unavailable = (503, b'{"error":"policy unavailable"}\n')

    def __init__(
        self,
        storage: DeploymentPolicyStorage,
        *,
        bearer_token: str | None = None,
        max_request_bytes: int = 1024 * 1024,
    ) -> None:
        if not isinstance(storage, DeploymentPolicyStorage):
            raise TypeError("storage must implement DeploymentPolicyStorage")
        if bearer_token is not None and (
            not isinstance(bearer_token, str) or not bearer_token.strip()
        ):
            raise DeploymentPolicyError("policy bearer token must be non-empty")
        if (
            isinstance(max_request_bytes, bool)
            or not isinstance(max_request_bytes, int)
            or max_request_bytes < 1
        ):
            raise DeploymentPolicyError("max_request_bytes must be an integer >= 1")
        super().__init__(
            storage,
            bearer_token=bearer_token,
            max_request_bytes=max_request_bytes,
        )


__all__ = ["DeploymentPolicyAsgiApplication"]
