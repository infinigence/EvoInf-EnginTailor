from __future__ import annotations

import json

import pytest

from enginetailor.control_plane.replica_authority import (
    LocalReplicaMembershipStorage,
    ReplicaAuthorityConflictError,
    ReplicaAuthorityError,
    ReplicaEndpointRecord,
    ReplicaMembershipSnapshot,
)


def _snapshot(revision: int) -> ReplicaMembershipSnapshot:
    return ReplicaMembershipSnapshot(
        revision,
        (ReplicaEndpointRecord("replica-a", "https://a.example/gateway", 8),),
    )


def test_replica_membership_wire_is_canonical_and_credential_free() -> None:
    snapshot = _snapshot(1)
    raw = snapshot.to_json_bytes()
    assert ReplicaMembershipSnapshot.from_json_bytes(raw) == snapshot
    assert b"token" not in raw and b"credential" not in raw
    with pytest.raises(ReplicaAuthorityError, match="HTTPS"):
        ReplicaEndpointRecord("bad", "http://user:secret@example.test", 1)
    value = snapshot.to_dict()
    value["secret"] = "forbidden"
    with pytest.raises(ReplicaAuthorityError, match="unsupported"):
        ReplicaMembershipSnapshot.from_json_bytes(
            (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
        )


def test_local_replica_membership_history_cas_reopen_and_recovery(tmp_path) -> None:
    root = (tmp_path / "replicas").resolve()
    storage = LocalReplicaMembershipStorage(root)
    assert storage.load() == ReplicaMembershipSnapshot(0, ())
    storage.compare_and_swap(0, _snapshot(1))
    assert LocalReplicaMembershipStorage(root).load() == _snapshot(1)
    with pytest.raises(ReplicaAuthorityConflictError, match="changed"):
        storage.compare_and_swap(0, ReplicaMembershipSnapshot(1, ()))

    interrupted = ReplicaMembershipSnapshot(2, (), restored_from_revision=0)
    storage._write(storage._path(2), interrupted.to_json_bytes())
    assert LocalReplicaMembershipStorage(root).load() == interrupted


def test_replica_membership_materializes_only_through_explicit_resolver() -> None:
    calls = []

    class Gateway:
        def resolve(self, alias, routing_key):
            return alias, routing_key

        def generate_routed(self, _route, _request):
            raise NotImplementedError

        def cancel(self, _request_id):
            return False

    membership = _snapshot(3).materialize(
        lambda record: calls.append(record.base_url) or Gateway()
    )
    assert membership.revision == 3
    assert membership.members[0].replica_id == "replica-a"
    assert calls == ["https://a.example/gateway"]
