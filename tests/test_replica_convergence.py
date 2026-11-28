from __future__ import annotations

from enginetailor.control_plane.replica_authority import (
    ReplicaAuthorityError,
    ReplicaEndpointRecord,
    ReplicaMembershipSnapshot,
)
from enginetailor.control_plane.replica_convergence import ReplicaMembershipConverger
from enginetailor.runtime import FinishReason, GenerationRequest, OutputEvent


class _Storage:
    def __init__(self, *snapshots):
        self.snapshots = {item.revision: item for item in snapshots}
        self.current = max(self.snapshots)
        self.fail = False

    def load(self):
        if self.fail:
            raise ReplicaAuthorityError("sensitive authority detail")
        return self.snapshots[self.current]

    def load_revision(self, revision):
        return self.snapshots[revision]

    def compare_and_swap(self, _expected, _snapshot):
        raise NotImplementedError


class _Stream:
    def __init__(self, route, request):
        self.route = route
        self.request_id = request.request_id
        self._events = iter(
            (
                OutputEvent(request.request_id, 0, "ok"),
                OutputEvent(
                    request.request_id,
                    1,
                    "",
                    finish_reason=FinishReason.STOP,
                ),
            )
        )

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._events)

    def close(self):
        return None


class _Gateway:
    def resolve(self, alias, routing_key):
        return alias, routing_key

    def generate_routed(self, route, request):
        return _Stream(route, request)

    def cancel(self, _request_id):
        return True

    def active_aliases(self):
        return ("chat",)


class _Resolver:
    def __init__(self):
        self.gateways = {}

    def __call__(self, record):
        return self.gateways.setdefault(
            (record.replica_id, record.base_url), _Gateway()
        )


def _snapshot(revision, *records):
    return ReplicaMembershipSnapshot(revision, tuple(records))


def _record(replica_id="a", base_url="https://a.test", capacity=2):
    return ReplicaEndpointRecord(replica_id, base_url, capacity)


def test_converger_applies_every_missing_revision_in_order() -> None:
    storage = _Storage(
        _snapshot(0),
        _snapshot(1, _record(capacity=1)),
        _snapshot(2, _record(capacity=4)),
        _snapshot(3, _record(capacity=8), _record("b", "https://b.test", 2)),
    )
    storage.current = 0
    converger = ReplicaMembershipConverger(storage, _Resolver())
    storage.current = 3

    state = converger.step()
    assert state.converged
    assert state.observed_revision == state.applied_revision == 3
    assert state.to_dict()["lag"] == 0
    status = converger.gateway.status()
    assert status.membership_revision == 3
    assert [item.max_concurrent_requests for item in status.members] == [8, 2]
    metrics = converger.render_metrics()
    assert "enginetailor_replica_membership_applied_revision 3" in metrics
    assert "enginetailor_replica_membership_converged 1" in metrics
    assert "enginetailor_replica_membership_convergence_lag 0" in metrics


def test_converger_keeps_serving_on_authority_and_materialization_failure() -> None:
    storage = _Storage(_snapshot(0), _snapshot(1, _record()))
    storage.current = 0

    def missing_credential(_record):
        raise ReplicaAuthorityError("secret credential path")

    converger = ReplicaMembershipConverger(storage, missing_credential)
    storage.current = 1
    failed = converger.step()
    assert failed.observed_revision == 1
    assert failed.applied_revision == 0
    assert failed.last_error_type == "ReplicaAuthorityError"
    assert not failed.converged
    assert failed.to_dict()["lag"] == 1
    assert "secret credential path" not in converger.render_metrics()
    assert converger.gateway.live()

    storage.fail = True
    failed_again = converger.step()
    assert failed_again.failures == 2
    assert failed_again.applied_revision == 0


def test_converger_waits_for_removed_replica_to_drain_before_readding() -> None:
    first = _record(base_url="https://a-v1.test")
    replacement = _record(base_url="https://a-v2.test")
    storage = _Storage(
        _snapshot(0),
        _snapshot(1, first),
        _snapshot(2),
        _snapshot(3, replacement),
    )
    storage.current = 1
    converger = ReplicaMembershipConverger(storage, _Resolver())
    stream = converger.gateway.generate(
        "chat",
        "tenant-a",
        GenerationRequest("request-1", "hello", 2),
    )
    storage.current = 3

    blocked = converger.step()
    assert blocked.observed_revision == 3
    assert blocked.applied_revision == 2
    assert not blocked.converged
    assert converger.gateway.status().members[0].lifecycle.value == "draining"

    stream.close()
    converged = converger.step()
    assert converged.converged
    assert converged.applied_revision == 3
    assert converger.gateway.status().members[0].lifecycle.value == "active"
