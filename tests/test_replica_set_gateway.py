from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from enginetailor.artifacts import CapsuleCatalog, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentControlError,
    DeploymentRequestGateway,
    ReplicaLifecycle,
    ReplicaMember,
    ReplicaMembership,
    ReplicaSetAdmissionError,
    ReplicaSetRequestGateway,
)
from enginetailor.openai_gateway import OpenAIGatewayAlias, OpenAIGatewayAsgiApplication
from enginetailor.runtime import (
    AuthenticatedPrincipal,
    DeploymentPolicy,
    FinishReason,
    GenerationRequest,
    LocalRuntimeHost,
    OutputEvent,
    RuntimeContractError,
    StaticTokenAuthenticator,
    TenantAdmissionController,
    TenantPolicy,
)
from tests.test_catalog_deployment_controller import _entry, _load_spec, _Resolver


class _Policies:
    def resolve(self, snapshot):
        return {route.alias: DeploymentPolicy() for route in snapshot.routes}


def _gateway(label: str, *, active: bool = True):
    spec = _load_spec(label)
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(spec, CapsuleStatus.PRODUCTION)).bind(
        "chat", spec.descriptor.capsule_id
    ).commit()
    engines = []

    class Engine:
        def __init__(self) -> None:
            self.cancelled = []

        def generate_request(self, request):
            yield OutputEvent(request.request_id, 0, label)
            yield OutputEvent(request.request_id, 1, "done", FinishReason.STOP)

        def cancel(self, request_id):
            self.cancelled.append(request_id)
            return True

        def close(self):
            return None

    def factory(*_args):
        engine = Engine()
        engines.append(engine)
        return engine

    host = LocalRuntimeHost(engine_factory=factory)
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((spec,)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies(),
    )
    if active:
        assert supervisor.step().applied
    return DeploymentRequestGateway(controller), supervisor, engines


def _membership(revision: int, *members: ReplicaMember) -> ReplicaMembership:
    return ReplicaMembership(
        revision,
        tuple(sorted(members, key=lambda item: item.replica_id)),
    )


def test_replica_set_preserves_affinity_and_spills_at_bounded_capacity() -> None:
    gateway_a, supervisor_a, _engines_a = _gateway("replica-a")
    gateway_b, supervisor_b, _engines_b = _gateway("replica-b")
    replicas = ReplicaSetRequestGateway(
        _membership(
            0,
            ReplicaMember("a", gateway_a, 1),
            ReplicaMember("b", gateway_b, 1),
        ),
        max_affinity_entries=2,
    )
    try:
        first = replicas.generate(
            "chat", "private-tenant", GenerationRequest("request-1", "p", 2)
        )
        assert next(first).text in {"replica-a", "replica-b"}
        second = replicas.generate(
            "chat", "private-tenant", GenerationRequest("request-2", "p", 2)
        )
        assert next(second).text in {"replica-a", "replica-b"}
        assert second.replica_id != first.replica_id

        with pytest.raises(ReplicaSetAdmissionError, match="admission limit"):
            replicas.generate(
                "chat", "another-tenant", GenerationRequest("request-3", "p", 1)
            )
        with pytest.raises(DeploymentControlError, match="already active"):
            replicas.generate(
                "chat", "duplicate", GenerationRequest("request-1", "p", 1)
            )

        first.close()
        second.close()
        sticky = replicas.generate(
            "chat", "private-tenant", GenerationRequest("request-4", "p", 2)
        )
        assert sticky.replica_id == second.replica_id
        assert [event.text for event in sticky][-1] == "done"
        assert replicas.active_request_ids() == ()
        metrics = replicas.render_metrics()
        assert "enginetailor_replica_membership_revision 0" in metrics
        assert "private-tenant" not in metrics
        assert "request-" not in metrics
    finally:
        supervisor_a.shutdown()
        supervisor_b.shutdown()


def test_replica_removal_drains_pinned_request_and_cancel_stays_on_owner() -> None:
    gateway_a, supervisor_a, engines_a = _gateway("drain-a")
    gateway_b, supervisor_b, engines_b = _gateway("drain-b")
    members = {
        "a": ReplicaMember("a", gateway_a, 2),
        "b": ReplicaMember("b", gateway_b, 2),
    }
    replicas = ReplicaSetRequestGateway(_membership(0, *members.values()))
    try:
        old = replicas.generate(
            "chat", "tenant", GenerationRequest("old-request", "p", 2)
        )
        next(old)
        retained_id = "b" if old.replica_id == "a" else "a"
        replicas.publish_membership(
            _membership(1, members[retained_id]),
            expected_revision=0,
        )
        status = replicas.status()
        by_id = {item.replica_id: item for item in status.members}
        assert by_id[old.replica_id].lifecycle is ReplicaLifecycle.DRAINING
        assert by_id[old.replica_id].active_requests == 1

        new = replicas.generate(
            "chat", "tenant", GenerationRequest("new-request", "p", 2)
        )
        assert new.replica_id == retained_id
        assert replicas.cancel("old-request")
        old.close()
        new.close()
        assert old.replica_id not in {
            item.replica_id for item in replicas.status().members
        }
        owner_engines = engines_a if old.replica_id == "a" else engines_b
        assert "old-request" in owner_engines[0].cancelled
    finally:
        supervisor_a.shutdown()
        supervisor_b.shutdown()


def test_replica_resolution_failure_isolated_before_engine_admission() -> None:
    unavailable, unavailable_supervisor, unavailable_engines = _gateway(
        "unavailable", active=False
    )
    healthy, healthy_supervisor, healthy_engines = _gateway("healthy")
    replicas = ReplicaSetRequestGateway(
        _membership(
            0,
            ReplicaMember("a-unavailable", unavailable, 4),
            ReplicaMember("z-healthy", healthy, 4),
        )
    )
    try:
        for index in range(32):
            stream = replicas.generate(
                "chat",
                f"tenant-{index}",
                GenerationRequest(f"request-{index}", "p", 2),
            )
            assert [event.text for event in stream] == ["healthy", "done"]
            if replicas.status().members[0].resolution_failures:
                break
        else:
            raise AssertionError("deterministic selection never exercised failover")
        status = {item.replica_id: item for item in replicas.status().members}
        assert status["a-unavailable"].resolution_failures >= 1
        assert unavailable_engines == []
        assert len(healthy_engines) == 1
    finally:
        unavailable_supervisor.shutdown()
        healthy_supervisor.shutdown()


def test_replica_membership_cas_and_full_drain_are_fail_closed() -> None:
    gateway, supervisor, _engines = _gateway("only")
    member = ReplicaMember("only", gateway, 1)
    replicas = ReplicaSetRequestGateway(_membership(0, member))
    try:
        stream = replicas.generate(
            "chat", "tenant", GenerationRequest("active", "p", 2)
        )
        next(stream)
        with pytest.raises(DeploymentControlError, match="CAS conflict"):
            replicas.publish_membership(
                _membership(1),
                expected_revision=1,
            )
        replicas.publish_membership(_membership(1), expected_revision=0)
        assert replicas.status().members[0].lifecycle is ReplicaLifecycle.DRAINING
        with pytest.raises(ReplicaSetAdmissionError, match="admission limit"):
            replicas.generate(
                "chat", "tenant", GenerationRequest("rejected", "p", 1)
            )
        stream.close()
        assert replicas.status().members == ()
        replicas.publish_membership(_membership(2, member), expected_revision=1)
        assert replicas.status().members[0].lifecycle is ReplicaLifecycle.ACTIVE
    finally:
        supervisor.shutdown()


def test_replica_membership_requires_canonical_unique_ids() -> None:
    gateway, supervisor, _engines = _gateway("validation")
    try:
        member = ReplicaMember("valid", gateway, 1)
        with pytest.raises(DeploymentControlError, match="sorted and unique"):
            ReplicaMembership(0, (member, member))
        with pytest.raises(DeploymentControlError, match="replica_id"):
            ReplicaMember("not valid", gateway, 1)
        with pytest.raises(DeploymentControlError, match="advance"):
            ReplicaSetRequestGateway(_membership(0, member)).publish_membership(
                _membership(2, member),
                expected_revision=0,
            )
    finally:
        supervisor.shutdown()


def test_replica_set_accepts_structural_remote_gateway_adapter() -> None:
    class Stream:
        def __init__(self, request_id: str) -> None:
            self.request_id = request_id
            self.route = SimpleNamespace(remote=True)
            self.events = iter(
                (OutputEvent(request_id, 0, "remote", FinishReason.STOP),)
            )
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return next(self.events)

        def close(self):
            self.closed = True

    class RemoteAdapter:
        def resolve(self, alias, routing_key):
            return alias, routing_key

        def generate_routed(self, _route, request):
            return Stream(request.request_id)

        def cancel(self, _request_id):
            return True

        def active_aliases(self):
            return ("chat",)

        def status(self):
            return SimpleNamespace(circuit_open=True, consecutive_failures=3)

    replicas = ReplicaSetRequestGateway(
        _membership(0, ReplicaMember("remote", RemoteAdapter(), 1))
    )
    stream = replicas.generate(
        "chat", "tenant", GenerationRequest("remote-request", "p", 1)
    )
    assert stream.replica_id == "remote"
    member_status = replicas.status().members[0]
    assert member_status.saturated
    assert member_status.circuit_open is True
    assert member_status.consecutive_endpoint_failures == 3
    status_dict = member_status.to_dict()
    assert status_dict["saturated"] is True
    metrics = replicas.render_metrics()
    assert "enginetailor_replica_saturated" in metrics
    assert "enginetailor_replica_endpoint_circuit_open" in metrics
    assert [event.text for event in stream] == ["remote"]
    assert replicas.active_aliases() == ("chat",)
    assert replicas.active_request_count() == 0


def test_replica_set_rejects_invalid_remote_output_and_releases_owner() -> None:
    class BadStream:
        request_id = "request"
        route = SimpleNamespace(remote=True)

        def __init__(self) -> None:
            self.closed = False

        def __iter__(self):
            return self

        def __next__(self):
            return OutputEvent("wrong-request", 0, "invalid")

        def close(self):
            self.closed = True

    stream = BadStream()

    class RemoteAdapter:
        def resolve(self, _alias, _routing_key):
            return object()

        def generate_routed(self, _route, _request):
            return stream

        def cancel(self, _request_id):
            return True

    replicas = ReplicaSetRequestGateway(
        _membership(0, ReplicaMember("remote", RemoteAdapter(), 1))
    )
    generation = replicas.generate(
        "chat", "tenant", GenerationRequest("request", "p", 1)
    )
    with pytest.raises(RuntimeContractError, match="out-of-order"):
        next(generation)
    assert stream.closed
    assert replicas.active_request_count() == 0


def test_replica_set_replays_cancel_that_races_resolution(monkeypatch) -> None:
    gateway, supervisor, _engines = _gateway("cancel-race")
    replicas = ReplicaSetRequestGateway(
        _membership(0, ReplicaMember("only", gateway, 1))
    )
    original_resolve = gateway.resolve
    original_cancel = gateway.cancel
    resolution_started = threading.Event()
    release_resolution = threading.Event()
    cancellation_results = []

    def delayed_resolve(alias, routing_key):
        resolution_started.set()
        assert release_resolution.wait(5)
        return original_resolve(alias, routing_key)

    def observed_cancel(request_id):
        result = original_cancel(request_id)
        cancellation_results.append(result)
        return result

    monkeypatch.setattr(gateway, "resolve", delayed_resolve)
    monkeypatch.setattr(gateway, "cancel", observed_cancel)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            admitted = pool.submit(
                replicas.generate,
                "chat",
                "tenant",
                GenerationRequest("racing", "p", 1),
            )
            assert resolution_started.wait(5)
            assert replicas.cancel("racing")
            release_resolution.set()
            stream = admitted.result(timeout=5)
        events = list(stream)
        assert len(events) == 1
        assert events[0].finish_reason is FinishReason.CANCELLED
        assert cancellation_results == [False, True]
        assert replicas.active_request_ids() == ()
    finally:
        release_resolution.set()
        supervisor.shutdown()


def test_openai_gateway_serves_through_replica_set() -> None:
    gateway_a, supervisor_a, _engines_a = _gateway("http-a")
    gateway_b, supervisor_b, _engines_b = _gateway("http-b")
    replicas = ReplicaSetRequestGateway(
        _membership(
            0,
            ReplicaMember("a", gateway_a, 2),
            ReplicaMember("b", gateway_b, 2),
        )
    )
    admission = TenantAdmissionController(
        authenticator=StaticTokenAuthenticator(
            {
                "secret": AuthenticatedPrincipal(
                    "subject",
                    "tenant",
                    frozenset({"inference.generate"}),
                )
            }
        ),
        policies={"tenant": TenantPolicy(2, 100, 10)},
    )
    app = OpenAIGatewayAsgiApplication(
        replicas,
        aliases=(OpenAIGatewayAlias("chat", "llama"),),
        admission=admission,
    )
    client = TestClient(app)
    try:
        assert client.get("/health/ready").status_code == 200
        response = client.post(
            "/v1/completions",
            headers={"authorization": "Bearer secret"},
            json={"model": "chat", "prompt": "hello", "max_tokens": 2},
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["text"] in {
            "http-adone",
            "http-bdone",
        }
        metrics = client.get("/metrics").text
        assert "enginetailor_gateway_ready 1" in metrics
        assert "enginetailor_replica_membership_revision 0" in metrics
        assert "tenant" not in metrics
        replicas.publish_membership(_membership(1), expected_revision=0)
        assert client.get("/health/ready").status_code == 503
        assert client.get("/health/live").status_code == 200
    finally:
        supervisor_a.shutdown()
        supervisor_b.shutdown()
