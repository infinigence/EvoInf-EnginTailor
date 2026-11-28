from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from enginetailor.artifacts import CapsuleCatalog, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentControlError,
    DeploymentRequestGateway,
    DeploymentRole,
)
from enginetailor.runtime import (
    DeploymentPolicy,
    FinishReason,
    GenerationRequest,
    LocalRuntimeHost,
    OutputEvent,
)
from tests.test_catalog_deployment_controller import _entry, _load_spec, _Resolver


class _Policies:
    def __init__(self, values) -> None:
        self.values = dict(values)

    def resolve(self, _snapshot):
        return dict(self.values)


def test_gateway_routes_stable_and_canary_without_retaining_routing_key() -> None:
    stable = _load_spec("stable")
    canary = _load_spec("canary")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).register(_entry(canary, CapsuleStatus.STAGING)).bind(
        "chat", stable.descriptor.capsule_id
    ).canary("chat", canary.descriptor.capsule_id, 5_000).commit()
    created = []

    class Engine:
        def __init__(self, label: str) -> None:
            self.label = label

        def generate_request(self, request):
            yield OutputEvent(
                request.request_id,
                0,
                self.label,
                FinishReason.STOP,
                trace_id=request.trace_id,
            )

        def close(self):
            return None

    def factory(_plan, model_dir):
        engine = Engine(model_dir.rsplit("/", 1)[-1])
        created.append(engine)
        return engine

    host = LocalRuntimeHost(engine_factory=factory)
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, canary)),
    )
    policy = DeploymentPolicy()
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies({"chat": policy}),
    )
    gateway = DeploymentRequestGateway(controller)

    with pytest.raises(DeploymentControlError, match="no published deployment"):
        gateway.generate("chat", "not-yet-active", GenerationRequest("x", "p", 1))
    assert host.loaded_generations() == ()
    supervisor.step()

    route = catalog.snapshot().route("chat")
    keys = {}
    for index in range(10_000):
        key = f"tenant-{index}"
        keys.setdefault(route.resolve(key), key)
        if len(keys) == 2:
            break
    assert set(keys) == {
        stable.descriptor.capsule_id,
        canary.descriptor.capsule_id,
    }

    stable_stream = gateway.generate(
        "chat",
        keys[stable.descriptor.capsule_id],
        GenerationRequest("stable-request", "hello", 1, trace_id="trace-stable"),
    )
    canary_stream = gateway.generate(
        "chat",
        keys[canary.descriptor.capsule_id],
        GenerationRequest("canary-request", "hello", 1, trace_id="trace-canary"),
    )
    assert stable_stream.route.binding.role is DeploymentRole.STABLE
    assert canary_stream.route.binding.role is DeploymentRole.CANARY
    assert next(stable_stream).text == "stable"
    assert "stable-request" not in gateway.active_request_ids()
    assert [event.text for event in canary_stream] == ["canary"]
    assert gateway.active_request_ids() == ()
    assert keys[stable.descriptor.capsule_id] not in repr(stable_stream.route)
    assert len(created) == 2
    supervisor.shutdown()


def test_gateway_global_request_owner_pins_cancel_across_policy_cutover() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("chat", stable.descriptor.capsule_id).commit()
    engines = []

    class Engine:
        def __init__(self, sequence: int) -> None:
            self.sequence = sequence
            self.cancelled = []

        def generate_request(self, request):
            yield OutputEvent(request.request_id, 0, f"engine-{self.sequence}")
            yield OutputEvent(
                request.request_id,
                1,
                "done",
                FinishReason.STOP,
            )

        def cancel(self, request_id):
            self.cancelled.append(request_id)
            return True

        def close(self):
            return None

    def factory(_plan, _model_dir):
        engine = Engine(len(engines) + 1)
        engines.append(engine)
        return engine

    host = LocalRuntimeHost(engine_factory=factory)
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    original = DeploymentPolicy(max_queue_size=8, drain_timeout_ms=5_000)
    replacement = DeploymentPolicy(max_queue_size=16, drain_timeout_ms=5_000)
    policies = _Policies({"chat": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    gateway = DeploymentRequestGateway(controller)
    supervisor.step()

    old_stream = gateway.generate(
        "chat", "tenant", GenerationRequest("shared-id", "hello", 2)
    )
    old_instance = old_stream.route.binding.instance
    assert next(old_stream).text == "engine-1"
    with pytest.raises(DeploymentControlError, match="already active"):
        gateway.generate(
            "chat", "other-tenant", GenerationRequest("shared-id", "other", 1)
        )

    policies.values["chat"] = replacement
    with ThreadPoolExecutor(max_workers=1) as pool:
        applying = pool.submit(supervisor.step)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            new_route = controller.route_active("chat", "tenant")
            if new_route.binding.instance is not old_instance:
                break
            time.sleep(0.01)
        else:
            raise AssertionError("replacement route was not published")

        new_stream = gateway.generate(
            "chat", "tenant", GenerationRequest("new-id", "hello", 2)
        )
        assert new_stream.route.binding.instance is not old_instance
        assert [event.text for event in new_stream] == ["engine-2", "done"]

        assert gateway.cancel("shared-id")
        remaining = list(old_stream)
        assert len(remaining) == 1
        assert remaining[0].finish_reason is FinishReason.CANCELLED
        applying.result(timeout=5)

    assert engines[0].cancelled == ["shared-id"]
    assert engines[1].cancelled == []
    assert gateway.active_request_ids() == ()
    assert host.loaded_generations() == (
        (
            stable.descriptor.capsule_id,
            new_stream.route.binding.deployment_generation,
        ),
    )
    supervisor.shutdown()


def test_gateway_replays_cancel_that_races_engine_admission(monkeypatch) -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("chat", stable.descriptor.capsule_id).commit()

    class Engine:
        def generate_request(self, request):
            yield OutputEvent(
                request.request_id,
                0,
                "must-not-run",
                FinishReason.STOP,
            )

        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies({"chat": DeploymentPolicy()}),
    )
    supervisor.step()
    instance = controller.route_active("chat", "tenant").binding.instance
    original_generate = instance.generate
    original_cancel = instance.cancel
    admission_started = threading.Event()
    release_admission = threading.Event()
    cancellation_results = []

    def delayed_generate(request):
        admission_started.set()
        assert release_admission.wait(5)
        return original_generate(request)

    def observed_cancel(request_id):
        result = original_cancel(request_id)
        cancellation_results.append(result)
        return result

    monkeypatch.setattr(instance, "generate", delayed_generate)
    monkeypatch.setattr(instance, "cancel", observed_cancel)
    gateway = DeploymentRequestGateway(controller)
    with ThreadPoolExecutor(max_workers=1) as pool:
        admitted = pool.submit(
            gateway.generate,
            "chat",
            "tenant",
            GenerationRequest("racing-cancel", "hello", 1),
        )
        assert admission_started.wait(5)
        assert gateway.cancel("racing-cancel")
        release_admission.set()
        stream = admitted.result(timeout=5)

    events = list(stream)
    assert len(events) == 1
    assert events[0].finish_reason is FinishReason.CANCELLED
    assert cancellation_results == [False, True]
    assert gateway.active_request_ids() == ()
    supervisor.shutdown()
