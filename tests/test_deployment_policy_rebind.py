from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from enginetailor.artifacts import CapsuleCatalog, CapsuleStatus
from enginetailor.control_plane import (
    CatalogDeploymentController,
    CatalogDeploymentSupervisor,
    DeploymentControlError,
    DeploymentReclamationError,
)
from enginetailor.runtime import DeploymentPolicy, LocalRuntimeHost
from tests.test_catalog_deployment_controller import (
    _entry,
    _Host,
    _load_spec,
    _Resolver,
)


class _Policies:
    def __init__(self, values) -> None:
        self.values = dict(values)

    def resolve(self, _snapshot):
        return dict(self.values)


def _single_alias_controller():
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    return stable, catalog, host, controller


def test_supervisor_rebinds_changed_policy_without_process_restart() -> None:
    stable, _catalog, host, controller = _single_alias_controller()
    original = DeploymentPolicy(max_queue_size=8, drain_timeout_ms=4321)
    replacement = DeploymentPolicy(max_queue_size=19, drain_timeout_ms=9876)
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )

    first = supervisor.step()
    first_instance = controller.route("fixture-prod", "before", original).binding.instance
    assert first.applied

    host.events.clear()
    policies.values["fixture-prod"] = replacement
    rebound = supervisor.step()
    second_instance = controller.route(
        "fixture-prod",
        "after",
        replacement,
    ).binding.instance

    assert rebound.applied
    assert rebound.observed_revision == first.observed_revision
    assert rebound.reconciliation is not None
    assert rebound.reconciliation.unloaded_capsule_ids == ()
    assert host.events == [
        ("unload", stable.descriptor.capsule_id),
        ("load", stable.descriptor.capsule_id),
    ]
    assert host.unloads[-1] == (stable.descriptor.capsule_id, 4321)
    assert first_instance is not second_instance
    assert host.loads[-1][1] == replacement
    assert supervisor.state().in_sync
    with pytest.raises(DeploymentControlError, match="DeploymentPolicy differs"):
        controller.route("fixture-prod", "stale-policy", original)


def test_policy_rebind_failure_deactivates_route_and_is_retryable() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()

    class FailOnceHost(_Host):
        fail = True

        def unload(self, capsule_id, timeout_ms=None):
            if self.fail:
                self.fail = False
                self.unloads.append((capsule_id, timeout_ms))
                self.events.append(("unload-failed", capsule_id))
                raise TimeoutError("fixture detail must remain hidden")
            return super().unload(capsule_id, timeout_ms)

    host = FailOnceHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    original = DeploymentPolicy(drain_timeout_ms=111)
    replacement = DeploymentPolicy(max_queue_size=999, drain_timeout_ms=222)
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()

    policies.values["fixture-prod"] = replacement
    with pytest.raises(DeploymentReclamationError):
        supervisor.step()
    assert supervisor.state().last_error_type == "DeploymentReclamationError"
    with pytest.raises(DeploymentControlError, match="deactivated"):
        controller.route("fixture-prod", "during-rebind", replacement)

    recovered = supervisor.step()
    assert recovered.applied
    assert controller.route(
        "fixture-prod",
        "after-retry",
        replacement,
    ).binding.instance is host.instances[stable.descriptor.capsule_id]
    assert host.unloads == [
        (stable.descriptor.capsule_id, 111),
        (stable.descriptor.capsule_id, 111),
    ]


def test_conflicting_alias_policies_for_one_capsule_fail_before_mutation() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("alias-a", stable.descriptor.capsule_id).bind(
        "alias-b",
        stable.descriptor.capsule_id,
    ).commit()
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=_Policies(
            {
                "alias-a": DeploymentPolicy(max_queue_size=1),
                "alias-b": DeploymentPolicy(max_queue_size=2),
            }
        ),
    )

    with pytest.raises(DeploymentControlError, match="same Capsule"):
        supervisor.step()
    assert host.events == []
    assert controller.loaded_capsule_ids() == ()


def test_generation_host_preloads_then_routes_before_old_generation_drains() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()
    original = DeploymentPolicy(max_queue_size=8, drain_timeout_ms=10_000)
    replacement = DeploymentPolicy(max_queue_size=19, drain_timeout_ms=10_000)
    old_drain_started = threading.Event()
    release_old_drain = threading.Event()
    engines = []

    class Engine:
        def __init__(self) -> None:
            self.policy = None
            engines.append(self)

        def configure_deployment(self, policy):
            self.policy = policy

        def drain(self, _timeout_ms):
            if self.policy == original:
                old_drain_started.set()
                assert release_old_drain.wait(5)

        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    old_binding = controller.route(
        "fixture-prod", "before", original
    ).binding
    policies.values["fixture-prod"] = replacement

    with ThreadPoolExecutor(max_workers=1) as pool:
        applying = pool.submit(supervisor.step)
        assert old_drain_started.wait(5)
        new_binding = controller.route(
            "fixture-prod", "during-old-drain", replacement
        ).binding
        assert new_binding.instance is not old_binding.instance
        assert new_binding.deployment_generation != old_binding.deployment_generation
        assert len(host.loaded_identities()) == 2
        release_old_drain.set()
        reconciled = applying.result(timeout=5)

    assert reconciled.applied
    assert reconciled.reconciliation is not None
    assert len(host.loaded_identities()) == 1
    assert (
        stable.descriptor.capsule_id,
        old_binding.deployment_generation,
    ) not in host.loaded_generations()
    assert controller.deployment_status().active_deployments[
        0
    ].deployment_generation == new_binding.deployment_generation
    assert [engine.policy for engine in engines] == [original, replacement]
    supervisor.shutdown()


def test_generation_preload_failure_keeps_old_policy_route_available() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()
    original = DeploymentPolicy(max_queue_size=8)
    replacement = DeploymentPolicy(max_queue_size=19)
    calls = 0

    class Engine:
        def close(self):
            return None

    def factory(*_args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("replacement construction failed")
        return Engine()

    host = LocalRuntimeHost(engine_factory=factory)
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    old = controller.route("fixture-prod", "before", original).binding.instance
    policies.values["fixture-prod"] = replacement

    with pytest.raises(RuntimeError, match="replacement construction"):
        supervisor.step()
    assert controller.route(
        "fixture-prod", "after-failure", original
    ).binding.instance is old
    assert len(host.loaded_identities()) == 1
    supervisor.shutdown()


def test_generation_drain_failure_keeps_new_route_and_retries_old_only() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()
    original = DeploymentPolicy(max_queue_size=8, drain_timeout_ms=123)
    replacement = DeploymentPolicy(max_queue_size=19, drain_timeout_ms=456)
    old_drain_calls = 0

    class Engine:
        policy = None

        def configure_deployment(self, policy):
            self.policy = policy

        def drain(self, _timeout_ms):
            nonlocal old_drain_calls
            if self.policy == original:
                old_drain_calls += 1
                if old_drain_calls == 1:
                    raise TimeoutError("old generation remains busy")

        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    policies.values["fixture-prod"] = replacement

    with pytest.raises(DeploymentReclamationError) as captured:
        supervisor.step()
    routed = controller.route("fixture-prod", "after-cutover", replacement)
    status = controller.deployment_status()
    assert status.active_deployments[0].deployment_generation == (
        routed.binding.deployment_generation
    )
    assert len(status.pending_reclamations) == 1
    assert status.pending_reclamations[0].deployment_generation != (
        routed.binding.deployment_generation
    )
    assert captured.value.outcome.failed_residents[0].deployment_generation == (
        status.pending_reclamations[0].deployment_generation
    )
    assert len(host.loaded_identities()) == 2

    recovered = supervisor.step()
    assert recovered.applied
    assert old_drain_calls == 2
    assert len(host.loaded_identities()) == 1
    assert controller.route(
        "fixture-prod", "after-cleanup", replacement
    ).binding.instance is routed.binding.instance
    supervisor.shutdown()


def test_shared_aliases_reuse_one_new_generation_before_atomic_cutover() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("alias-a", stable.descriptor.capsule_id).bind(
        "alias-b", stable.descriptor.capsule_id
    ).commit()
    original = DeploymentPolicy(max_queue_size=8)
    replacement = DeploymentPolicy(max_queue_size=19)

    class Engine:
        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policies = _Policies({"alias-a": original, "alias-b": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    policies.values = {"alias-a": replacement, "alias-b": replacement}
    supervisor.step()

    first = controller.route("alias-a", "one", replacement).binding
    second = controller.route("alias-b", "two", replacement).binding
    assert first.instance is second.instance
    assert first.deployment_generation == second.deployment_generation
    assert len(host.loaded_identities()) == 1
    supervisor.shutdown()


def test_generation_policy_rollback_reloads_retired_generation_fresh() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(
        _entry(stable, CapsuleStatus.PRODUCTION)
    ).bind("fixture-prod", stable.descriptor.capsule_id).commit()
    original = DeploymentPolicy(max_queue_size=8)
    replacement = DeploymentPolicy(max_queue_size=19)

    class Engine:
        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policies = _Policies({"fixture-prod": original})
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    first = controller.route("fixture-prod", "first", original).binding

    policies.values["fixture-prod"] = replacement
    supervisor.step()
    second = controller.route("fixture-prod", "second", replacement).binding
    policies.values["fixture-prod"] = original
    supervisor.step()
    restored = controller.route("fixture-prod", "restored", original).binding

    assert restored.deployment_generation == first.deployment_generation
    assert restored.instance is not first.instance
    assert restored.instance is not second.instance
    assert len(host.loaded_identities()) == 1
    supervisor.shutdown()
