from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from enginetailor.artifacts import (
    CapsuleCatalog,
    CapsuleCatalogEntry,
    CapsuleContractError,
    CapsuleDescriptor,
    CapsuleStatus,
    CatalogConflictError,
)
from enginetailor.control_plane import (
    AuthorityDeploymentPolicyResolver,
    CatalogDeploymentController,
    CatalogDeploymentService,
    CatalogDeploymentSupervisor,
    DeploymentControlError,
    DeploymentControllerLifecycle,
    DeploymentMode,
    DeploymentPolicyAuthority,
    DeploymentPolicyConflictError,
    DeploymentReclamationError,
    DeploymentRetirementError,
    DeploymentRole,
    DeploymentServiceAsgiApplication,
    DeploymentServiceConfig,
    DeploymentServiceLifecycle,
    DeploymentShutdownError,
    ReclamationOutcome,
    StaticDeploymentPolicyResolver,
)
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    CapsuleLoadSpec,
    DeploymentPolicy,
    EngineIdentity,
    LocalRuntimeHost,
)


def _load_spec(name: str) -> CapsuleLoadSpec:
    target = TargetSpec(
        model="Fixture-4B",
        revision="0123456789abcdef",
        hardware="1x NVIDIA SM100",
        workload="OpenAI serving c4",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=4,
        max_len=128,
        served_model_name="fixture",
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "bf16"}),
    )
    digest = {"stable": "a", "canary": "b"}.get(name, "c") * 64
    descriptor = CapsuleDescriptor(
        capsule_id=f"fixture-{name}/{digest}",
        bundle_id=f"bundle-{name}",
        manifest_sha256=digest,
        qualification_receipt_sha256=digest,
        plan_hash=plan.plan_hash,
        runtime_abi=CURRENT_RUNTIME_ABI,
        model=target.model,
        revision=target.revision,
        hardware=target.hardware,
        workload=target.workload,
        precision=target.precision,
        arch=target.arch,
        capacity=target.capacity,
        max_len=target.max_len,
    )
    return CapsuleLoadSpec(descriptor, plan, f"/models/{name}")


def _entry(spec: CapsuleLoadSpec, status: CapsuleStatus) -> CapsuleCatalogEntry:
    return CapsuleCatalogEntry(
        descriptor=spec.descriptor,
        status=status,
        uri=f"oci://registry.example/{spec.descriptor.bundle_id}",
    )


class _Engine:
    def __init__(self, spec: CapsuleLoadSpec) -> None:
        descriptor = spec.descriptor
        self._identity = EngineIdentity(
            capsule_id=descriptor.capsule_id,
            bundle_id=descriptor.bundle_id,
            plan_hash=descriptor.plan_hash,
            model=descriptor.model,
        )

    @property
    def identity(self) -> EngineIdentity:
        return self._identity

    def generate(self, _request):
        return iter(())

    def cancel(self, _request_id: str) -> bool:
        return False

    def drain(self, _timeout_ms=None) -> None:
        return None

    def close(self) -> None:
        return None


class _Host:
    def __init__(self) -> None:
        self.loads: list[tuple[CapsuleLoadSpec, DeploymentPolicy]] = []
        self.unloads: list[tuple[str, int | None]] = []
        self.events: list[tuple[str, str]] = []
        self.instances: dict[str, _Engine] = {}
        self.close_calls = 0

    def load(self, spec, policy):
        self.loads.append((spec, policy))
        self.events.append(("load", spec.descriptor.capsule_id))
        instance = _Engine(spec)
        self.instances[spec.descriptor.capsule_id] = instance
        return instance

    def unload(self, capsule_id, timeout_ms=None):
        self.unloads.append((capsule_id, timeout_ms))
        self.events.append(("unload", capsule_id))
        return self.instances.pop(capsule_id, None) is not None

    def close(self):
        self.close_calls += 1
        self.events.append(("close", "host"))
        self.instances.clear()


class _Resolver:
    def __init__(self, specs: tuple[CapsuleLoadSpec, ...], *, delay=0.0) -> None:
        self.specs = {spec.descriptor.capsule_id: spec for spec in specs}
        self.delay = delay
        self.calls: list[str] = []
        self._lock = threading.Lock()

    def resolve(self, entry):
        with self._lock:
            self.calls.append(entry.descriptor.capsule_id)
        if self.delay:
            time.sleep(self.delay)
        return self.specs[entry.descriptor.capsule_id]


def _catalog_with_rollout():
    stable = _load_spec("stable")
    canary = _load_spec("canary")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(canary, CapsuleStatus.QUALIFIED))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .canary("fixture-prod", canary.descriptor.capsule_id, 5_000)
        .commit()
    )
    return catalog, stable, canary


def test_controller_activates_one_revision_and_routes_deterministically() -> None:
    catalog, stable, canary = _catalog_with_rollout()
    host = _Host()
    resolver = _Resolver((stable, canary))
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    policy = DeploymentPolicy(max_queue_size=8)

    activated = controller.activate("fixture-prod", policy)
    assert [binding.role for binding in activated] == [
        DeploymentRole.STABLE,
        DeploymentRole.CANARY,
    ]
    assert {binding.catalog_revision for binding in activated} == {1}
    assert len(host.loads) == 2

    routed = controller.route("fixture-prod", "tenant-7", policy)
    repeated = controller.route("fixture-prod", "tenant-7", policy)
    assert repeated.binding.instance is routed.binding.instance
    assert repeated.binding.entry == routed.binding.entry
    assert routed.routing_key_sha256 != "tenant-7"
    assert len(routed.routing_key_sha256) == 64
    assert len(host.loads) == 2
    assert controller.loaded_capsule_ids() == tuple(
        sorted((stable.descriptor.capsule_id, canary.descriptor.capsule_id))
    )


def test_controller_enforces_stable_lifecycle_by_deployment_mode() -> None:
    staging = _load_spec("stable")
    entry = _entry(staging, CapsuleStatus.STAGING)
    catalog = CapsuleCatalog()
    catalog.transaction().register(entry).bind(
        "fixture", staging.descriptor.capsule_id
    ).commit()
    policy = DeploymentPolicy()

    with pytest.raises(DeploymentControlError, match="not admitted"):
        CatalogDeploymentController(
            catalog=catalog,
            host=_Host(),
            resolver=_Resolver((staging,)),
        ).route("fixture", "request", policy)

    staging_controller = CatalogDeploymentController(
        catalog=catalog,
        host=_Host(),
        resolver=_Resolver((staging,)),
        mode=DeploymentMode.STAGING,
    )
    assert staging_controller.route("fixture", "request", policy).binding.role is (
        DeploymentRole.STABLE
    )

    deprecated = replace(entry, status=CapsuleStatus.DEPRECATED)
    rejected = CapsuleCatalog()
    rejected.transaction().register(deprecated).bind(
        "fixture", deprecated.descriptor.capsule_id
    ).commit()
    with pytest.raises(DeploymentControlError, match="deprecated"):
        CatalogDeploymentController(
            catalog=rejected,
            host=_Host(),
            resolver=_Resolver((staging,)),
            mode=DeploymentMode.STAGING,
        ).route("fixture", "request", policy)


def test_controller_rejects_resolver_identity_and_policy_drift() -> None:
    catalog, stable, canary = _catalog_with_rollout()
    host = _Host()

    class WrongResolver:
        def resolve(self, _entry):
            return canary

    wrong = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=WrongResolver(),
    )
    stable_key = next(
        key
        for index in range(100)
        if catalog.resolve("fixture-prod", key := f"request-{index}").descriptor
        == stable.descriptor
    )
    with pytest.raises(DeploymentControlError, match="different Capsule descriptor"):
        wrong.route("fixture-prod", stable_key, DeploymentPolicy())
    assert host.loads == []

    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, canary)),
    )
    controller.route("fixture-prod", stable_key, DeploymentPolicy(max_queue_size=8))
    with pytest.raises(DeploymentControlError, match="DeploymentPolicy differs"):
        controller.route(
            "fixture-prod",
            stable_key,
            DeploymentPolicy(max_queue_size=9),
        )


def test_controller_deduplicates_concurrent_capsule_loads() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(stable, CapsuleStatus.PRODUCTION)).bind(
        "fixture", stable.descriptor.capsule_id
    ).commit()
    resolver = _Resolver((stable,), delay=0.02)
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    policy = DeploymentPolicy()

    with ThreadPoolExecutor(max_workers=8) as pool:
        routed = tuple(
            pool.map(
                lambda index: controller.route("fixture", f"request-{index}", policy),
                range(16),
            )
        )

    assert len({id(item.binding.instance) for item in routed}) == 1
    assert resolver.calls == [stable.descriptor.capsule_id]
    assert len(host.loads) == 1


def test_controller_reconciles_promotion_and_rollback_load_before_unload() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    revision_one = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.QUALIFIED))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, replacement)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=4321)
    controller.activate("fixture-prod", policy)

    promoted = (
        catalog.transaction()
        .promote(replacement.descriptor.capsule_id, CapsuleStatus.STAGING)
        .promote(replacement.descriptor.capsule_id, CapsuleStatus.PRODUCTION)
        .bind("fixture-prod", replacement.descriptor.capsule_id)
        .commit()
    )
    before_promotion = len(host.events)
    result = controller.reconcile("fixture-prod", policy)
    assert result.catalog_revision == promoted.revision
    assert [binding.entry.descriptor.capsule_id for binding in result.bindings] == [
        replacement.descriptor.capsule_id
    ]
    assert result.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.events[before_promotion:] == [
        ("load", replacement.descriptor.capsule_id),
        ("unload", stable.descriptor.capsule_id),
    ]
    assert host.unloads[-1] == (stable.descriptor.capsule_id, 4321)

    restored = catalog.rollback(
        revision_one.revision,
        expected_revision=promoted.revision,
    )
    before_rollback = len(host.events)
    rolled_back = controller.reconcile("fixture-prod", policy)
    assert rolled_back.catalog_revision == restored.revision
    assert rolled_back.unloaded_capsule_ids == (replacement.descriptor.capsule_id,)
    assert host.events[before_rollback:] == [
        ("load", stable.descriptor.capsule_id),
        ("unload", replacement.descriptor.capsule_id),
    ]
    assert set(host.instances) == {stable.descriptor.capsule_id}


def test_controller_reconcile_failure_preserves_previous_service() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    resolver = _Resolver((stable,))
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    policy = DeploymentPolicy()
    controller.activate("fixture-prod", policy)
    catalog.transaction().bind(
        "fixture-prod", replacement.descriptor.capsule_id
    ).commit()

    with pytest.raises(KeyError):
        controller.reconcile("fixture-prod", policy)
    assert set(host.instances) == {stable.descriptor.capsule_id}
    assert host.unloads == []
    assert (
        controller.route(
            "fixture-prod", "after-failed-cutover", policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )

    resolver.specs[replacement.descriptor.capsule_id] = replacement
    result = controller.reconcile("fixture-prod", policy)
    assert result.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert set(host.instances) == {replacement.descriptor.capsule_id}
    assert (
        controller.route(
            "fixture-prod", "after-cutover", policy
        ).binding.entry.descriptor.capsule_id
        == replacement.descriptor.capsule_id
    )


def test_controller_routes_only_the_last_successfully_activated_revision() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, replacement)),
    )
    policy = DeploymentPolicy()
    activated = controller.activate("fixture-prod", policy)
    catalog.transaction().bind(
        "fixture-prod", replacement.descriptor.capsule_id
    ).commit()

    before = controller.route("fixture-prod", "published-not-active", policy)
    assert before.binding.catalog_revision == activated[0].catalog_revision
    assert before.binding.entry.descriptor.capsule_id == stable.descriptor.capsule_id
    assert [spec.descriptor.capsule_id for spec, _policy in host.loads] == [
        stable.descriptor.capsule_id
    ]

    reconciled = controller.reconcile("fixture-prod", policy)
    after = controller.route("fixture-prod", "now-active", policy)
    assert after.binding.catalog_revision == reconciled.catalog_revision
    assert (
        after.binding.entry.descriptor.capsule_id == replacement.descriptor.capsule_id
    )


def test_controller_reconciles_complete_catalog_revision_atomically() -> None:
    stable = _load_spec("stable")
    replacement_a = _load_spec("canary")
    replacement_b = _load_spec("third")
    catalog = CapsuleCatalog()
    initial = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement_a, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement_b, CapsuleStatus.PRODUCTION))
        .bind("tenant-a", stable.descriptor.capsule_id)
        .bind("tenant-b", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    resolver = _Resolver((stable, replacement_a))
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    old_policy = DeploymentPolicy(drain_timeout_ms=1111)
    new_policy = DeploymentPolicy(drain_timeout_ms=2222)
    activated = controller.reconcile_revision(
        {"tenant-a": old_policy, "tenant-b": old_policy}
    )
    assert activated.catalog_revision == initial.revision
    assert activated.active_aliases == ("tenant-a", "tenant-b")

    changed = (
        catalog.transaction()
        .bind("tenant-a", replacement_a.descriptor.capsule_id)
        .bind("tenant-b", replacement_b.descriptor.capsule_id)
        .commit()
    )
    with pytest.raises(DeploymentControlError, match="exactly every alias"):
        controller.reconcile_revision({"tenant-a": new_policy})
    with pytest.raises(KeyError):
        controller.reconcile_revision({"tenant-a": new_policy, "tenant-b": new_policy})

    # The first replacement is warm, but neither alias observed the partially
    # prepared Catalog revision after the second replacement failed.
    status = controller.deployment_status()
    assert {
        deployment.route.alias: deployment.catalog_revision
        for deployment in status.active_deployments
    } == {"tenant-a": initial.revision, "tenant-b": initial.revision}
    assert (
        controller.route(
            "tenant-a", "after-failed-revision", old_policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )
    assert (
        controller.route(
            "tenant-b", "after-failed-revision", old_policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )
    assert set(host.instances) == {
        stable.descriptor.capsule_id,
        replacement_a.descriptor.capsule_id,
    }

    resolver.specs[replacement_b.descriptor.capsule_id] = replacement_b
    before = len(host.events)
    reconciled = controller.reconcile_revision(
        {"tenant-a": new_policy, "tenant-b": new_policy}
    )
    assert reconciled.catalog_revision == changed.revision
    assert {binding.alias for binding in reconciled.bindings} == {
        "tenant-a",
        "tenant-b",
    }
    assert reconciled.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.events[before:] == [
        ("load", replacement_b.descriptor.capsule_id),
        ("unload", stable.descriptor.capsule_id),
    ]
    # Reclamation is governed by the old resident policy, not the new route.
    assert host.unloads[-1] == (stable.descriptor.capsule_id, 1111)
    assert set(host.instances) == {
        replacement_a.descriptor.capsule_id,
        replacement_b.descriptor.capsule_id,
    }

    removed = catalog.transaction().unbind("tenant-b").commit()
    reduced = controller.reconcile_revision({"tenant-a": new_policy})
    assert reduced.catalog_revision == removed.revision
    assert reduced.active_aliases == ("tenant-a",)
    assert reduced.deactivated_aliases == ("tenant-b",)
    assert reduced.unloaded_capsule_ids == (replacement_b.descriptor.capsule_id,)
    assert host.unloads[-1] == (replacement_b.descriptor.capsule_id, 2222)
    with pytest.raises(DeploymentControlError, match="deactivated"):
        controller.route("tenant-b", "removed-from-revision", new_policy)


def test_controller_publishes_new_route_before_old_capsule_finishes_draining() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class BlockingDrainHost(_Host):
        def __init__(self) -> None:
            super().__init__()
            self.drain_started = threading.Event()
            self.finish_drain = threading.Event()

        def unload(self, capsule_id, timeout_ms=None):
            self.unloads.append((capsule_id, timeout_ms))
            self.events.append(("unload", capsule_id))
            self.drain_started.set()
            if not self.finish_drain.wait(timeout=2):
                raise TimeoutError("test did not release the blocking drain")
            return self.instances.pop(capsule_id, None) is not None

    host = BlockingDrainHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, replacement)),
    )
    policy = DeploymentPolicy()
    controller.activate("fixture-prod", policy)
    catalog.transaction().bind(
        "fixture-prod", replacement.descriptor.capsule_id
    ).commit()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(controller.reconcile, "fixture-prod", policy)
        assert host.drain_started.wait(timeout=1)
        try:
            routed = controller.route("fixture-prod", "during-drain", policy)
            assert routed.binding.entry.descriptor.capsule_id == (
                replacement.descriptor.capsule_id
            )
            assert not future.done()
        finally:
            host.finish_drain.set()
        future.result(timeout=2)


def test_controller_exposes_and_retries_reclamation_without_catalog_reload() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    initial = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class FailOnceHost(_Host):
        def __init__(self) -> None:
            super().__init__()
            self.failures_remaining = 1

        def unload(self, capsule_id, timeout_ms=None):
            self.unloads.append((capsule_id, timeout_ms))
            self.events.append(("unload", capsule_id))
            if self.failures_remaining:
                self.failures_remaining -= 1
                raise RuntimeError("sensitive host detail must not enter status")
            return self.instances.pop(capsule_id, None) is not None

    host = FailOnceHost()
    resolver = _Resolver((stable, replacement))
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    policy = DeploymentPolicy(drain_timeout_ms=7654)
    controller.activate("fixture-prod", policy)
    promoted = (
        catalog.transaction()
        .bind("fixture-prod", replacement.descriptor.capsule_id)
        .commit()
    )

    with pytest.raises(DeploymentReclamationError) as captured:
        controller.reconcile("fixture-prod", policy)
    error = captured.value
    assert error.reconciliation is not None
    assert error.reconciliation.catalog_revision == promoted.revision
    assert error.reconciliation.pending_reclamation_ids == (
        stable.descriptor.capsule_id,
    )
    assert error.outcome.failed_capsule_ids == (stable.descriptor.capsule_id,)
    assert (
        controller.route(
            "fixture-prod", "cutover-survived", policy
        ).binding.entry.descriptor.capsule_id
        == replacement.descriptor.capsule_id
    )

    status = controller.deployment_status()
    assert status.active_deployments[0].catalog_revision == promoted.revision
    assert status.active_deployments[0].route.stable_capsule_id == (
        replacement.descriptor.capsule_id
    )
    assert status.loaded_capsule_ids == tuple(
        sorted((stable.descriptor.capsule_id, replacement.descriptor.capsule_id))
    )
    assert len(status.pending_reclamations) == 1
    pending = status.pending_reclamations[0]
    assert pending.capsule_id == stable.descriptor.capsule_id
    assert pending.drain_timeout_ms == 7654
    assert pending.attempts == 1
    assert pending.last_error_type == "RuntimeError"
    assert "sensitive host detail" not in str(status.to_dict())
    resolver_calls_before_retry = tuple(resolver.calls)

    restored = catalog.rollback(
        initial.revision,
        expected_revision=promoted.revision,
    )
    with pytest.raises(DeploymentControlError, match="pending reclamation"):
        controller.reconcile("fixture-prod", policy)
    assert tuple(resolver.calls) == resolver_calls_before_retry
    assert (
        controller.route(
            "fixture-prod", "rollback-not-yet-safe", policy
        ).binding.entry.descriptor.capsule_id
        == replacement.descriptor.capsule_id
    )

    retried = controller.retry_reclamation()
    assert retried.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert retried.pending_capsule_ids == ()
    assert retried.failed_capsule_ids == ()
    assert tuple(resolver.calls) == resolver_calls_before_retry
    assert host.unloads == [
        (stable.descriptor.capsule_id, 7654),
        (stable.descriptor.capsule_id, 7654),
    ]
    rolled_back = controller.reconcile("fixture-prod", policy)
    assert rolled_back.catalog_revision == restored.revision
    assert rolled_back.unloaded_capsule_ids == (replacement.descriptor.capsule_id,)
    final_status = controller.deployment_status()
    assert final_status.loaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert final_status.pending_reclamations == ()
    assert controller.retry_reclamation().pending_capsule_ids == ()


def test_controller_reconcile_protects_capsules_shared_by_active_aliases() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("tenant-a", stable.descriptor.capsule_id)
        .bind("tenant-b", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable, replacement)),
    )
    policy = DeploymentPolicy()
    controller.activate("tenant-a", policy)
    controller.activate("tenant-b", policy)

    catalog.transaction().bind("tenant-a", replacement.descriptor.capsule_id).commit()
    first = controller.reconcile("tenant-a", policy)
    assert first.unloaded_capsule_ids == ()
    assert set(host.instances) == {
        stable.descriptor.capsule_id,
        replacement.descriptor.capsule_id,
    }

    catalog.transaction().bind("tenant-b", replacement.descriptor.capsule_id).commit()
    second = controller.reconcile("tenant-b", policy)
    assert second.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert set(host.instances) == {replacement.descriptor.capsule_id}


def test_controller_deactivates_alias_without_lazy_resurrection() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("tenant-a", stable.descriptor.capsule_id)
        .bind("tenant-b", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=2468)
    controller.activate("tenant-a", policy)
    controller.activate("tenant-b", policy)

    first = controller.deactivate("tenant-a")
    assert first.unloaded_capsule_ids == ()
    assert set(host.instances) == {stable.descriptor.capsule_id}
    with pytest.raises(DeploymentControlError, match="deactivated"):
        controller.route("tenant-a", "must-not-resurrect", policy)
    assert (
        controller.route(
            "tenant-b", "still-active", policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )

    second = controller.deactivate("tenant-b")
    assert second.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.unloads == [(stable.descriptor.capsule_id, 2468)]
    assert host.instances == {}
    assert controller.deactivate("tenant-b").unloaded_capsule_ids == ()
    inactive = controller.deployment_status()
    assert inactive.active_deployments == ()
    assert inactive.deactivated_aliases == ("tenant-a", "tenant-b")

    activated = controller.activate("tenant-a", policy)
    assert activated[0].entry.descriptor.capsule_id == stable.descriptor.capsule_id
    status = controller.deployment_status()
    assert [item.route.alias for item in status.active_deployments] == ["tenant-a"]
    assert status.deactivated_aliases == ("tenant-b",)
    assert set(host.instances) == {stable.descriptor.capsule_id}


def test_controller_retire_commits_catalog_before_runtime_deactivation() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    bound = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    resolver = _Resolver((stable,))
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    policy = DeploymentPolicy(drain_timeout_ms=3579)
    controller.activate("fixture-prod", policy)

    with pytest.raises(CatalogConflictError, match="revision"):
        controller.retire(
            "fixture-prod",
            expected_catalog_revision=bound.revision - 1,
        )
    assert host.unloads == []
    assert controller.route("fixture-prod", "still-active", policy)

    retirement = controller.retire(
        "fixture-prod",
        expected_catalog_revision=bound.revision,
    )
    assert retirement.catalog_revision == bound.revision + 1
    assert retirement.alias == "fixture-prod"
    assert retirement.reclamation.unloaded_capsule_ids == (
        stable.descriptor.capsule_id,
    )
    assert catalog.snapshot().routes == ()
    assert host.unloads == [(stable.descriptor.capsule_id, 3579)]

    restarted = CatalogDeploymentController(
        catalog=catalog,
        host=_Host(),
        resolver=resolver,
    )
    with pytest.raises(CapsuleContractError, match="alias is not registered"):
        restarted.route("fixture-prod", "must-stay-retired", policy)


def test_controller_retirement_reports_durable_intent_when_cleanup_fails() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    bound = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class FailingUnloadHost(_Host):
        def unload(self, capsule_id, timeout_ms=None):
            self.unloads.append((capsule_id, timeout_ms))
            raise TimeoutError("injected retirement cleanup failure")

    host = FailingUnloadHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=4680)
    controller.activate("fixture-prod", policy)

    with pytest.raises(DeploymentRetirementError) as captured:
        controller.retire(
            "fixture-prod",
            expected_catalog_revision=bound.revision,
        )
    retirement = captured.value.retirement
    assert retirement.catalog_revision == bound.revision + 1
    assert retirement.reclamation.failed_capsule_ids == (stable.descriptor.capsule_id,)
    assert catalog.snapshot().routes == ()
    status = controller.deployment_status()
    assert status.deactivated_aliases == ("fixture-prod",)
    assert status.pending_reclamations[0].last_error_type == "TimeoutError"


def test_controller_shutdown_drains_before_host_close_and_is_idempotent() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("tenant-a", stable.descriptor.capsule_id)
        .bind("tenant-b", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=5791)
    controller.activate("tenant-a", policy)
    controller.activate("tenant-b", policy)

    before = len(host.events)
    outcome = controller.shutdown()
    assert outcome.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.events[before:] == [
        ("unload", stable.descriptor.capsule_id),
        ("close", "host"),
    ]
    assert host.unloads == [(stable.descriptor.capsule_id, 5791)]
    assert host.close_calls == 1
    status = controller.deployment_status()
    assert status.lifecycle is DeploymentControllerLifecycle.CLOSED
    assert status.active_deployments == ()
    assert status.loaded_capsule_ids == ()
    assert status.deactivated_aliases == ("tenant-a", "tenant-b")
    with pytest.raises(DeploymentControlError, match="closed"):
        controller.route("tenant-a", "after-close", policy)
    with pytest.raises(DeploymentControlError, match="closed"):
        controller.activate("tenant-a", policy)
    assert controller.shutdown() == ReclamationOutcome((), (), ())
    assert host.close_calls == 1

    restarted_host = _Host()
    restarted = CatalogDeploymentController(
        catalog=catalog,
        host=restarted_host,
        resolver=_Resolver((stable,)),
    )
    assert restarted.activate("tenant-a", policy)
    assert set(restarted_host.instances) == {stable.descriptor.capsule_id}


def test_controller_shutdown_failure_stops_routing_and_retries_before_close() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class FailOnceHost(_Host):
        def __init__(self) -> None:
            super().__init__()
            self.failures_remaining = 1

        def unload(self, capsule_id, timeout_ms=None):
            self.unloads.append((capsule_id, timeout_ms))
            if self.failures_remaining:
                self.failures_remaining -= 1
                raise TimeoutError("injected shutdown drain failure")
            return self.instances.pop(capsule_id, None) is not None

    host = FailOnceHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=6802)
    controller.activate("fixture-prod", policy)

    with pytest.raises(DeploymentShutdownError) as captured:
        controller.shutdown()
    assert captured.value.outcome.failed_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.close_calls == 0
    status = controller.deployment_status()
    assert status.lifecycle is DeploymentControllerLifecycle.SHUTTING_DOWN
    assert status.active_deployments == ()
    assert status.pending_reclamations[0].attempts == 1
    with pytest.raises(DeploymentControlError, match="shutting_down"):
        controller.route("fixture-prod", "must-not-route", policy)

    retried = controller.retry_reclamation()
    assert retried.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.close_calls == 0
    controller.shutdown()
    assert host.close_calls == 1
    assert controller.deployment_status().lifecycle is (
        DeploymentControllerLifecycle.CLOSED
    )


def test_controller_shutdown_drains_warm_resident_after_partial_preload() -> None:
    catalog, stable, _canary = _catalog_with_rollout()
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=7913)

    with pytest.raises(KeyError):
        controller.activate("fixture-prod", policy)
    before = controller.deployment_status()
    assert before.active_deployments == ()
    assert before.loaded_capsule_ids == (stable.descriptor.capsule_id,)

    outcome = controller.shutdown()
    assert outcome.unloaded_capsule_ids == (stable.descriptor.capsule_id,)
    assert host.events[-2:] == [
        ("unload", stable.descriptor.capsule_id),
        ("close", "host"),
    ]
    assert host.unloads == [(stable.descriptor.capsule_id, 7913)]


def test_controller_retries_host_close_without_repeating_unload() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class FailOnceCloseHost(_Host):
        def close(self):
            self.close_calls += 1
            self.events.append(("close", "host"))
            if self.close_calls == 1:
                raise RuntimeError("injected Host close failure")
            self.instances.clear()

    host = FailOnceCloseHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    policy = DeploymentPolicy(drain_timeout_ms=8024)
    controller.activate("fixture-prod", policy)

    with pytest.raises(DeploymentShutdownError) as captured:
        controller.shutdown()
    assert captured.value.outcome.unloaded_capsule_ids == (
        stable.descriptor.capsule_id,
    )
    assert captured.value.host_close_error_type == "RuntimeError"
    assert controller.loaded_capsule_ids() == ()
    assert controller.deployment_status().lifecycle is (
        DeploymentControllerLifecycle.SHUTTING_DOWN
    )

    second = controller.shutdown()
    assert second.unloaded_capsule_ids == ()
    assert host.unloads == [(stable.descriptor.capsule_id, 8024)]
    assert host.close_calls == 2
    assert controller.deployment_status().lifecycle is (
        DeploymentControllerLifecycle.CLOSED
    )


def test_supervisor_observes_noops_retries_and_applies_rollback_revision() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    initial = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    host = _Host()
    artifacts = _Resolver((stable, replacement))
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=artifacts,
    )
    policy = DeploymentPolicy(drain_timeout_ms=9135)

    class Policies:
        def __init__(self) -> None:
            self.calls: list[int] = []

        def resolve(self, snapshot):
            self.calls.append(snapshot.revision)
            return {route.alias: policy for route in snapshot.routes}

    policies = Policies()
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    assert supervisor.state().observed_revision is None

    first = supervisor.step()
    assert first.applied and first.observed_revision == initial.revision
    steady = supervisor.step()
    assert not steady.applied and steady.reconciliation is None
    assert len(host.loads) == 1

    changed = (
        catalog.transaction()
        .bind("fixture-prod", replacement.descriptor.capsule_id)
        .commit()
    )
    artifacts.specs.pop(replacement.descriptor.capsule_id)
    with pytest.raises(KeyError):
        supervisor.step()
    failed = supervisor.state()
    assert failed.observed_revision == changed.revision
    assert failed.applied_revision == initial.revision
    assert failed.last_error_type == "KeyError"
    assert not failed.in_sync
    assert (
        controller.route(
            "fixture-prod", "after-supervisor-failure", policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )

    artifacts.specs[replacement.descriptor.capsule_id] = replacement
    recovered = supervisor.step()
    assert recovered.applied and recovered.observed_revision == changed.revision
    recovered_state = supervisor.state()
    assert recovered_state.applied_revision == changed.revision
    assert recovered_state.last_error_type is None
    assert recovered_state.in_sync

    restored = catalog.rollback(
        initial.revision,
        expected_revision=changed.revision,
    )
    rolled_back = supervisor.step()
    assert rolled_back.applied and rolled_back.observed_revision == restored.revision
    assert (
        controller.route(
            "fixture-prod", "after-supervisor-rollback", policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )
    state = supervisor.state()
    assert state.attempts == 5
    assert state.successful_applies == 3
    assert state.applied_revision == restored.revision
    assert policies.calls == [1, 1, 2, 2, 3]

    controller.shutdown()
    with pytest.raises(DeploymentControlError, match="closed"):
        supervisor.step()
    assert supervisor.state().controller_lifecycle is (
        DeploymentControllerLifecycle.CLOSED
    )
    assert not supervisor.state().in_sync


def test_supervisor_rejects_catalog_change_between_observation_and_apply() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    initial = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )

    class RacingArtifacts(_Resolver):
        def __init__(self) -> None:
            super().__init__((stable, replacement))
            self.mutate_on_capsule_id: str | None = None

        def resolve(self, entry):
            spec = super().resolve(entry)
            if entry.descriptor.capsule_id == self.mutate_on_capsule_id:
                self.mutate_on_capsule_id = None
                catalog.transaction().bind(
                    "fixture-prod", stable.descriptor.capsule_id
                ).commit()
            return spec

    host = _Host()
    artifacts = RacingArtifacts()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=artifacts,
    )
    policy = DeploymentPolicy()

    class RacingPolicies:
        def __init__(self) -> None:
            self.mutate_revision: int | None = None

        def resolve(self, snapshot):
            if snapshot.revision == self.mutate_revision:
                self.mutate_revision = None
                catalog.transaction().bind(
                    "fixture-prod", stable.descriptor.capsule_id
                ).commit()
            return {route.alias: policy for route in snapshot.routes}

    policies = RacingPolicies()
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=policies,
    )
    supervisor.step()
    changed = (
        catalog.transaction()
        .bind("fixture-prod", replacement.descriptor.capsule_id)
        .commit()
    )
    policies.mutate_revision = changed.revision

    with pytest.raises(CatalogConflictError, match="revision"):
        supervisor.step()
    state = supervisor.state()
    assert state.observed_revision == changed.revision
    assert state.applied_revision == initial.revision
    assert state.last_error_type == "CatalogConflictError"
    assert [spec.descriptor.capsule_id for spec, _policy in host.loads] == [
        stable.descriptor.capsule_id
    ]

    latest = catalog.snapshot()
    applied = supervisor.step()
    assert applied.applied and applied.observed_revision == latest.revision
    assert supervisor.state().applied_revision == latest.revision
    assert len(host.loads) == 1

    changed_during_load = (
        catalog.transaction()
        .bind("fixture-prod", replacement.descriptor.capsule_id)
        .commit()
    )
    artifacts.mutate_on_capsule_id = replacement.descriptor.capsule_id
    with pytest.raises(CatalogConflictError, match="revision"):
        supervisor.step()
    after_load_race = supervisor.state()
    assert after_load_race.observed_revision == changed_during_load.revision
    assert after_load_race.applied_revision == latest.revision
    assert (
        controller.route(
            "fixture-prod", "after-load-race", policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )
    assert set(host.instances) == {
        stable.descriptor.capsule_id,
        replacement.descriptor.capsule_id,
    }

    newest = catalog.snapshot()
    converged = supervisor.step()
    assert converged.applied and converged.observed_revision == newest.revision
    assert set(host.instances) == {stable.descriptor.capsule_id}


def test_supervisor_rejects_policy_change_at_atomic_publication_guard() -> None:
    stable = _load_spec("stable")
    replacement = _load_spec("canary")
    catalog = CapsuleCatalog()
    initial = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .register(_entry(replacement, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    authority = DeploymentPolicyAuthority()
    original_policy = DeploymentPolicy(max_queue_size=8)
    authority.transaction(catalog_revision=initial.revision).bind(
        "fixture-prod", original_policy
    ).commit()

    class RacingArtifacts(_Resolver):
        race = False

        def resolve(self, entry):
            spec = super().resolve(entry)
            if self.race:
                self.race = False
                authority.transaction(catalog_revision=catalog.snapshot().revision).bind(
                    "fixture-prod", DeploymentPolicy(max_queue_size=32)
                ).commit()
            return spec

    artifacts = RacingArtifacts((stable, replacement))
    host = _Host()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=artifacts,
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=AuthorityDeploymentPolicyResolver(authority),
    )
    first = supervisor.step()
    assert first.observed_policy_revision == 1

    changed = catalog.transaction().bind(
        "fixture-prod", replacement.descriptor.capsule_id
    ).commit()
    authority.transaction(catalog_revision=changed.revision).bind(
        "fixture-prod", original_policy
    ).commit()
    artifacts.race = True

    with pytest.raises(DeploymentPolicyConflictError, match="changed"):
        supervisor.step()

    state = supervisor.state()
    assert state.observed_policy_revision == 2
    assert state.applied_policy_revision == 1
    assert not state.in_sync
    assert (
        controller.route(
            "fixture-prod", "after-policy-race", original_policy
        ).binding.entry.descriptor.capsule_id
        == stable.descriptor.capsule_id
    )

    converged = supervisor.step()
    assert converged.applied
    assert converged.observed_policy_revision == 3
    current_policy = authority.snapshot().policies["fixture-prod"]
    assert controller.route(
        "fixture-prod", "after-policy-retry", current_policy
    ).binding.entry.descriptor.capsule_id == replacement.descriptor.capsule_id
    assert supervisor.state().applied_policy_revision == 3


def test_supervisor_records_catalog_observation_failure() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    snapshot = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=_Host(),
        resolver=_Resolver((stable,)),
    )

    class Policies:
        def resolve(self, observed):
            return {route.alias: DeploymentPolicy() for route in observed.routes}

    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=Policies(),
    )
    supervisor.step()
    original_snapshot = controller.catalog_snapshot

    def unavailable():
        raise OSError("credential-bearing connector detail")

    controller.catalog_snapshot = unavailable  # type: ignore[method-assign]
    with pytest.raises(OSError):
        supervisor.step()
    state = supervisor.state()
    assert state.observed_revision == snapshot.revision
    assert state.applied_revision == snapshot.revision
    assert state.attempts == 2
    assert state.last_error_type == "OSError"
    assert not state.in_sync
    assert "credential" not in str(state.to_dict())
    controller.catalog_snapshot = original_snapshot  # type: ignore[method-assign]
    controller.shutdown()


def test_static_policy_resolver_requires_exact_catalog_alias_coverage() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    snapshot = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    policy = DeploymentPolicy(max_queue_size=73)
    resolver = StaticDeploymentPolicyResolver({"fixture-prod": policy})
    assert resolver.resolve(snapshot) == {"fixture-prod": policy}

    missing = StaticDeploymentPolicyResolver({})
    with pytest.raises(DeploymentControlError, match="exactly"):
        missing.resolve(snapshot)
    with pytest.raises(TypeError, match="DeploymentPolicy"):
        StaticDeploymentPolicyResolver({"fixture-prod": object()})


def _service_request(app, method: str, path: str):
    async def request():
        sent = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            sent.append(message)

        await app(
            {"type": "http", "method": method, "path": path, "headers": []},
            receive,
            send,
        )
        return sent[0]["status"], dict(sent[0]["headers"]), sent[1]["body"]

    return asyncio.run(request())


def test_deployment_service_retries_becomes_ready_and_restarts_cleanly() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    revision = (
        catalog.transaction()
        .register(_entry(stable, CapsuleStatus.PRODUCTION))
        .bind("fixture-prod", stable.descriptor.capsule_id)
        .commit()
    )
    policy = DeploymentPolicy(drain_timeout_ms=313)

    class Policies:
        def resolve(self, snapshot):
            return {route.alias: policy for route in snapshot.routes}

    host = _Host()
    resolver = _Resolver((stable,))
    resolver.specs.pop(stable.descriptor.capsule_id)
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=resolver,
    )
    supervisor = CatalogDeploymentSupervisor(
        controller=controller,
        policy_resolver=Policies(),
    )
    observed_statuses = []
    observed_http = []
    waits = []
    holder = {}

    def waiter(_stop, timeout_seconds):
        waits.append(round(timeout_seconds * 1_000))
        if len(waits) == 2:
            resolver.specs[stable.descriptor.capsule_id] = stable
        if len(waits) == 3:
            service = holder["service"]
            observed_statuses.append(service.status())
            app = DeploymentServiceAsgiApplication(service)
            observed_http.append(_service_request(app, "GET", "/ready"))
            observed_http.append(_service_request(app, "GET", "/metrics"))
        return len(waits) == 4

    service = CatalogDeploymentService(
        supervisor=supervisor,
        config=DeploymentServiceConfig(
            poll_interval_ms=50,
            initial_backoff_ms=100,
            max_backoff_ms=500,
            jitter_ratio=0,
        ),
        waiter=waiter,
    )
    holder["service"] = service
    outcome = service.run()
    assert outcome.pending_capsule_ids == ()
    assert waits == [100, 200, 50, 50]
    ready = observed_statuses[0]
    assert ready.lifecycle is DeploymentServiceLifecycle.RUNNING
    assert ready.ready and ready.live
    assert ready.supervisor.applied_revision == revision.revision
    assert ready.cycles == 3 and ready.successful_cycles == 1
    assert observed_http[0][0] == 200
    assert json.loads(observed_http[0][2])["ready"] is True
    assert observed_http[1][0] == 200
    assert b"enginetailor_deployment_service_ready 1" in observed_http[1][2]

    stopped = service.status()
    assert stopped.lifecycle is DeploymentServiceLifecycle.STOPPED
    assert not stopped.live and not stopped.ready
    assert stopped.cycles == 4 and stopped.successful_cycles == 2
    assert host.unloads == [(stable.descriptor.capsule_id, 313)]
    assert host.close_calls == 1
    assert (
        _service_request(DeploymentServiceAsgiApplication(service), "GET", "/live")[0]
        == 503
    )

    restarted_host = _Host()
    restarted_controller = CatalogDeploymentController(
        catalog=catalog,
        host=restarted_host,
        resolver=_Resolver((stable,)),
    )
    restarted = CatalogDeploymentService(
        supervisor=CatalogDeploymentSupervisor(
            controller=restarted_controller,
            policy_resolver=Policies(),
        ),
        waiter=lambda _stop, _timeout: True,
    )
    restarted.run()
    assert len(restarted_host.loads) == 1
    assert restarted_host.close_calls == 1


def test_deployment_service_backoff_and_http_contract_validation() -> None:
    config = DeploymentServiceConfig(
        poll_interval_ms=10,
        initial_backoff_ms=100,
        max_backoff_ms=350,
        jitter_ratio=0.2,
    )
    assert [config.retry_delay_ms(index, 0.5) for index in range(1, 6)] == [
        100,
        200,
        350,
        350,
        350,
    ]
    assert config.retry_delay_ms(1, 0) == 80
    assert config.retry_delay_ms(1, 1) == 120
    with pytest.raises(DeploymentControlError, match="initial_backoff"):
        DeploymentServiceConfig(initial_backoff_ms=2, max_backoff_ms=1)
    with pytest.raises(DeploymentControlError, match="jitter_ratio"):
        DeploymentServiceConfig(jitter_ratio=float("nan"))

    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(stable, CapsuleStatus.PRODUCTION)).bind(
        "fixture-prod", stable.descriptor.capsule_id
    ).commit()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=_Host(),
        resolver=_Resolver((stable,)),
    )

    class Policies:
        def resolve(self, snapshot):
            return {route.alias: DeploymentPolicy() for route in snapshot.routes}

    service = CatalogDeploymentService(
        supervisor=CatalogDeploymentSupervisor(
            controller=controller,
            policy_resolver=Policies(),
        )
    )
    app = DeploymentServiceAsgiApplication(service)
    assert _service_request(app, "GET", "/ready")[0] == 503
    method = _service_request(app, "POST", "/ready")
    assert method[0] == 405 and method[1][b"allow"] == b"GET"
    assert _service_request(app, "GET", "/missing")[0] == 404
    service.shutdown()


def test_deployment_health_metrics_include_runtime_generation_identity() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(stable, CapsuleStatus.PRODUCTION)).bind(
        "fixture-prod", stable.descriptor.capsule_id
    ).commit()
    policy = DeploymentPolicy(max_queue_size=17)

    class Policies:
        def resolve(self, snapshot):
            return {route.alias: policy for route in snapshot.routes}

    class Engine:
        def close(self):
            return None

    host = LocalRuntimeHost(engine_factory=lambda *_args: Engine())
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    service = CatalogDeploymentService(
        supervisor=CatalogDeploymentSupervisor(
            controller=controller,
            policy_resolver=Policies(),
        )
    )
    service._cycle()
    app = DeploymentServiceAsgiApplication(
        service,
        controller_metrics=controller.prometheus_metrics,
        runtime_metrics=host.prometheus_metrics,
    )

    response = _service_request(app, "GET", "/metrics")
    metrics = response[2].decode()
    generation = controller.deployment_status().active_deployments[
        0
    ].deployment_generation
    assert response[0] == 200
    assert "enginetailor_deployment_service_ready" in metrics
    assert "enginetailor_deployment_resident_state" in metrics
    assert 'state="active"' in metrics
    assert "enginetailor_runtime_live" in metrics
    assert f'capsule_id="{stable.descriptor.capsule_id}"' in metrics
    assert f'generation="{generation}"' in metrics
    service.shutdown()


def test_deployment_service_retries_incomplete_coordinated_shutdown() -> None:
    stable = _load_spec("stable")
    catalog = CapsuleCatalog()
    catalog.transaction().register(_entry(stable, CapsuleStatus.PRODUCTION)).bind(
        "fixture-prod", stable.descriptor.capsule_id
    ).commit()

    class CloseRetryHost(_Host):
        def close(self):
            self.close_calls += 1
            self.events.append(("close", "host"))
            if self.close_calls == 1:
                raise RuntimeError("operator connector detail")
            self.instances.clear()

    class Policies:
        def resolve(self, snapshot):
            return {
                route.alias: DeploymentPolicy(drain_timeout_ms=717)
                for route in snapshot.routes
            }

    host = CloseRetryHost()
    controller = CatalogDeploymentController(
        catalog=catalog,
        host=host,
        resolver=_Resolver((stable,)),
    )
    service = CatalogDeploymentService(
        supervisor=CatalogDeploymentSupervisor(
            controller=controller,
            policy_resolver=Policies(),
        ),
        waiter=lambda _stop, _timeout: True,
    )
    with pytest.raises(DeploymentShutdownError, match="incomplete"):
        service.run()
    incomplete = service.status()
    assert incomplete.lifecycle is DeploymentServiceLifecycle.STOPPING
    assert incomplete.last_error_type == "DeploymentShutdownError"
    assert not incomplete.ready
    assert host.unloads == [(stable.descriptor.capsule_id, 717)]

    outcome = service.shutdown()
    assert outcome.pending_capsule_ids == ()
    assert service.status().lifecycle is DeploymentServiceLifecycle.STOPPED
    assert host.unloads == [(stable.descriptor.capsule_id, 717)]
    assert host.close_calls == 2
