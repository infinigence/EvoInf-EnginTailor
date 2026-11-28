"""Revision observer for the shared Catalog deployment control plane.

The supervisor owns policy resolution and retry state. Target plugins do not
participate in Catalog observation, policy selection, or cutover decisions.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..artifacts.catalog import CatalogSnapshot
from ..runtime.contracts import DeploymentPolicy
from .deployment import (
    CatalogDeploymentController,
    DeploymentControlError,
    DeploymentControllerLifecycle,
    ReclamationOutcome,
    RevisionReconciliation,
)
from .policy import (
    DeploymentPolicyResolution,
    RevisionedDeploymentPolicyResolver,
)


@runtime_checkable
class DeploymentPolicyResolver(Protocol):
    """Resolve operator policy for every alias in one immutable snapshot."""

    def resolve(
        self,
        snapshot: CatalogSnapshot,
    ) -> Mapping[str, DeploymentPolicy]: ...


class StaticDeploymentPolicyResolver(DeploymentPolicyResolver):
    """Immutable explicit alias policies for one operator deployment unit."""

    def __init__(self, policies: Mapping[str, DeploymentPolicy]) -> None:
        if not isinstance(policies, Mapping):
            raise TypeError("policies must be a mapping")
        if any(not isinstance(alias, str) or not alias.strip() for alias in policies):
            raise DeploymentControlError("policy aliases must be non-empty strings")
        if any(
            not isinstance(policy, DeploymentPolicy) for policy in policies.values()
        ):
            raise TypeError("policy values must be DeploymentPolicy instances")
        self._policies = dict(policies)

    def resolve(self, snapshot: CatalogSnapshot) -> Mapping[str, DeploymentPolicy]:
        if not isinstance(snapshot, CatalogSnapshot):
            raise TypeError("snapshot must be a CatalogSnapshot")
        aliases = tuple(route.alias for route in snapshot.routes)
        if tuple(sorted(self._policies)) != aliases:
            raise DeploymentControlError(
                "static policies must cover exactly every snapshot alias"
            )
        return dict(self._policies)


@dataclass(frozen=True)
class DeploymentSupervisorState:
    """Sanitized deterministic observer/apply state."""

    observed_revision: int | None
    applied_revision: int | None
    attempts: int
    successful_applies: int
    last_error_type: str | None
    in_sync: bool
    controller_lifecycle: DeploymentControllerLifecycle
    observed_policy_revision: int | None = None
    applied_policy_revision: int | None = None

    def __post_init__(self) -> None:
        for name in (
            "observed_revision",
            "applied_revision",
            "observed_policy_revision",
            "applied_policy_revision",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise DeploymentControlError(f"{name} must be None or an integer >= 0")
        for name in ("attempts", "successful_applies"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DeploymentControlError(f"{name} must be an integer >= 0")
        if self.successful_applies > self.attempts:
            raise DeploymentControlError("successful_applies cannot exceed attempts")
        if self.last_error_type is not None and (
            not isinstance(self.last_error_type, str)
            or not self.last_error_type.strip()
        ):
            raise DeploymentControlError(
                "last_error_type must be None or a non-empty string"
            )
        if not isinstance(self.in_sync, bool):
            raise DeploymentControlError("in_sync must be boolean")
        if not isinstance(self.controller_lifecycle, DeploymentControllerLifecycle):
            raise DeploymentControlError(
                "controller_lifecycle must be a DeploymentControllerLifecycle"
            )
        if self.in_sync and (
            self.observed_revision is None
            or self.applied_revision != self.observed_revision
            or self.last_error_type is not None
            or self.controller_lifecycle is not DeploymentControllerLifecycle.OPEN
            or (
                self.observed_policy_revision is not None
                and self.applied_policy_revision != self.observed_policy_revision
            )
        ):
            raise DeploymentControlError("in_sync supervisor state is inconsistent")

    def to_dict(self) -> dict[str, object]:
        return {
            "observed_revision": self.observed_revision,
            "applied_revision": self.applied_revision,
            "observed_policy_revision": self.observed_policy_revision,
            "applied_policy_revision": self.applied_policy_revision,
            "attempts": self.attempts,
            "successful_applies": self.successful_applies,
            "last_error_type": self.last_error_type,
            "in_sync": self.in_sync,
            "controller_lifecycle": self.controller_lifecycle.value,
        }


@dataclass(frozen=True)
class DeploymentSupervisorStep:
    """One observation cycle, either a no-op or a complete revision apply."""

    observed_revision: int
    applied: bool
    reconciliation: RevisionReconciliation | None
    observed_policy_revision: int | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.observed_revision, bool)
            or not isinstance(self.observed_revision, int)
            or self.observed_revision < 0
        ):
            raise DeploymentControlError("observed_revision must be an integer >= 0")
        if not isinstance(self.applied, bool):
            raise DeploymentControlError("applied must be boolean")
        if self.applied:
            if (
                not isinstance(self.reconciliation, RevisionReconciliation)
                or self.reconciliation.catalog_revision != self.observed_revision
            ):
                raise DeploymentControlError(
                    "an applied step requires its observed reconciliation"
                )
        elif self.reconciliation is not None:
            raise DeploymentControlError("a no-op step cannot contain a reconciliation")
        if self.observed_policy_revision is not None and (
            isinstance(self.observed_policy_revision, bool)
            or not isinstance(self.observed_policy_revision, int)
            or self.observed_policy_revision < 0
        ):
            raise DeploymentControlError(
                "observed_policy_revision must be None or an integer >= 0"
            )


class CatalogDeploymentSupervisor:
    """Observe and converge one Controller to the current Catalog revision."""

    def __init__(
        self,
        *,
        controller: CatalogDeploymentController,
        policy_resolver: DeploymentPolicyResolver
        | RevisionedDeploymentPolicyResolver,
    ) -> None:
        if not isinstance(controller, CatalogDeploymentController):
            raise TypeError("controller must be a CatalogDeploymentController")
        if not isinstance(policy_resolver, (
            DeploymentPolicyResolver,
            RevisionedDeploymentPolicyResolver,
        )):
            raise TypeError("policy_resolver must implement a policy resolver protocol")
        self._controller = controller
        self._policy_resolver = policy_resolver
        self._operation_lock = threading.Lock()
        self._lock = threading.RLock()
        self._observed_revision: int | None = None
        self._applied_revision: int | None = None
        self._observed_policy_revision: int | None = None
        self._applied_policy_revision: int | None = None
        self._attempts = 0
        self._successful_applies = 0
        self._last_error_type: str | None = None
        self._in_sync = False

    def step(self) -> DeploymentSupervisorStep:
        """Observe once and converge, propagating failures for caller backoff."""
        with self._operation_lock:
            with self._lock:
                self._attempts += 1
            try:
                snapshot = self._controller.catalog_snapshot()
                policies, resolution = self._resolve_policies(snapshot)
                policy_revision = (
                    None if resolution is None else resolution.policy_revision
                )
                with self._lock:
                    self._observed_revision = snapshot.revision
                    self._observed_policy_revision = policy_revision
                    if (
                        self._applied_revision != snapshot.revision
                        or (
                            policy_revision is not None
                            and self._applied_policy_revision != policy_revision
                        )
                    ):
                        self._in_sync = False
                if self._matches(snapshot, policies, policy_revision):
                    if resolution is not None:
                        self._assert_policy_current(resolution)
                    with self._lock:
                        self._last_error_type = None
                        self._in_sync = True
                    return DeploymentSupervisorStep(
                        snapshot.revision,
                        False,
                        None,
                        policy_revision,
                    )

                reconciliation = self._controller.reconcile_revision(
                    policies,
                    expected_catalog_revision=snapshot.revision,
                    pre_publish_check=(
                        None
                        if resolution is None
                        else lambda: self._assert_policy_current(resolution)
                    ),
                )
            except Exception as exc:
                with self._lock:
                    self._last_error_type = type(exc).__name__
                    self._in_sync = False
                raise

            with self._lock:
                self._applied_revision = reconciliation.catalog_revision
                self._applied_policy_revision = policy_revision
                self._successful_applies += 1
                self._last_error_type = None
                self._in_sync = True
            return DeploymentSupervisorStep(
                observed_revision=snapshot.revision,
                applied=True,
                reconciliation=reconciliation,
                observed_policy_revision=policy_revision,
            )

    def shutdown(self) -> ReclamationOutcome:
        """Stop observation ownership and coordinate Controller/Host shutdown."""
        with self._operation_lock:
            with self._lock:
                self._in_sync = False
            return self._controller.shutdown()

    def state(self) -> DeploymentSupervisorState:
        lifecycle = self._controller.deployment_status().lifecycle
        with self._lock:
            in_sync = self._in_sync and lifecycle is DeploymentControllerLifecycle.OPEN
            return DeploymentSupervisorState(
                observed_revision=self._observed_revision,
                applied_revision=self._applied_revision,
                observed_policy_revision=self._observed_policy_revision,
                applied_policy_revision=self._applied_policy_revision,
                attempts=self._attempts,
                successful_applies=self._successful_applies,
                last_error_type=self._last_error_type,
                in_sync=in_sync,
                controller_lifecycle=lifecycle,
            )

    def _resolve_policies(
        self,
        snapshot: CatalogSnapshot,
    ) -> tuple[dict[str, DeploymentPolicy], DeploymentPolicyResolution | None]:
        resolution = None
        if isinstance(self._policy_resolver, RevisionedDeploymentPolicyResolver):
            resolution = self._policy_resolver.resolve_revision(snapshot)
            if not isinstance(resolution, DeploymentPolicyResolution):
                raise DeploymentControlError(
                    "revisioned policy resolver returned an invalid resolution"
                )
            resolved = resolution.policies
        else:
            resolved = self._policy_resolver.resolve(snapshot)
        if not isinstance(resolved, Mapping):
            raise DeploymentControlError("policy resolver must return a mapping")
        if any(not isinstance(alias, str) or not alias.strip() for alias in resolved):
            raise DeploymentControlError(
                "policy resolver aliases must be non-empty strings"
            )
        if any(
            not isinstance(policy, DeploymentPolicy) for policy in resolved.values()
        ):
            raise DeploymentControlError(
                "policy resolver values must be DeploymentPolicy instances"
            )
        aliases = tuple(route.alias for route in snapshot.routes)
        if tuple(sorted(resolved)) != aliases:
            raise DeploymentControlError(
                "policy resolver must cover exactly every snapshot alias"
            )
        return dict(resolved), resolution

    def _assert_policy_current(
        self, resolution: DeploymentPolicyResolution
    ) -> None:
        if not isinstance(self._policy_resolver, RevisionedDeploymentPolicyResolver):
            raise DeploymentControlError("revisioned policy resolver is unavailable")
        self._policy_resolver.assert_current(resolution)

    def _matches(
        self,
        snapshot: CatalogSnapshot,
        policies: Mapping[str, DeploymentPolicy],
        policy_revision: int | None,
    ) -> bool:
        with self._lock:
            if self._applied_revision != snapshot.revision:
                return False
            if (
                policy_revision is not None
                and self._applied_policy_revision != policy_revision
            ):
                return False
        status = self._controller.deployment_status()
        if (
            status.lifecycle is not DeploymentControllerLifecycle.OPEN
            or status.pending_reclamations
        ):
            return False
        active = {item.route.alias: item for item in status.active_deployments}
        routes = {route.alias: route for route in snapshot.routes}
        if set(active) != set(routes):
            return False
        if any(
            active[alias].catalog_revision != snapshot.revision
            or active[alias].route != route
            or active[alias].policy != policies[alias]
            for alias, route in routes.items()
        ):
            return False
        desired_capsules = {
            capsule_id
            for route in snapshot.routes
            for capsule_id in (
                route.stable_capsule_id,
                route.canary_capsule_id,
            )
            if capsule_id is not None
        }
        return set(status.loaded_capsule_ids) == desired_capsules


__all__ = [
    "CatalogDeploymentSupervisor",
    "DeploymentPolicyResolver",
    "DeploymentSupervisorState",
    "DeploymentSupervisorStep",
    "StaticDeploymentPolicyResolver",
]
