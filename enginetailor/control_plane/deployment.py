"""Catalog-driven deployment control for immutable Engine Capsules.

The Catalog owns rollout intent, an artifact resolver owns materialization, and
the Runtime Host owns mutable serving state.  Target plugins participate in
none of those control-plane decisions.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from ..artifacts.capsule import CapsuleCatalogEntry, CapsuleStatus
from ..artifacts.catalog import (
    CapsuleCatalog,
    CatalogConflictError,
    CatalogRoute,
    CatalogSnapshot,
)
from ..runtime.contracts import (
    DeploymentPolicy,
    EngineInstance,
    GenerationRuntimeHost,
    RuntimeContractError,
    RuntimeHost,
)
from ..runtime.host import DEFAULT_DEPLOYMENT_GENERATION, CapsuleLoadSpec


class DeploymentControlError(RuntimeContractError):
    """A Catalog deployment decision cannot be admitted by the Runtime Host."""


class DeploymentMode(str, Enum):
    """Lifecycle policy for one controller, independent of target plans."""

    PRODUCTION = "production"
    STAGING = "staging"


class DeploymentControllerLifecycle(str, Enum):
    """Host-ownership lifecycle for one deployment controller."""

    OPEN = "open"
    SHUTTING_DOWN = "shutting_down"
    CLOSED = "closed"


class DeploymentRole(str, Enum):
    STABLE = "stable"
    CANARY = "canary"


@runtime_checkable
class CapsuleArtifactResolver(Protocol):
    """Resolve one immutable Catalog entry into verified local load material."""

    def resolve(self, entry: CapsuleCatalogEntry) -> CapsuleLoadSpec: ...


@dataclass(frozen=True)
class DeploymentBinding:
    """One revision-bound Catalog selection and its loaded engine instance."""

    catalog_revision: int
    alias: str
    role: DeploymentRole
    entry: CapsuleCatalogEntry
    instance: EngineInstance
    deployment_generation: str = DEFAULT_DEPLOYMENT_GENERATION

    def __post_init__(self) -> None:
        if (
            isinstance(self.catalog_revision, bool)
            or not isinstance(self.catalog_revision, int)
            or self.catalog_revision < 0
        ):
            raise DeploymentControlError("catalog_revision must be an integer >= 0")
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if not isinstance(self.role, DeploymentRole):
            raise DeploymentControlError("role must be a DeploymentRole")
        if not isinstance(self.entry, CapsuleCatalogEntry):
            raise DeploymentControlError("entry must be a CapsuleCatalogEntry")
        if not isinstance(self.instance, EngineInstance):
            raise DeploymentControlError("instance must implement EngineInstance")
        identity = self.instance.identity
        descriptor = self.entry.descriptor
        if identity.capsule_id != descriptor.capsule_id:
            raise DeploymentControlError(
                "loaded engine identity differs from the Catalog Capsule"
            )
        if identity.plan_hash != descriptor.plan_hash:
            raise DeploymentControlError(
                "loaded engine plan differs from the Catalog Capsule"
            )
        if (
            not isinstance(self.deployment_generation, str)
            or not self.deployment_generation.strip()
        ):
            raise DeploymentControlError(
                "deployment_generation must be a non-empty string"
            )

    @property
    def resident_identity(self) -> DeploymentResidentIdentity:
        return DeploymentResidentIdentity(
            self.entry.descriptor.capsule_id,
            self.deployment_generation,
        )


@dataclass(frozen=True)
class DeploymentReconciliation:
    """Result of making one alias resident at one Catalog revision."""

    catalog_revision: int
    alias: str
    bindings: tuple[DeploymentBinding, ...]
    unloaded_capsule_ids: tuple[str, ...]
    pending_reclamation_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.catalog_revision, bool)
            or not isinstance(self.catalog_revision, int)
            or self.catalog_revision < 0
        ):
            raise DeploymentControlError("catalog_revision must be an integer >= 0")
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if not isinstance(self.bindings, tuple) or any(
            not isinstance(binding, DeploymentBinding) for binding in self.bindings
        ):
            raise DeploymentControlError("bindings must be DeploymentBindings")
        if any(
            binding.catalog_revision != self.catalog_revision
            or binding.alias != self.alias
            for binding in self.bindings
        ):
            raise DeploymentControlError(
                "bindings must belong to the reconciled alias and revision"
            )
        unloaded = self.unloaded_capsule_ids
        if (
            not isinstance(unloaded, tuple)
            or any(
                not isinstance(value, str) or not value.strip() for value in unloaded
            )
            or unloaded != tuple(sorted(set(unloaded)))
        ):
            raise DeploymentControlError(
                "unloaded_capsule_ids must be sorted, unique Capsule ids"
            )
        desired = {binding.entry.descriptor.capsule_id for binding in self.bindings}
        if desired.intersection(unloaded):
            raise DeploymentControlError(
                "a reconciled Capsule cannot also be reported as unloaded"
            )
        pending = self.pending_reclamation_ids
        if (
            not isinstance(pending, tuple)
            or any(not isinstance(value, str) or not value.strip() for value in pending)
            or pending != tuple(sorted(set(pending)))
        ):
            raise DeploymentControlError(
                "pending_reclamation_ids must be sorted, unique Capsule ids"
            )
        if desired.intersection(pending) or set(unloaded).intersection(pending):
            raise DeploymentControlError(
                "active, unloaded, and pending Capsules must be disjoint"
            )


@dataclass(frozen=True)
class RevisionReconciliation:
    """Result of atomically publishing every alias in one Catalog revision."""

    catalog_revision: int
    bindings: tuple[DeploymentBinding, ...]
    active_aliases: tuple[str, ...]
    deactivated_aliases: tuple[str, ...]
    unloaded_capsule_ids: tuple[str, ...]
    pending_reclamation_ids: tuple[str, ...] = ()
    unloaded_residents: tuple[DeploymentResidentIdentity, ...] = ()
    pending_reclamation_residents: tuple[DeploymentResidentIdentity, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.catalog_revision, bool)
            or not isinstance(self.catalog_revision, int)
            or self.catalog_revision < 0
        ):
            raise DeploymentControlError("catalog_revision must be an integer >= 0")
        if not isinstance(self.bindings, tuple) or any(
            not isinstance(binding, DeploymentBinding) for binding in self.bindings
        ):
            raise DeploymentControlError("bindings must be DeploymentBindings")
        if any(
            binding.catalog_revision != self.catalog_revision
            for binding in self.bindings
        ):
            raise DeploymentControlError(
                "bindings must belong to the reconciled Catalog revision"
            )
        for name in (
            "active_aliases",
            "deactivated_aliases",
            "unloaded_capsule_ids",
            "pending_reclamation_ids",
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or any(
                    not isinstance(value, str) or not value.strip() for value in values
                )
                or values != tuple(sorted(set(values)))
            ):
                raise DeploymentControlError(
                    f"{name} must contain sorted, unique strings"
                )
        binding_aliases = {binding.alias for binding in self.bindings}
        if binding_aliases != set(self.active_aliases):
            raise DeploymentControlError(
                "bindings must cover every active alias and no inactive alias"
            )
        if set(self.active_aliases).intersection(self.deactivated_aliases):
            raise DeploymentControlError(
                "active and deactivated aliases must be disjoint"
            )
        # Capsule ids may appear in both active and reclamation sets when a
        # different deployment generation of the same immutable Capsule was
        # atomically replaced. Generation identity is carried by bindings and
        # detailed Controller status.
        if set(self.unloaded_capsule_ids).intersection(self.pending_reclamation_ids):
            raise DeploymentControlError(
                "unloaded and pending Capsules must be disjoint"
            )
        for name in ("unloaded_residents", "pending_reclamation_residents"):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or any(
                    not isinstance(value, DeploymentResidentIdentity)
                    for value in values
                )
                or values != tuple(sorted(set(values)))
            ):
                raise DeploymentControlError(
                    f"{name} must contain sorted, unique resident identities"
                )
        if set(self.unloaded_residents).intersection(
            self.pending_reclamation_residents
        ):
            raise DeploymentControlError(
                "unloaded and pending residents must be disjoint"
            )


@dataclass(frozen=True, order=True)
class DeploymentResidentIdentity:
    """Operator identity for one independently owned Capsule generation."""

    capsule_id: str
    deployment_generation: str = DEFAULT_DEPLOYMENT_GENERATION

    def __post_init__(self) -> None:
        if not isinstance(self.capsule_id, str) or not self.capsule_id.strip():
            raise DeploymentControlError("capsule_id must be a non-empty string")
        if (
            not isinstance(self.deployment_generation, str)
            or not self.deployment_generation.strip()
        ):
            raise DeploymentControlError(
                "deployment_generation must be a non-empty string"
            )

    def to_dict(self) -> dict[str, str]:
        return {
            "capsule_id": self.capsule_id,
            "deployment_generation": self.deployment_generation,
        }


@dataclass(frozen=True)
class ReclamationOutcome:
    """One explicit stale-Capsule cleanup attempt."""

    unloaded_capsule_ids: tuple[str, ...]
    pending_capsule_ids: tuple[str, ...]
    failed_capsule_ids: tuple[str, ...]
    unloaded_residents: tuple[DeploymentResidentIdentity, ...] = ()
    pending_residents: tuple[DeploymentResidentIdentity, ...] = ()
    failed_residents: tuple[DeploymentResidentIdentity, ...] = ()

    def __post_init__(self) -> None:
        for name in (
            "unloaded_capsule_ids",
            "pending_capsule_ids",
            "failed_capsule_ids",
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or any(
                    not isinstance(value, str) or not value.strip() for value in values
                )
                or values != tuple(sorted(set(values)))
            ):
                raise DeploymentControlError(
                    f"{name} must contain sorted, unique Capsule ids"
                )
        if set(self.unloaded_capsule_ids).intersection(self.pending_capsule_ids):
            raise DeploymentControlError(
                "unloaded and pending Capsules must be disjoint"
            )
        if not set(self.failed_capsule_ids).issubset(self.pending_capsule_ids):
            raise DeploymentControlError(
                "failed Capsules must remain pending for retry"
            )
        for name in (
            "unloaded_residents",
            "pending_residents",
            "failed_residents",
        ):
            values = getattr(self, name)
            if (
                not isinstance(values, tuple)
                or any(
                    not isinstance(value, DeploymentResidentIdentity)
                    for value in values
                )
                or values != tuple(sorted(set(values)))
            ):
                raise DeploymentControlError(
                    f"{name} must contain sorted, unique resident identities"
                )
        if set(self.unloaded_residents).intersection(self.pending_residents):
            raise DeploymentControlError(
                "unloaded and pending residents must be disjoint"
            )
        if not set(self.failed_residents).issubset(self.pending_residents):
            raise DeploymentControlError(
                "failed residents must remain pending for retry"
            )


@dataclass(frozen=True)
class AliasRetirement:
    """Durable Catalog retirement revision plus its Host cleanup outcome."""

    catalog_revision: int
    alias: str
    reclamation: ReclamationOutcome

    def __post_init__(self) -> None:
        if (
            isinstance(self.catalog_revision, bool)
            or not isinstance(self.catalog_revision, int)
            or self.catalog_revision < 1
        ):
            raise DeploymentControlError("catalog_revision must be an integer >= 1")
        if not isinstance(self.alias, str) or not self.alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if not isinstance(self.reclamation, ReclamationOutcome):
            raise DeploymentControlError("reclamation must be a ReclamationOutcome")


class DeploymentReclamationError(DeploymentControlError):
    """One or more stale Capsules remain after a cleanup attempt."""

    def __init__(
        self,
        outcome: ReclamationOutcome,
        *,
        reconciliation: DeploymentReconciliation | None = None,
        revision_reconciliation: RevisionReconciliation | None = None,
    ) -> None:
        if not isinstance(outcome, ReclamationOutcome):
            raise TypeError("outcome must be a ReclamationOutcome")
        if reconciliation is not None and not isinstance(
            reconciliation, DeploymentReconciliation
        ):
            raise TypeError("reconciliation must be a DeploymentReconciliation")
        if revision_reconciliation is not None and not isinstance(
            revision_reconciliation, RevisionReconciliation
        ):
            raise TypeError("revision_reconciliation must be a RevisionReconciliation")
        if reconciliation is not None and revision_reconciliation is not None:
            raise TypeError("only one reconciliation result may be supplied")
        self.outcome = outcome
        self.reconciliation = reconciliation
        self.revision_reconciliation = revision_reconciliation
        failed = ", ".join(outcome.failed_capsule_ids)
        context = (
            "deployment cutover succeeded but stale Capsule reclamation failed"
            if reconciliation is not None or revision_reconciliation is not None
            else "stale Capsule reclamation retry failed"
        )
        super().__init__(f"{context}: {failed}")


class DeploymentRetirementError(DeploymentControlError):
    """Catalog retirement committed, but Runtime reclamation remains pending."""

    def __init__(self, retirement: AliasRetirement) -> None:
        if not isinstance(retirement, AliasRetirement):
            raise TypeError("retirement must be an AliasRetirement")
        self.retirement = retirement
        self.outcome = retirement.reclamation
        failed = ", ".join(retirement.reclamation.failed_capsule_ids)
        super().__init__(
            f"Catalog alias {retirement.alias!r} retired at revision "
            f"{retirement.catalog_revision}, but stale Capsule reclamation failed: "
            f"{failed}"
        )


class DeploymentShutdownError(DeploymentControlError):
    """Routing stopped, but coordinated Runtime Host shutdown is incomplete."""

    def __init__(
        self,
        outcome: ReclamationOutcome,
        *,
        host_close_error_type: str | None = None,
    ) -> None:
        if not isinstance(outcome, ReclamationOutcome):
            raise TypeError("outcome must be a ReclamationOutcome")
        if host_close_error_type is not None and (
            not isinstance(host_close_error_type, str)
            or not host_close_error_type.strip()
        ):
            raise TypeError("host_close_error_type must be a non-empty string")
        if not outcome.failed_capsule_ids and host_close_error_type is None:
            raise ValueError("shutdown error requires reclamation or Host failure")
        self.outcome = outcome
        self.host_close_error_type = host_close_error_type
        if outcome.failed_capsule_ids:
            detail = "stale Capsule reclamation failed: " + ", ".join(
                outcome.failed_capsule_ids
            )
        else:
            detail = f"Runtime Host close failed: {host_close_error_type}"
        super().__init__(
            "deployment routing is stopped but coordinated shutdown is incomplete; "
            + detail
        )


@dataclass(frozen=True)
class RoutedEngine:
    """Request route without retaining the tenant/request routing key."""

    binding: DeploymentBinding
    routing_key_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.binding, DeploymentBinding):
            raise DeploymentControlError("binding must be a DeploymentBinding")
        digest = self.routing_key_sha256
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise DeploymentControlError(
                "routing_key_sha256 must be a lowercase SHA-256"
            )


@dataclass(frozen=True)
class _ActiveRoute:
    """Controller-owned immutable routing view published after preload."""

    route: CatalogRoute
    bindings: tuple[DeploymentBinding, ...]
    policy: DeploymentPolicy

    def resolve(self, routing_key: str) -> DeploymentBinding:
        capsule_id = self.route.resolve(routing_key)
        for binding in self.bindings:
            if binding.entry.descriptor.capsule_id == capsule_id:
                return binding
        raise DeploymentControlError(
            "active route does not contain its selected Capsule binding"
        )


@dataclass(frozen=True)
class ActiveDeploymentStatus:
    """Non-executable operator view of one activated alias."""

    catalog_revision: int
    route: CatalogRoute
    policy: DeploymentPolicy
    deployment_generation: str = DEFAULT_DEPLOYMENT_GENERATION

    def __post_init__(self) -> None:
        if (
            isinstance(self.catalog_revision, bool)
            or not isinstance(self.catalog_revision, int)
            or self.catalog_revision < 0
        ):
            raise DeploymentControlError("catalog_revision must be an integer >= 0")
        if not isinstance(self.route, CatalogRoute):
            raise DeploymentControlError("route must be a CatalogRoute")
        if not isinstance(self.policy, DeploymentPolicy):
            raise DeploymentControlError("policy must be a DeploymentPolicy")
        if (
            not isinstance(self.deployment_generation, str)
            or not self.deployment_generation.strip()
        ):
            raise DeploymentControlError(
                "deployment_generation must be a non-empty string"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "catalog_revision": self.catalog_revision,
            "route": self.route.to_dict(),
            "policy": self.policy.to_dict(),
            "deployment_generation": self.deployment_generation,
        }


@dataclass(frozen=True)
class PendingReclamationStatus:
    """Sanitized retry state for one stale resident Capsule."""

    capsule_id: str
    drain_timeout_ms: int
    attempts: int
    last_error_type: str | None
    deployment_generation: str = DEFAULT_DEPLOYMENT_GENERATION

    def __post_init__(self) -> None:
        if not isinstance(self.capsule_id, str) or not self.capsule_id.strip():
            raise DeploymentControlError("capsule_id must be a non-empty string")
        for name in ("drain_timeout_ms", "attempts"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DeploymentControlError(f"{name} must be an integer >= 0")
        if self.last_error_type is not None and (
            not isinstance(self.last_error_type, str)
            or not self.last_error_type.strip()
        ):
            raise DeploymentControlError(
                "last_error_type must be None or a non-empty string"
            )
        if (
            not isinstance(self.deployment_generation, str)
            or not self.deployment_generation.strip()
        ):
            raise DeploymentControlError(
                "deployment_generation must be a non-empty string"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "capsule_id": self.capsule_id,
            "drain_timeout_ms": self.drain_timeout_ms,
            "attempts": self.attempts,
            "last_error_type": self.last_error_type,
            "deployment_generation": self.deployment_generation,
        }


@dataclass(frozen=True)
class DeploymentControlSnapshot:
    """Deterministic non-executable controller state for operations."""

    mode: DeploymentMode
    lifecycle: DeploymentControllerLifecycle
    active_deployments: tuple[ActiveDeploymentStatus, ...]
    deactivated_aliases: tuple[str, ...]
    loaded_capsule_ids: tuple[str, ...]
    pending_reclamations: tuple[PendingReclamationStatus, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.mode, DeploymentMode):
            raise DeploymentControlError("mode must be a DeploymentMode")
        if not isinstance(self.lifecycle, DeploymentControllerLifecycle):
            raise DeploymentControlError(
                "lifecycle must be a DeploymentControllerLifecycle"
            )
        if not isinstance(self.active_deployments, tuple) or any(
            not isinstance(item, ActiveDeploymentStatus)
            for item in self.active_deployments
        ):
            raise DeploymentControlError(
                "active_deployments must contain ActiveDeploymentStatus values"
            )
        aliases = tuple(item.route.alias for item in self.active_deployments)
        if aliases != tuple(sorted(set(aliases))):
            raise DeploymentControlError(
                "active_deployments must be sorted and unique by alias"
            )
        deactivated = self.deactivated_aliases
        if (
            not isinstance(deactivated, tuple)
            or any(
                not isinstance(alias, str) or not alias.strip() for alias in deactivated
            )
            or deactivated != tuple(sorted(set(deactivated)))
            or set(aliases).intersection(deactivated)
        ):
            raise DeploymentControlError(
                "deactivated_aliases must be sorted, unique, and inactive"
            )
        loaded = self.loaded_capsule_ids
        if (
            not isinstance(loaded, tuple)
            or any(not isinstance(value, str) or not value.strip() for value in loaded)
            or loaded != tuple(sorted(set(loaded)))
        ):
            raise DeploymentControlError("loaded_capsule_ids must be sorted and unique")
        if not isinstance(self.pending_reclamations, tuple) or any(
            not isinstance(item, PendingReclamationStatus)
            for item in self.pending_reclamations
        ):
            raise DeploymentControlError(
                "pending_reclamations must contain PendingReclamationStatus values"
            )
        pending_keys = tuple(
            (item.capsule_id, item.deployment_generation)
            for item in self.pending_reclamations
        )
        if pending_keys != tuple(sorted(set(pending_keys))):
            raise DeploymentControlError(
                "pending_reclamations must be sorted and unique by resident"
            )
        if not {key[0] for key in pending_keys}.issubset(loaded):
            raise DeploymentControlError(
                "pending reclamation Capsules must remain loaded"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode.value,
            "lifecycle": self.lifecycle.value,
            "active_deployments": [
                deployment.to_dict() for deployment in self.active_deployments
            ],
            "deactivated_aliases": list(self.deactivated_aliases),
            "loaded_capsule_ids": list(self.loaded_capsule_ids),
            "pending_reclamations": [
                reclamation.to_dict() for reclamation in self.pending_reclamations
            ],
        }


@dataclass
class _PendingReclamation:
    drain_timeout_ms: int
    attempts: int = 0
    last_error_type: str | None = None


@dataclass(frozen=True)
class _Resident:
    policy: DeploymentPolicy
    instance: EngineInstance
    generation: str


class CatalogDeploymentController:
    """Join Catalog rollout state to artifact resolution and Runtime Host load.

    Loads are de-duplicated per Capsule.  A Capsule that is already resident
    cannot silently acquire a different mutable DeploymentPolicy; operators
    must explicitly drain/unload it before changing that policy.
    """

    def __init__(
        self,
        *,
        catalog: CapsuleCatalog,
        host: RuntimeHost,
        resolver: CapsuleArtifactResolver,
        mode: DeploymentMode = DeploymentMode.PRODUCTION,
    ) -> None:
        if not isinstance(catalog, CapsuleCatalog):
            raise TypeError("catalog must be a CapsuleCatalog")
        if not isinstance(host, RuntimeHost):
            raise TypeError("host must implement RuntimeHost")
        if not isinstance(resolver, CapsuleArtifactResolver):
            raise TypeError("resolver must implement CapsuleArtifactResolver")
        if not isinstance(mode, DeploymentMode):
            raise TypeError("mode must be a DeploymentMode")
        self._catalog = catalog
        self._host = host
        self._resolver = resolver
        self._mode = mode
        self._lifecycle = DeploymentControllerLifecycle.OPEN
        self._condition = threading.Condition(threading.RLock())
        self._deployment_lock = threading.RLock()
        self._loading: set[tuple[str, str]] = set()
        self._loaded: dict[str, _Resident] = {}
        self._staged_generations: dict[tuple[str, str], _Resident] = {}
        self._retired_generations: dict[tuple[str, str], _Resident] = {}
        self._active_aliases: dict[str, frozenset[str]] = {}
        self._active_routes: dict[str, _ActiveRoute] = {}
        self._deactivated_aliases: set[str] = set()
        self._pending_reclamation: dict[str, _PendingReclamation] = {}
        self._pending_generation_reclamation: dict[
            tuple[str, str], _PendingReclamation
        ] = {}

    @property
    def mode(self) -> DeploymentMode:
        return self._mode

    def activate(
        self,
        alias: str,
        policy: DeploymentPolicy,
    ) -> tuple[DeploymentBinding, ...]:
        """Reconcile every stable/canary Capsule in one immutable snapshot."""
        return self.reconcile(alias, policy).bindings

    def deactivate(self, alias: str) -> ReclamationOutcome:
        """Stop routing one alias and reclaim residents no other alias uses."""
        if not isinstance(alias, str) or not alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        with self._deployment_lock:
            self._require_open()
            with self._condition:
                active = self._active_routes.pop(alias, None)
                previous = self._active_aliases.pop(alias, frozenset())
                self._deactivated_aliases.add(alias)
                protected = frozenset().union(*self._active_aliases.values())
                if active is not None:
                    for capsule_id in previous - protected:
                        self._pending_reclamation.setdefault(
                            capsule_id,
                            _PendingReclamation(active.policy.drain_timeout_ms),
                        )
            outcome = self._reclaim_pending()
            if outcome.failed_capsule_ids:
                raise DeploymentReclamationError(outcome)
            return outcome

    def retire(
        self,
        alias: str,
        *,
        expected_catalog_revision: int,
    ) -> AliasRetirement:
        """Durably unbind an alias by CAS, then deactivate its Runtime route."""
        if not isinstance(alias, str) or not alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if (
            isinstance(expected_catalog_revision, bool)
            or not isinstance(expected_catalog_revision, int)
            or expected_catalog_revision < 0
        ):
            raise DeploymentControlError(
                "expected_catalog_revision must be an integer >= 0"
            )
        with self._deployment_lock:
            self._require_open()
            transaction = self._catalog.transaction()
            if transaction.base_revision != expected_catalog_revision:
                raise CatalogConflictError("Catalog revision changed")
            retired = transaction.unbind(alias).commit()
            try:
                reclamation = self.deactivate(alias)
            except DeploymentReclamationError as exc:
                retirement = AliasRetirement(
                    catalog_revision=retired.revision,
                    alias=alias,
                    reclamation=exc.outcome,
                )
                raise DeploymentRetirementError(retirement) from exc
            return AliasRetirement(
                catalog_revision=retired.revision,
                alias=alias,
                reclamation=reclamation,
            )

    def reconcile(
        self,
        alias: str,
        policy: DeploymentPolicy,
    ) -> DeploymentReconciliation:
        """Preload the selected route, then drain Capsules made stale by it.

        The previous alias deployment remains active if resolution or loading of
        any desired Capsule fails.  A Capsule shared by another activated alias
        is never reclaimed by this alias.
        """
        self._require_policy(policy)
        with self._deployment_lock:
            self._require_open()
            snapshot = self._catalog.snapshot()
            route = snapshot.route(alias)
            selected = [(DeploymentRole.STABLE, route.stable_capsule_id)]
            if route.canary_capsule_id is not None:
                selected.append((DeploymentRole.CANARY, route.canary_capsule_id))

            # The order is the availability contract: every new resident is
            # admitted before any Capsule from the previous route is drained.
            bindings = tuple(
                self._binding(snapshot, alias, role, capsule_id, policy)
                for role, capsule_id in selected
            )
            desired = frozenset(
                binding.entry.descriptor.capsule_id for binding in bindings
            )
            active = _ActiveRoute(route=route, bindings=bindings, policy=policy)
            with self._condition:
                previous = self._active_aliases.get(alias, frozenset())
                # This is the atomic request cutover. Catalog publication alone
                # cannot change routing before every desired Capsule is loaded.
                self._active_aliases[alias] = desired
                self._active_routes[alias] = active
                self._deactivated_aliases.discard(alias)
                for capsule_id in desired:
                    self._pending_reclamation.pop(capsule_id, None)
                protected = frozenset().union(*self._active_aliases.values())
                for capsule_id in previous - desired - protected:
                    resident = self._loaded.get(capsule_id)
                    drain_timeout_ms = (
                        resident.policy.drain_timeout_ms
                        if resident is not None
                        else policy.drain_timeout_ms
                    )
                    self._pending_reclamation.setdefault(
                        capsule_id,
                        _PendingReclamation(drain_timeout_ms),
                    )

            reclamation = self._reclaim_pending()
            result = DeploymentReconciliation(
                catalog_revision=snapshot.revision,
                alias=alias,
                bindings=bindings,
                unloaded_capsule_ids=reclamation.unloaded_capsule_ids,
                pending_reclamation_ids=reclamation.pending_capsule_ids,
            )
            if reclamation.failed_capsule_ids:
                raise DeploymentReclamationError(
                    reclamation,
                    reconciliation=result,
                )
            return result

    def reconcile_revision(
        self,
        policies: Mapping[str, DeploymentPolicy],
        *,
        expected_catalog_revision: int | None = None,
        pre_publish_check: Callable[[], None] | None = None,
    ) -> RevisionReconciliation:
        """Preload and atomically publish every route in one Catalog snapshot."""
        if not isinstance(policies, Mapping):
            raise TypeError("policies must be a mapping")
        if any(not isinstance(alias, str) or not alias.strip() for alias in policies):
            raise DeploymentControlError("policy aliases must be non-empty strings")
        if any(
            not isinstance(policy, DeploymentPolicy) for policy in policies.values()
        ):
            raise TypeError("policy values must be DeploymentPolicy instances")
        if expected_catalog_revision is not None and (
            isinstance(expected_catalog_revision, bool)
            or not isinstance(expected_catalog_revision, int)
            or expected_catalog_revision < 0
        ):
            raise DeploymentControlError(
                "expected_catalog_revision must be None or an integer >= 0"
            )
        if pre_publish_check is not None and not callable(pre_publish_check):
            raise TypeError("pre_publish_check must be callable or None")

        with self._deployment_lock:
            self._require_open()
            snapshot = self._catalog.snapshot()
            if (
                expected_catalog_revision is not None
                and snapshot.revision != expected_catalog_revision
            ):
                raise CatalogConflictError("Catalog revision changed")
            aliases = tuple(route.alias for route in snapshot.routes)
            if tuple(sorted(policies)) != aliases:
                raise DeploymentControlError(
                    "policies must cover exactly every alias in the Catalog revision"
                )

            desired_policies: dict[str, DeploymentPolicy] = {}
            for route in snapshot.routes:
                policy = policies[route.alias]
                for capsule_id in (
                    route.stable_capsule_id,
                    route.canary_capsule_id,
                ):
                    if capsule_id is None:
                        continue
                    if (
                        capsule_id in desired_policies
                        and desired_policies[capsule_id] != policy
                    ):
                        raise DeploymentControlError(
                            "aliases selecting the same Capsule must use the same "
                            "DeploymentPolicy"
                        )
                    desired_policies[capsule_id] = policy

            # A resident policy is part of the runtime instance contract and
            # cannot be mutated silently. Stop only affected routes, drain with
            # the old resident policy, and then admit a fresh instance below.
            # This is an explicit operator-policy rebind without a process
            # restart; a failure leaves affected aliases deactivated.
            if self._catalog.snapshot().revision != snapshot.revision:
                raise CatalogConflictError("Catalog revision changed")
            if not isinstance(self._host, GenerationRuntimeHost):
                self._rebind_resident_policies(desired_policies)

            prepared: dict[str, _ActiveRoute] = {}
            all_bindings: list[DeploymentBinding] = []
            # Phase one performs all target resolution/admission. No routing
            # view changes unless every alias reaches a resident binding.
            for route in snapshot.routes:
                selected = [(DeploymentRole.STABLE, route.stable_capsule_id)]
                if route.canary_capsule_id is not None:
                    selected.append((DeploymentRole.CANARY, route.canary_capsule_id))
                policy = policies[route.alias]
                bindings = tuple(
                    self._binding(
                        snapshot,
                        route.alias,
                        role,
                        capsule_id,
                        policy,
                        allow_parallel_policy=True,
                    )
                    for role, capsule_id in selected
                )
                prepared[route.alias] = _ActiveRoute(
                    route=route,
                    bindings=bindings,
                    policy=policy,
                )
                all_bindings.extend(bindings)

            # Catalog intent may advance while artifact resolution or Host load
            # is in flight. Never publish a now-stale snapshot; warm residents
            # remain controller-owned and the next revision attempt reuses or
            # reclaims them.
            if self._catalog.snapshot().revision != snapshot.revision:
                raise CatalogConflictError("Catalog revision changed")

            # A separate operator authority may advance while artifacts are
            # admitted and loaded. Check its revision at the last safe point
            # before publishing the complete routing view.
            if pre_publish_check is not None:
                pre_publish_check()

            with self._condition:
                self._promote_staged_generations(desired_policies)
                previous_aliases = set(self._active_routes)
                desired_aliases = set(prepared)
                removed_aliases = tuple(sorted(previous_aliases - desired_aliases))
                desired_by_alias = {
                    alias: frozenset(
                        binding.entry.descriptor.capsule_id
                        for binding in active.bindings
                    )
                    for alias, active in prepared.items()
                }
                desired_capsules = frozenset().union(*desired_by_alias.values())

                # Phase two is one condition-lock publication point for the
                # complete Catalog revision.
                self._active_routes = dict(prepared)
                self._active_aliases = desired_by_alias
                self._deactivated_aliases.update(removed_aliases)
                self._deactivated_aliases.difference_update(desired_aliases)
                for capsule_id in desired_capsules:
                    self._pending_reclamation.pop(capsule_id, None)
                for capsule_id in set(self._loaded) - desired_capsules:
                    resident_policy = self._loaded[capsule_id].policy
                    self._pending_reclamation.setdefault(
                        capsule_id,
                        _PendingReclamation(resident_policy.drain_timeout_ms),
                    )

            reclamation = self._reclaim_pending()
            result = RevisionReconciliation(
                catalog_revision=snapshot.revision,
                bindings=tuple(all_bindings),
                active_aliases=aliases,
                deactivated_aliases=removed_aliases,
                unloaded_capsule_ids=reclamation.unloaded_capsule_ids,
                pending_reclamation_ids=reclamation.pending_capsule_ids,
                unloaded_residents=reclamation.unloaded_residents,
                pending_reclamation_residents=reclamation.pending_residents,
            )
            if reclamation.failed_capsule_ids:
                raise DeploymentReclamationError(
                    reclamation,
                    revision_reconciliation=result,
                )
            return result

    def catalog_snapshot(self) -> CatalogSnapshot:
        """Observe Catalog intent without resolving artifacts or changing Runtime."""
        return self._catalog.snapshot()

    def retry_reclamation(self) -> ReclamationOutcome:
        """Retry stale cleanup without resolving or changing Catalog routes."""
        with self._deployment_lock:
            outcome = self._reclaim_pending()
            if outcome.failed_capsule_ids:
                raise DeploymentReclamationError(outcome)
            return outcome

    def shutdown(self) -> ReclamationOutcome:
        """Stop all routing, gracefully unload residents, then close the Host."""
        with self._deployment_lock:
            with self._condition:
                if self._lifecycle is DeploymentControllerLifecycle.CLOSED:
                    return ReclamationOutcome((), (), ())
                if self._lifecycle is DeploymentControllerLifecycle.OPEN:
                    self._lifecycle = DeploymentControllerLifecycle.SHUTTING_DOWN
                    for alias in sorted(self._active_routes):
                        self._deactivated_aliases.add(alias)
                    for capsule_id, resident in self._loaded.items():
                        self._pending_reclamation.setdefault(
                            capsule_id,
                            _PendingReclamation(resident.policy.drain_timeout_ms),
                        )
                    for key, resident in {
                        **self._staged_generations,
                        **self._retired_generations,
                    }.items():
                        self._pending_generation_reclamation.setdefault(
                            key,
                            _PendingReclamation(resident.policy.drain_timeout_ms),
                        )
                    self._active_routes.clear()
                    self._active_aliases.clear()

            outcome = self._reclaim_pending()
            if outcome.failed_capsule_ids:
                raise DeploymentShutdownError(outcome)
            try:
                self._host.close()
            except Exception as exc:
                raise DeploymentShutdownError(
                    outcome,
                    host_close_error_type=type(exc).__name__,
                ) from exc
            with self._condition:
                self._lifecycle = DeploymentControllerLifecycle.CLOSED
            return outcome

    def route(
        self,
        alias: str,
        routing_key: str,
        policy: DeploymentPolicy,
    ) -> RoutedEngine:
        """Route against the last successfully activated Catalog revision."""
        self._require_policy(policy)
        with self._condition:
            if self._lifecycle is not DeploymentControllerLifecycle.OPEN:
                raise DeploymentControlError(
                    "deployment controller is " + self._lifecycle.value
                )
            if alias in self._deactivated_aliases:
                raise DeploymentControlError(
                    "alias is deactivated; explicitly activate it before routing"
                )
            active = self._active_routes.get(alias)
        if active is None:
            self.reconcile(alias, policy)
            with self._condition:
                active = self._active_routes[alias]
        if active.policy != policy:
            raise DeploymentControlError(
                "active alias DeploymentPolicy differs; reconcile the alias "
                "before routing with a new policy"
            )
        binding = active.resolve(routing_key)
        routing_hash = hashlib.sha256(f"{alias}\0{routing_key}".encode()).hexdigest()
        return RoutedEngine(binding=binding, routing_key_sha256=routing_hash)

    def route_active(self, alias: str, routing_key: str) -> RoutedEngine:
        """Resolve only the already-published data-plane routing view.

        Request handling must never reconcile Catalog or accept mutable policy
        from a protocol adapter. The Supervisor owns publication; this method is
        therefore a read-only fail-closed boundary for request gateways.
        """
        if not isinstance(alias, str) or not alias.strip():
            raise DeploymentControlError("alias must be a non-empty string")
        if not isinstance(routing_key, str) or not routing_key:
            raise DeploymentControlError("routing_key must be a non-empty string")
        with self._condition:
            if self._lifecycle is not DeploymentControllerLifecycle.OPEN:
                raise DeploymentControlError(
                    "deployment controller is " + self._lifecycle.value
                )
            if alias in self._deactivated_aliases:
                raise DeploymentControlError("alias is deactivated")
            active = self._active_routes.get(alias)
            if active is None:
                raise DeploymentControlError(
                    "alias has no published deployment; wait for Supervisor convergence"
                )
            binding = active.resolve(routing_key)
        routing_hash = hashlib.sha256(f"{alias}\0{routing_key}".encode()).hexdigest()
        return RoutedEngine(binding=binding, routing_key_sha256=routing_hash)

    def loaded_capsule_ids(self) -> tuple[str, ...]:
        with self._condition:
            return tuple(
                sorted(
                    set(self._loaded)
                    | {key[0] for key in self._staged_generations}
                    | {key[0] for key in self._retired_generations}
                )
            )

    def active_aliases(self) -> tuple[str, ...]:
        """Return the sanitized aliases in the published routing view."""
        with self._condition:
            if self._lifecycle is not DeploymentControllerLifecycle.OPEN:
                return ()
            return tuple(sorted(self._active_routes))

    def deployment_status(self) -> DeploymentControlSnapshot:
        """Return a deterministic snapshot without target execution or secrets."""
        with self._condition:
            active = tuple(
                ActiveDeploymentStatus(
                    catalog_revision=value.bindings[0].catalog_revision,
                    route=value.route,
                    policy=value.policy,
                    deployment_generation=value.bindings[0].deployment_generation,
                )
                for _alias, value in sorted(self._active_routes.items())
            )
            pending = tuple(
                PendingReclamationStatus(
                    capsule_id=capsule_id,
                    drain_timeout_ms=value.drain_timeout_ms,
                    attempts=value.attempts,
                    last_error_type=value.last_error_type,
                    deployment_generation=self._loaded[capsule_id].generation,
                )
                for capsule_id, value in sorted(self._pending_reclamation.items())
            )
            pending += tuple(
                PendingReclamationStatus(
                    capsule_id=capsule_id,
                    drain_timeout_ms=value.drain_timeout_ms,
                    attempts=value.attempts,
                    last_error_type=value.last_error_type,
                    deployment_generation=generation,
                )
                for (capsule_id, generation), value in sorted(
                    self._pending_generation_reclamation.items()
                )
            )
            return DeploymentControlSnapshot(
                mode=self._mode,
                lifecycle=self._lifecycle,
                active_deployments=active,
                deactivated_aliases=tuple(sorted(self._deactivated_aliases)),
                loaded_capsule_ids=tuple(
                    sorted(
                        set(self._loaded)
                        | {key[0] for key in self._staged_generations}
                        | {key[0] for key in self._retired_generations}
                    )
                ),
                pending_reclamations=tuple(
                    sorted(
                        pending,
                        key=lambda item: (
                            item.capsule_id,
                            item.deployment_generation,
                        ),
                    )
                ),
            )

    def prometheus_metrics(self) -> str:
        """Expose generation ownership and reclamation without target details."""
        with self._condition:
            active = {
                binding.resident_identity
                for route in self._active_routes.values()
                for binding in route.bindings
            }
            residents: dict[DeploymentResidentIdentity, str] = {
                DeploymentResidentIdentity(capsule_id, resident.generation): (
                    "active"
                    if DeploymentResidentIdentity(
                        capsule_id, resident.generation
                    ) in active
                    else "staged"
                )
                for capsule_id, resident in self._loaded.items()
            }
            residents.update(
                {
                    DeploymentResidentIdentity(capsule_id, generation): "staged"
                    for capsule_id, generation in self._staged_generations
                }
            )
            residents.update(
                {
                    DeploymentResidentIdentity(capsule_id, generation): "retired"
                    for capsule_id, generation in self._retired_generations
                }
            )
            pending = {
                DeploymentResidentIdentity(
                    capsule_id,
                    self._loaded[capsule_id].generation,
                ): value
                for capsule_id, value in self._pending_reclamation.items()
            }
            pending.update(
                {
                    DeploymentResidentIdentity(capsule_id, generation): value
                    for (capsule_id, generation), value in (
                        self._pending_generation_reclamation.items()
                    )
                }
            )

        lines = [
            "# TYPE enginetailor_deployment_resident_state gauge",
        ]
        for identity, state in sorted(residents.items()):
            labels = self._resident_metric_labels(identity, state=state)
            lines.append(f"enginetailor_deployment_resident_state{{{labels}}} 1")
        lines.extend(
            (
                "# TYPE enginetailor_deployment_reclamation_pending gauge",
                "# TYPE enginetailor_deployment_reclamation_attempts gauge",
                "# TYPE enginetailor_deployment_reclamation_failed gauge",
            )
        )
        for identity, reclamation in sorted(pending.items()):
            error_type = reclamation.last_error_type or "none"
            labels = self._resident_metric_labels(
                identity,
                error_type=error_type,
            )
            lines.extend(
                (
                    f"enginetailor_deployment_reclamation_pending{{{labels}}} 1",
                    (
                        "enginetailor_deployment_reclamation_attempts"
                        f"{{{labels}}} {reclamation.attempts}"
                    ),
                    (
                        "enginetailor_deployment_reclamation_failed"
                        f"{{{labels}}} {int(reclamation.last_error_type is not None)}"
                    ),
                )
            )
        return "\n".join(lines) + "\n"

    @classmethod
    def _resident_metric_labels(
        cls,
        identity: DeploymentResidentIdentity,
        **labels: str,
    ) -> str:
        values = {
            "capsule_id": identity.capsule_id,
            "generation": identity.deployment_generation,
            **labels,
        }
        return ",".join(
            f'{name}="{cls._escape_metric_label(value)}"'
            for name, value in sorted(values.items())
        )

    @staticmethod
    def _escape_metric_label(value: str) -> str:
        return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    @staticmethod
    def _require_policy(policy: DeploymentPolicy) -> None:
        if not isinstance(policy, DeploymentPolicy):
            raise TypeError("policy must be a DeploymentPolicy")

    def _policy_generation(self, policy: DeploymentPolicy) -> str:
        if not isinstance(self._host, GenerationRuntimeHost):
            return DEFAULT_DEPLOYMENT_GENERATION
        raw = json.dumps(
            policy.to_dict(), sort_keys=True, separators=(",", ":")
        ).encode()
        return "policy-" + hashlib.sha256(raw).hexdigest()

    def _require_open(self) -> None:
        with self._condition:
            if self._lifecycle is not DeploymentControllerLifecycle.OPEN:
                raise DeploymentControlError(
                    "deployment controller is " + self._lifecycle.value
                )

    def _binding(
        self,
        snapshot: CatalogSnapshot,
        alias: str,
        role: DeploymentRole,
        capsule_id: str,
        policy: DeploymentPolicy,
        *,
        allow_parallel_policy: bool = False,
    ) -> DeploymentBinding:
        entry = snapshot.entry(capsule_id)
        self._require_lifecycle(entry, role)
        resident = self._ensure_loaded(
            entry,
            policy,
            allow_parallel_policy=allow_parallel_policy,
        )
        return DeploymentBinding(
            catalog_revision=snapshot.revision,
            alias=alias,
            role=role,
            entry=entry,
            instance=resident.instance,
            deployment_generation=resident.generation,
        )

    def _rebind_resident_policies(
        self,
        desired: Mapping[str, DeploymentPolicy],
    ) -> ReclamationOutcome:
        """Deactivate, drain, and unload residents whose operator policy changed."""
        with self._condition:
            changed = {
                capsule_id
                for capsule_id, resident in self._loaded.items()
                if capsule_id in desired and resident.policy != desired[capsule_id]
            }
            if not changed:
                return ReclamationOutcome((), (), ())

            affected_aliases = {
                alias
                for alias, active in self._active_routes.items()
                if any(
                    binding.entry.descriptor.capsule_id in changed
                    for binding in active.bindings
                )
            }
            for alias in affected_aliases:
                self._active_routes.pop(alias, None)
                self._active_aliases.pop(alias, None)
                self._deactivated_aliases.add(alias)

            protected = frozenset().union(*self._active_aliases.values())
            unexpectedly_protected = changed & protected
            if unexpectedly_protected:
                raise DeploymentControlError(
                    "policy rebind Capsule remains protected by an active alias"
                )
            for capsule_id in changed:
                resident_policy = self._loaded[capsule_id].policy
                self._pending_reclamation.setdefault(
                    capsule_id,
                    _PendingReclamation(resident_policy.drain_timeout_ms),
                )

        outcome = self._reclaim_pending()
        if outcome.failed_capsule_ids:
            raise DeploymentReclamationError(outcome)
        return outcome

    def _promote_staged_generations(
        self,
        desired: Mapping[str, DeploymentPolicy],
    ) -> None:
        """Promote prepared generations and retire prior residents atomically."""
        if not isinstance(self._host, GenerationRuntimeHost):
            return
        for capsule_id, policy in desired.items():
            generation = self._policy_generation(policy)
            key = (capsule_id, generation)
            staged = self._staged_generations.pop(key, None)
            if staged is None:
                continue
            previous = self._loaded.get(capsule_id)
            self._loaded[capsule_id] = staged
            if previous is not None and previous.generation != generation:
                previous_key = (capsule_id, previous.generation)
                self._retired_generations[previous_key] = previous
                self._pending_generation_reclamation.setdefault(
                    previous_key,
                    _PendingReclamation(previous.policy.drain_timeout_ms),
                )

        # Warm generations left by a failed/racing attempt are not routable.
        # Retire them only after the new routing generation is selected.
        desired_keys = {
            (capsule_id, self._policy_generation(policy))
            for capsule_id, policy in desired.items()
        }
        for key, resident in tuple(self._staged_generations.items()):
            if key in desired_keys:
                continue
            self._staged_generations.pop(key)
            self._retired_generations[key] = resident
            self._pending_generation_reclamation.setdefault(
                key,
                _PendingReclamation(resident.policy.drain_timeout_ms),
            )

    def _require_lifecycle(
        self,
        entry: CapsuleCatalogEntry,
        role: DeploymentRole,
    ) -> None:
        status = entry.status
        if role is DeploymentRole.CANARY:
            allowed = {
                CapsuleStatus.QUALIFIED,
                CapsuleStatus.STAGING,
                CapsuleStatus.PRODUCTION,
            }
        elif self._mode is DeploymentMode.PRODUCTION:
            allowed = {CapsuleStatus.PRODUCTION}
        else:
            allowed = {CapsuleStatus.STAGING, CapsuleStatus.PRODUCTION}
        if status not in allowed:
            allowed_text = ", ".join(sorted(item.value for item in allowed))
            raise DeploymentControlError(
                f"{role.value} Capsule status {status.value!r} is not admitted "
                f"in {self._mode.value} mode; expected one of: {allowed_text}"
            )

    def _ensure_loaded(
        self,
        entry: CapsuleCatalogEntry,
        policy: DeploymentPolicy,
        *,
        allow_parallel_policy: bool = False,
    ) -> _Resident:
        capsule_id = entry.descriptor.capsule_id
        generation = self._policy_generation(policy)
        resident_key = (capsule_id, generation)
        while True:
            with self._condition:
                if (
                    capsule_id in self._pending_reclamation
                    or resident_key in self._pending_generation_reclamation
                ):
                    raise DeploymentControlError(
                        "Capsule is pending reclamation and may be draining; "
                        "retry reclamation before reactivation"
                    )
                resident = self._loaded.get(capsule_id)
                if resident is not None:
                    if resident.policy != policy:
                        if allow_parallel_policy and isinstance(
                            self._host, GenerationRuntimeHost
                        ):
                            staged = self._staged_generations.get(resident_key)
                            if staged is not None:
                                return staged
                        else:
                            raise DeploymentControlError(
                                "resident Capsule DeploymentPolicy differs; "
                                "drain and unload before rebinding policy"
                            )
                    else:
                        return resident
                staged = self._staged_generations.get(resident_key)
                if staged is not None:
                    return staged
                if resident_key not in self._loading:
                    self._loading.add(resident_key)
                    break
                self._condition.wait()

        instance: EngineInstance | None = None
        try:
            load_spec = self._resolver.resolve(entry)
            if not isinstance(load_spec, CapsuleLoadSpec):
                raise DeploymentControlError(
                    "artifact resolver must return a CapsuleLoadSpec"
                )
            if load_spec.descriptor != entry.descriptor:
                raise DeploymentControlError(
                    "artifact resolver returned a different Capsule descriptor"
                )
            if isinstance(self._host, GenerationRuntimeHost):
                instance = self._host.load_generation(load_spec, policy, generation)
            else:
                instance = self._host.load(load_spec, policy)
            if not isinstance(instance, EngineInstance):
                raise DeploymentControlError(
                    "Runtime Host returned an invalid EngineInstance"
                )
            identity = instance.identity
            if (
                identity.capsule_id != entry.descriptor.capsule_id
                or identity.plan_hash != entry.descriptor.plan_hash
            ):
                raise DeploymentControlError(
                    "Runtime Host identity differs from the resolved Capsule"
                )
        except BaseException:
            if instance is not None:
                if isinstance(self._host, GenerationRuntimeHost):
                    self._host.unload_generation(capsule_id, generation)
                else:
                    self._host.unload(capsule_id)
            with self._condition:
                self._loading.discard(resident_key)
                self._condition.notify_all()
            raise

        assert instance is not None
        loaded = _Resident(policy, instance, generation)
        with self._condition:
            current = self._loaded.get(capsule_id)
            if current is None:
                self._loaded[capsule_id] = loaded
            elif current.policy == policy:
                # A concurrent publisher won the same desired resident.
                if isinstance(self._host, GenerationRuntimeHost):
                    self._host.unload_generation(capsule_id, generation)
                else:
                    self._host.unload(capsule_id)
                loaded = current
            elif allow_parallel_policy and isinstance(
                self._host, GenerationRuntimeHost
            ):
                self._staged_generations[resident_key] = loaded
            else:
                # This path should be unreachable under the Controller lock,
                # but it must fail closed if another caller changed ownership.
                if isinstance(self._host, GenerationRuntimeHost):
                    self._host.unload_generation(capsule_id, generation)
                else:
                    self._host.unload(capsule_id)
                self._loading.discard(resident_key)
                self._condition.notify_all()
                raise DeploymentControlError(
                    "resident policy changed while loading a Capsule"
                )
            self._loading.discard(resident_key)
            self._condition.notify_all()
        return loaded

    def _reclaim_pending(self) -> ReclamationOutcome:
        with self._condition:
            protected = frozenset().union(*self._active_aliases.values())
            candidates = tuple(
                capsule_id
                for capsule_id in sorted(self._pending_reclamation)
                if capsule_id not in protected
            )

        unloaded: list[str] = []
        failed: list[str] = []
        unloaded_residents: list[DeploymentResidentIdentity] = []
        failed_residents: list[DeploymentResidentIdentity] = []
        for capsule_id in candidates:
            with self._condition:
                pending = self._pending_reclamation.get(capsule_id)
                if pending is None:
                    continue
                pending.attempts += 1
                timeout_ms = pending.drain_timeout_ms
                resident = self._loaded.get(capsule_id)
                resident_generation = (
                    DEFAULT_DEPLOYMENT_GENERATION
                    if resident is None
                    else resident.generation
                )
            try:
                if resident is None:
                    raise DeploymentControlError(
                        "pending Capsule resident is unavailable"
                    )
                if isinstance(self._host, GenerationRuntimeHost):
                    self._host.unload_generation(
                        capsule_id,
                        resident.generation,
                        timeout_ms=timeout_ms,
                    )
                else:
                    self._host.unload(capsule_id, timeout_ms=timeout_ms)
            except Exception as exc:  # noqa: BLE001 - isolate RuntimeHost adapters
                with self._condition:
                    current = self._pending_reclamation.get(capsule_id)
                    if current is not None:
                        current.last_error_type = type(exc).__name__
                failed.append(capsule_id)
                failed_residents.append(
                    DeploymentResidentIdentity(capsule_id, resident_generation)
                )
            else:
                with self._condition:
                    self._loaded.pop(capsule_id, None)
                    self._pending_reclamation.pop(capsule_id, None)
                unloaded.append(capsule_id)
                unloaded_residents.append(
                    DeploymentResidentIdentity(capsule_id, resident_generation)
                )

        for resident_key in tuple(sorted(self._pending_generation_reclamation)):
            capsule_id, generation = resident_key
            with self._condition:
                pending = self._pending_generation_reclamation.get(resident_key)
                if pending is None:
                    continue
                pending.attempts += 1
                timeout_ms = pending.drain_timeout_ms
            try:
                if not isinstance(self._host, GenerationRuntimeHost):
                    raise DeploymentControlError(
                        "generation reclamation requires GenerationRuntimeHost"
                    )
                self._host.unload_generation(
                    capsule_id,
                    generation,
                    timeout_ms=timeout_ms,
                )
            except Exception as exc:  # noqa: BLE001 - isolate generation Host adapters
                with self._condition:
                    current = self._pending_generation_reclamation.get(resident_key)
                    if current is not None:
                        current.last_error_type = type(exc).__name__
                failed.append(capsule_id)
                failed_residents.append(
                    DeploymentResidentIdentity(capsule_id, generation)
                )
            else:
                with self._condition:
                    self._staged_generations.pop(resident_key, None)
                    self._retired_generations.pop(resident_key, None)
                    self._pending_generation_reclamation.pop(resident_key, None)
                unloaded.append(capsule_id)
                unloaded_residents.append(
                    DeploymentResidentIdentity(capsule_id, generation)
                )

        with self._condition:
            pending_ids = tuple(
                sorted(
                    set(self._pending_reclamation)
                    | {
                        key[0]
                        for key in self._pending_generation_reclamation
                    }
                )
            )
            pending_residents = tuple(
                sorted(
                    [
                        DeploymentResidentIdentity(
                            capsule_id,
                            self._loaded[capsule_id].generation,
                        )
                        for capsule_id in self._pending_reclamation
                    ]
                    + [
                        DeploymentResidentIdentity(capsule_id, generation)
                        for capsule_id, generation in (
                            self._pending_generation_reclamation
                        )
                    ]
                )
            )
            pending_resident_set = set(pending_residents)
        return ReclamationOutcome(
            unloaded_capsule_ids=tuple(
                sorted(set(unloaded) - set(pending_ids))
            ),
            pending_capsule_ids=pending_ids,
            failed_capsule_ids=tuple(sorted(set(failed))),
            unloaded_residents=tuple(
                sorted(set(unloaded_residents) - pending_resident_set)
            ),
            pending_residents=pending_residents,
            failed_residents=tuple(sorted(set(failed_residents))),
        )


__all__ = [
    "ActiveDeploymentStatus",
    "AliasRetirement",
    "CapsuleArtifactResolver",
    "CatalogDeploymentController",
    "DeploymentBinding",
    "DeploymentControlError",
    "DeploymentControlSnapshot",
    "DeploymentControllerLifecycle",
    "DeploymentMode",
    "DeploymentReclamationError",
    "DeploymentReconciliation",
    "DeploymentResidentIdentity",
    "DeploymentRetirementError",
    "DeploymentRole",
    "DeploymentShutdownError",
    "PendingReclamationStatus",
    "ReclamationOutcome",
    "RevisionReconciliation",
    "RoutedEngine",
]
