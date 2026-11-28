"""Immutable Engine Capsule and Catalog contracts."""

from importlib import import_module

from .capsule import (
    CAPSULE_KIND,
    CapsuleCatalogEntry,
    CapsuleContractError,
    CapsuleDescriptor,
    CapsuleStatus,
)
from .catalog import (
    CapsuleCatalog,
    CatalogConflictError,
    CatalogHttpTransport,
    CatalogNotFoundError,
    CatalogRoute,
    CatalogSnapshot,
    CatalogStorage,
    CatalogTransaction,
    HttpCatalogStorage,
    LocalCatalogStorage,
    UrllibCatalogTransport,
)
from .catalog_http import CatalogAsgiApplication

_SPECIALIZATION_EXPORTS = frozenset(
    {
        "SPECIALIZATION_KIND",
        "CompilerArtifact",
        "CompilerBinding",
        "CompilerResourceUsage",
        "CompilerSpecialization",
        "CompilerSpecializationError",
        "CompilerSpecializationManifest",
        "TensorABI",
    }
)

_PLAN_ENVELOPE_EXPORTS = frozenset(
    {
        "ExecutionPlanEnvelope",
        "PlanEnvelopeError",
        "PlanProviderEnvelope",
        "PlanTargetEnvelope",
    }
)

_RELEASE_INDEX_EXPORTS = frozenset(
    {
        "HttpSignedReleaseStatementResolver",
        "LocalSignedReleaseIndex",
        "MappingSignedReleaseStatementResolver",
        "ReleaseIndexAsgiApplication",
        "ReleaseIndexError",
        "ReleaseIndexHttpTransport",
        "ReleaseNotFoundError",
        "SignedReleaseStatementResolver",
        "UrllibReleaseIndexTransport",
        "release_id_digest",
    }
)

_SUPPLY_CHAIN_EXPORTS = frozenset(
    {
        "SignatureVerificationError",
        "SignedSupplyChainStatement",
        "SupplyChainError",
        "SupplyChainProvenance",
        "SupplyChainStatement",
        "WheelRecord",
        "WheelhouseLock",
        "sign_supply_chain_statement",
        "verify_supply_chain_statement",
    }
)


def __getattr__(name: str):
    if name in _SPECIALIZATION_EXPORTS:
        module = ".compiler_specialization"
    elif name in _PLAN_ENVELOPE_EXPORTS:
        module = ".plan_envelope"
    elif name in _RELEASE_INDEX_EXPORTS:
        module = ".release_index"
    elif name in _SUPPLY_CHAIN_EXPORTS:
        module = ".supply_chain"
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(
        set(globals())
        | _PLAN_ENVELOPE_EXPORTS
        | _RELEASE_INDEX_EXPORTS
        | _SPECIALIZATION_EXPORTS
        | _SUPPLY_CHAIN_EXPORTS
    )


__all__ = [
    "CAPSULE_KIND",
    "SPECIALIZATION_KIND",
    "CapsuleCatalog",
    "CapsuleCatalogEntry",
    "CapsuleContractError",
    "CapsuleDescriptor",
    "CapsuleStatus",
    "CatalogAsgiApplication",
    "CatalogConflictError",
    "CatalogHttpTransport",
    "CatalogNotFoundError",
    "CatalogRoute",
    "CatalogSnapshot",
    "CatalogStorage",
    "CatalogTransaction",
    "CompilerArtifact",
    "CompilerBinding",
    "CompilerResourceUsage",
    "CompilerSpecialization",
    "CompilerSpecializationError",
    "CompilerSpecializationManifest",
    "ExecutionPlanEnvelope",
    "HttpCatalogStorage",
    "HttpSignedReleaseStatementResolver",
    "LocalCatalogStorage",
    "LocalSignedReleaseIndex",
    "MappingSignedReleaseStatementResolver",
    "PlanEnvelopeError",
    "PlanProviderEnvelope",
    "PlanTargetEnvelope",
    "ReleaseIndexAsgiApplication",
    "ReleaseIndexError",
    "ReleaseIndexHttpTransport",
    "ReleaseNotFoundError",
    "SignatureVerificationError",
    "SignedReleaseStatementResolver",
    "SignedSupplyChainStatement",
    "SupplyChainError",
    "SupplyChainProvenance",
    "SupplyChainStatement",
    "TensorABI",
    "UrllibCatalogTransport",
    "UrllibReleaseIndexTransport",
    "WheelRecord",
    "WheelhouseLock",
    "release_id_digest",
    "sign_supply_chain_statement",
    "verify_supply_chain_statement",
]
