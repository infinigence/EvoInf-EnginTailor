"""Public plugin contracts and standalone conformance helpers for ENGINETAILOR."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import torch

from .artifacts.catalog import (
    CatalogConflictError,
    CatalogSnapshot,
    CatalogStorage,
)
from .artifacts.plugin_package import (
    DiscoveredPlugin,
    PluginEntrypoint,
    PluginPackageError,
    PluginPackageManifest,
    PluginPackageSignatureError,
    SignedPluginPackageManifest,
    discover_signed_plugin_package,
    sign_plugin_package_manifest,
    verify_plugin_package_manifest,
)
from .engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    ModelPlanPlugin,
    PlanError,
    register_model_plan_plugin,
)
from .runtime.abi import CURRENT_RUNTIME_ABI, RuntimeABI
from .runtime.model_registry import (
    LoadedModelFamily,
    ModelFamilyPlugin,
    register_model_family_plugin,
)
from .runtime.observability import RequestTraceEvent, TracePhase, TraceSink
from .runtime.paged_attention import (
    PagedDecodeBackend,
    PagedDecodeConfig,
    PagedDecodeFactory,
    register_paged_decode_backend,
)
from .runtime.providers import (
    ENGINE_PROVIDER_API,
    EngineProviderPlugin,
    require_engine_provider_support,
    validate_engine_provider,
)
from .runtime.requests import GenerationRequest, OutputEvent, StructuredOutput
from .runtime.service_control import (
    AdmissionContext,
    AdmissionGrant,
    AdmissionPipeline,
    AuthAdapter,
    AuthenticationError,
    Principal,
    RateLimitAdapter,
    RateLimitExceeded,
    TenantAccessError,
)
from .runtime.structured_output import (
    StructuredOutputCompiler,
    StructuredOutputConstraint,
    register_structured_output_compiler,
    validate_structured_output,
)

PLUGIN_SDK_VERSION = "enginetailor.plugin/1.3"


class PluginConformanceError(ValueError):
    pass


@dataclass(frozen=True)
class PluginSDKDescriptor:
    sdk_version: str = PLUGIN_SDK_VERSION
    runtime_abi: RuntimeABI = CURRENT_RUNTIME_ABI

    def __post_init__(self) -> None:
        if self.sdk_version != PLUGIN_SDK_VERSION:
            raise PluginConformanceError(
                f"unsupported plugin SDK version: {self.sdk_version!r}"
            )
        if not isinstance(self.runtime_abi, RuntimeABI):
            raise PluginConformanceError("runtime_abi must be a RuntimeABI")


@dataclass(frozen=True)
class ConformanceReport:
    contract: str
    passed: bool
    failures: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.contract, str) or not self.contract:
            raise PluginConformanceError("conformance contract must be non-empty")
        if not isinstance(self.passed, bool):
            raise PluginConformanceError("conformance passed must be a boolean")
        if not isinstance(self.failures, tuple) or any(
            not isinstance(failure, str) or not failure for failure in self.failures
        ):
            raise PluginConformanceError(
                "conformance failures must be non-empty strings"
            )
        if self.passed == bool(self.failures):
            raise PluginConformanceError(
                "passed reports cannot contain failures and failed reports require one"
            )

    def require(self) -> None:
        if not self.passed:
            raise PluginConformanceError(
                f"{self.contract} conformance failed: " + "; ".join(self.failures)
            )


def _report(contract: str, check: Callable[[], None]) -> ConformanceReport:
    try:
        check()
    except Exception as exc:  # noqa: BLE001 - report plugin failures verbatim by type
        return ConformanceReport(
            contract,
            False,
            (f"{type(exc).__name__}: {exc}",),
        )
    return ConformanceReport(contract, True)


def discover_plugin_package(
    signed: SignedPluginPackageManifest,
    *,
    wheelhouse: str | Path,
    trust_store: Mapping[str, Any],
) -> tuple[DiscoveredPlugin, ...]:
    """Discover an explicit signed package under this SDK/Runtime ABI."""
    return discover_signed_plugin_package(
        signed,
        wheelhouse=wheelhouse,
        trust_store=trust_store,
        sdk_version=PLUGIN_SDK_VERSION,
        host_runtime_abi=CURRENT_RUNTIME_ABI,
    )


@dataclass(frozen=True)
class EngineProviderBootstrap:
    """The two explicit objects needed to decode and realize an external plan."""

    model_plan: ModelPlanPlugin
    engine_provider: EngineProviderPlugin

    def activate_model_plan(self) -> None:
        """Register the already-admitted codec at the Runtime Host boundary."""
        register_model_plan_plugin(self.model_plan)


def resolve_engine_provider_bootstrap(
    discovered: Sequence[DiscoveredPlugin],
) -> EngineProviderBootstrap:
    """Join one verified package to exactly one plan codec and one Provider.

    Signature, wheel-lock, code-inventory, and import-origin checks happen in
    :func:`discover_plugin_package` before this function receives any objects.
    Keeping this join separate lets Capsule inspection remain non-executing and
    gives Export/Runtime Host one model-independent bootstrap contract.
    """
    if not isinstance(discovered, Sequence) or isinstance(
        discovered, (str, bytes, bytearray)
    ):
        raise PluginConformanceError("discovered plugins must be a sequence")
    if any(not isinstance(item, DiscoveredPlugin) for item in discovered):
        raise PluginConformanceError("discovered plugin record is invalid")
    unexpected = sorted(
        item.kind
        for item in discovered
        if item.kind not in {"model_plan", "engine_provider"}
    )
    if unexpected:
        raise PluginConformanceError(
            "engine-provider package contains unrelated entrypoints: "
            + ", ".join(unexpected)
        )
    model_plans = [item for item in discovered if item.kind == "model_plan"]
    providers = [item for item in discovered if item.kind == "engine_provider"]
    if len(model_plans) != 1 or len(providers) != 1:
        raise PluginConformanceError(
            "engine-provider package requires exactly one model_plan and one "
            "engine_provider entrypoint"
        )
    model_record = model_plans[0]
    provider_record = providers[0]
    model_plan = model_record.value
    provider = provider_record.value
    if not isinstance(model_plan, ModelPlanPlugin):
        raise PluginConformanceError(
            "model_plan entrypoint does not implement ModelPlanPlugin"
        )
    if model_record.name != model_plan.arch:
        raise PluginConformanceError(
            "model_plan entrypoint name differs from its architecture"
        )
    try:
        validate_engine_provider(provider, expected_name=provider_record.name)
    except Exception as exc:
        raise PluginConformanceError(
            f"engine_provider entrypoint is invalid: {exc}"
        ) from exc
    return EngineProviderBootstrap(model_plan, provider)


def check_model_family_plugin(
    plugin: ModelFamilyPlugin,
    *,
    cfg: Any,
    weights: Any,
    device: str,
    execution_plan: Any | None = None,
) -> ConformanceReport:
    def check() -> None:
        if not isinstance(plugin, ModelFamilyPlugin):
            raise PluginConformanceError("plugin does not implement ModelFamilyPlugin")
        if (
            not isinstance(plugin.name, str)
            or not plugin.name
            or plugin.name.strip() != plugin.name
        ):
            raise PluginConformanceError("plugin name is not canonical")
        loaded = plugin.load(cfg, weights, device, execution_plan)
        if not isinstance(loaded, LoadedModelFamily):
            raise PluginConformanceError("load() did not return LoadedModelFamily")

    return _report("model-family", check)


def check_paged_decode_plugin(
    name: str,
    factory: PagedDecodeFactory,
    *,
    config: PagedDecodeConfig,
    storage: object,
    layer: int,
    query: torch.Tensor,
    table: object,
    expected: torch.Tensor,
    scale: float | None = None,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> ConformanceReport:
    def check() -> None:
        backend = factory(config)
        if not isinstance(backend, PagedDecodeBackend):
            raise PluginConformanceError("factory did not return PagedDecodeBackend")
        if backend.name != name or backend.config != config:
            raise PluginConformanceError("backend identity/config differs from request")
        observed = backend.run(storage, layer, query, table, scale=scale)
        if not isinstance(observed, torch.Tensor):
            raise PluginConformanceError("run() did not return a Tensor")
        torch.testing.assert_close(observed, expected, rtol=rtol, atol=atol)

    return _report("paged-decode", check)


def check_auth_plugin(
    adapter: AuthAdapter,
    *,
    valid_credential: str,
    expected: Principal,
    invalid_credential: str,
) -> ConformanceReport:
    def check() -> None:
        if not isinstance(adapter, AuthAdapter):
            raise PluginConformanceError("adapter does not implement AuthAdapter")
        if adapter.authenticate(valid_credential) != expected:
            raise PluginConformanceError("valid credential resolved to wrong principal")
        try:
            adapter.authenticate(invalid_credential)
        except AuthenticationError:
            pass
        else:
            raise PluginConformanceError("invalid credential did not fail closed")

    return _report("authentication", check)


def check_trace_sink_plugin(
    sink: TraceSink,
    *,
    event: RequestTraceEvent,
) -> ConformanceReport:
    def check() -> None:
        if not isinstance(sink, TraceSink):
            raise PluginConformanceError("sink does not implement TraceSink")
        sink(event)

    return _report("trace-sink", check)


def check_admission_plugin(
    auth: AuthAdapter,
    rate_limiter: RateLimitAdapter,
    *,
    admitted: AdmissionContext,
    expected: AdmissionGrant,
    invalid_credential: AdmissionContext,
    forbidden_tenant: AdmissionContext,
    rate_limited: AdmissionContext,
) -> ConformanceReport:
    """Check exact auth, tenant-isolation, and limiter failure semantics."""

    def check() -> None:
        if not isinstance(auth, AuthAdapter):
            raise PluginConformanceError("auth does not implement AuthAdapter")
        if not isinstance(rate_limiter, RateLimitAdapter):
            raise PluginConformanceError(
                "rate_limiter does not implement RateLimitAdapter"
            )

        class StrictRateLimiter:
            def allow(self, subject: str, tenant_id: str, cost: int) -> bool:
                decision = rate_limiter.allow(subject, tenant_id, cost)
                if type(decision) is not bool:
                    raise PluginConformanceError(
                        "rate_limiter allow() must return a boolean"
                    )
                return decision

        pipeline = AdmissionPipeline(auth, StrictRateLimiter())
        if pipeline.admit(admitted) != expected:
            raise PluginConformanceError("admitted fixture returned the wrong grant")
        failures = (
            (invalid_credential, AuthenticationError, "invalid credential"),
            (forbidden_tenant, TenantAccessError, "forbidden tenant"),
            (rate_limited, RateLimitExceeded, "rate-limited request"),
        )
        for context, error_type, label in failures:
            try:
                pipeline.admit(context)
            except error_type:
                pass
            else:
                raise PluginConformanceError(f"{label} did not fail closed")

    return _report("admission", check)


def check_trace_lifecycle_plugin(
    sink: TraceSink,
    *,
    events: tuple[RequestTraceEvent, ...],
    snapshot: Callable[[], Sequence[RequestTraceEvent]],
) -> ConformanceReport:
    """Check ordered request lifecycle preservation through a trace adapter."""

    def check() -> None:
        if not isinstance(sink, TraceSink):
            raise PluginConformanceError("sink does not implement TraceSink")
        if (
            not isinstance(events, tuple)
            or len(events) < 2
            or any(not isinstance(event, RequestTraceEvent) for event in events)
        ):
            raise PluginConformanceError(
                "trace lifecycle fixture must contain at least two events"
            )
        first = events[0]
        if first.phase not in {TracePhase.ADMITTED, TracePhase.ACCEPTED}:
            raise PluginConformanceError("trace lifecycle has no admission boundary")
        if events[-1].phase not in {
            TracePhase.TERMINAL,
            TracePhase.ERROR,
            TracePhase.ABANDONED,
        }:
            raise PluginConformanceError("trace lifecycle has no terminal boundary")
        identity = (first.capsule_id, first.request_id, first.trace_id)
        if any(
            (event.capsule_id, event.request_id, event.trace_id) != identity
            for event in events
        ):
            raise PluginConformanceError("trace lifecycle identity changed")
        if any(
            later.timestamp_ns < earlier.timestamp_ns
            for earlier, later in pairwise(events)
        ):
            raise PluginConformanceError("trace lifecycle timestamps regressed")

        accepted = False
        cancel_requested = False
        next_output_index = 0
        terminal_phases = {
            TracePhase.TERMINAL,
            TracePhase.ERROR,
            TracePhase.ABANDONED,
        }
        for index, event in enumerate(events):
            if event.phase is TracePhase.ADMITTED:
                if index != 0:
                    raise PluginConformanceError(
                        "admitted must be the first trace event"
                    )
                continue
            if event.phase is TracePhase.ACCEPTED:
                if accepted or index > 1:
                    raise PluginConformanceError(
                        "accepted must occur exactly once after admission"
                    )
                accepted = True
                continue
            if not accepted:
                raise PluginConformanceError(
                    "request trace activity requires acceptance"
                )
            if event.phase is TracePhase.OUTPUT:
                if cancel_requested:
                    raise PluginConformanceError(
                        "output cannot follow cancellation request"
                    )
                if event.output_index != next_output_index:
                    raise PluginConformanceError(
                        "trace lifecycle output indexes are not dense"
                    )
                next_output_index += 1
                continue
            if event.phase is TracePhase.CANCEL_REQUESTED:
                if cancel_requested:
                    raise PluginConformanceError(
                        "cancel_requested may occur at most once"
                    )
                cancel_requested = True
                continue
            if event.phase in terminal_phases:
                if index != len(events) - 1:
                    raise PluginConformanceError("terminal trace event must be last")
                if (
                    event.phase is TracePhase.TERMINAL
                    and event.output_index != next_output_index
                ):
                    raise PluginConformanceError(
                        "terminal trace output index is not dense"
                    )
                continue
            raise PluginConformanceError(
                f"unsupported trace lifecycle phase: {event.phase}"
            )
        if not accepted:
            raise PluginConformanceError("trace lifecycle has no accepted event")
        for event in events:
            if sink(event) is not None:
                raise PluginConformanceError("trace sink must return None")
        observed = tuple(snapshot())
        if len(observed) < len(events) or observed[-len(events) :] != events:
            raise PluginConformanceError("trace sink did not preserve lifecycle order")

    return _report("trace-lifecycle", check)


def check_engine_provider_plugin(
    provider: EngineProviderPlugin,
    *,
    plan: Any,
    model_dir: str,
    validate_engine: Callable[[Any], None] | None = None,
) -> ConformanceReport:
    """Exercise one selected target cell without letting the plugin re-plan it."""

    def check() -> None:
        require_engine_provider_support(provider, plan)
        engine = provider.create(plan, model_dir)
        if engine is None:
            raise PluginConformanceError("create() returned no engine")
        if validate_engine is not None:
            validate_engine(engine)

    return _report("engine-provider", check)


def check_model_plan_plugin(
    plugin: ModelPlanPlugin,
    *,
    capabilities: Any,
    options: RuntimeOptions,
    precision: str,
) -> ConformanceReport:
    """Check one model-plan compiler/reader pair without registering it."""

    def check() -> None:
        if not isinstance(plugin, ModelPlanPlugin):
            raise PluginConformanceError(
                "plugin does not implement ModelPlanPlugin"
            )
        if (
            not isinstance(plugin.arch, str)
            or not plugin.arch
            or plugin.arch != plugin.arch.strip()
        ):
            raise PluginConformanceError("model-plan arch is not canonical")
        plan = plugin.compile(
            capabilities=capabilities,
            options=options,
            precision=precision,
        )
        encoded = plan.to_dict()
        restored = plugin.from_dict(encoded)
        if restored != plan:
            raise PluginConformanceError(
                "model-plan compiler/reader did not round-trip"
            )
        if getattr(plan, "kind", None) != plugin.arch:
            raise PluginConformanceError(
                "model-plan kind differs from plugin arch"
            )
        if getattr(plan, "options", None) != options:
            raise PluginConformanceError(
                "model-plan changed the immutable option snapshot"
            )

    return _report("model-plan", check)


def check_structured_output_plugin(
    compiler: StructuredOutputCompiler,
    *,
    specification: StructuredOutput,
    tokenizer: object,
    generated_token_ids: tuple[int, ...],
    partial_text: str,
    complete_text: str,
    invalid_complete_text: str | None = None,
) -> ConformanceReport:
    def check() -> None:
        if not isinstance(compiler, StructuredOutputCompiler):
            raise PluginConformanceError(
                "compiler does not implement StructuredOutputCompiler"
            )
        if (
            not isinstance(compiler.name, str)
            or not compiler.name
            or compiler.name.strip() != compiler.name
            or specification.kind not in compiler.kinds
        ):
            raise PluginConformanceError("compiler identity/kinds are invalid")
        constraint = compiler.compile(specification, tokenizer)
        if not isinstance(constraint, StructuredOutputConstraint):
            raise PluginConformanceError(
                "compile() did not return StructuredOutputConstraint"
            )
        if constraint.kind != specification.kind:
            raise PluginConformanceError("constraint kind differs from specification")
        allowed = constraint.allowed_token_ids(generated_token_ids, partial_text)
        if not isinstance(allowed, frozenset) or any(
            isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0
            for token_id in allowed
        ):
            raise PluginConformanceError(
                "allowed_token_ids() must return non-negative token ids"
            )
        terminal = constraint.can_terminate(generated_token_ids, complete_text)
        if not isinstance(terminal, bool) or not terminal:
            raise PluginConformanceError(
                "can_terminate() must accept the complete fixture"
            )
        constraint.validate_complete(complete_text)
        if specification.kind != "grammar":
            validate_structured_output(specification, complete_text)
        if invalid_complete_text is not None:
            rejected = False
            try:
                constraint.validate_complete(invalid_complete_text)
            except Exception:  # noqa: BLE001 - a plugin owns its validation error type
                rejected = True
            if not rejected:
                raise PluginConformanceError(
                    "validate_complete() accepted the invalid fixture"
                )

    return _report("structured-output", check)


def check_catalog_storage_plugin(storage: CatalogStorage) -> ConformanceReport:
    """Exercise one isolated storage fixture; success commits one empty revision."""

    def check() -> None:
        if not isinstance(storage, CatalogStorage):
            raise PluginConformanceError("storage does not implement CatalogStorage")
        initial = storage.load()
        if storage.load_revision(initial.revision) != initial:
            raise PluginConformanceError("current and historical snapshots differ")
        candidate = CatalogSnapshot(
            revision=initial.revision + 1,
            entries=initial.entries,
            routes=initial.routes,
        )
        storage.compare_and_swap(initial.revision, candidate)
        if (
            storage.load() != candidate
            or storage.load_revision(candidate.revision) != candidate
        ):
            raise PluginConformanceError("committed snapshot did not round-trip")
        try:
            storage.compare_and_swap(initial.revision, candidate)
        except CatalogConflictError:
            pass
        else:
            raise PluginConformanceError("stale compare-and-swap did not fail")

    return _report("catalog-storage", check)


__all__ = [
    "ENGINE_PROVIDER_API",
    "PLUGIN_SDK_VERSION",
    "AdmissionContext",
    "AdmissionGrant",
    "AuthAdapter",
    "CapabilitySnapshot",
    "CatalogStorage",
    "ConformanceReport",
    "DiscoveredPlugin",
    "EngineProviderBootstrap",
    "EngineProviderPlugin",
    "GenerationRequest",
    "RuntimeOptions",
    "LoadedModelFamily",
    "ModelFamilyPlugin",
    "ModelPlanPlugin",
    "OutputEvent",
    "PagedDecodeBackend",
    "PagedDecodeConfig",
    "PlanError",
    "PluginConformanceError",
    "PluginEntrypoint",
    "PluginPackageError",
    "PluginPackageManifest",
    "PluginPackageSignatureError",
    "PluginSDKDescriptor",
    "Principal",
    "RateLimitAdapter",
    "RequestTraceEvent",
    "RuntimeABI",
    "SignedPluginPackageManifest",
    "StructuredOutput",
    "StructuredOutputCompiler",
    "StructuredOutputConstraint",
    "TraceSink",
    "check_admission_plugin",
    "check_auth_plugin",
    "check_catalog_storage_plugin",
    "check_engine_provider_plugin",
    "check_model_family_plugin",
    "check_model_plan_plugin",
    "check_paged_decode_plugin",
    "check_structured_output_plugin",
    "check_trace_lifecycle_plugin",
    "check_trace_sink_plugin",
    "discover_plugin_package",
    "register_model_family_plugin",
    "register_model_plan_plugin",
    "register_paged_decode_backend",
    "register_structured_output_compiler",
    "resolve_engine_provider_bootstrap",
    "sign_plugin_package_manifest",
    "verify_plugin_package_manifest",
]
