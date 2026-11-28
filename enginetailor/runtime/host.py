"""Concrete local Runtime Host and Engine Capsule lifecycle."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..engine_plan import ExecutionPlan
from .abi import CURRENT_RUNTIME_ABI, RuntimeABI
from .contracts import DeploymentPolicy, EngineIdentity, RuntimeContractError
from .observability import (
    EngineServiceSnapshot,
    HostHealthSnapshot,
    RequestTraceEvent,
    RuntimeTraceEvent,
    TraceBuffer,
    TracePhase,
    TraceSink,
    render_prometheus,
)
from .providers import (
    EngineProviderPlugin,
    require_engine_provider_support,
    validate_engine_provider,
)
from .requests import (
    FinishReason,
    GenerationCapabilities,
    GenerationRequest,
    OutputEvent,
)
from .scheduler import SchedulerMetrics

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from ..artifacts.capsule import CapsuleDescriptor
    from ..artifacts.compiler_specialization import CompilerSpecializationManifest
    from ..artifacts.plugin_package import SignedPluginPackageManifest
    from ..artifacts.supply_chain import SignedSupplyChainStatement


class EngineLifecycle(str, Enum):
    READY = "ready"
    DRAINING = "draining"
    CLOSED = "closed"


@dataclass(frozen=True)
class CapsuleLoadSpec:
    """Resolved local material needed to load one immutable Capsule."""

    descriptor: CapsuleDescriptor
    execution_plan: ExecutionPlan
    model_dir: str
    supply_chain: SignedSupplyChainStatement | None = None
    wheelhouse_dir: str | None = None
    compiler_specializations: CompilerSpecializationManifest | None = None
    compiler_artifact_root: str | None = None
    provider_package: SignedPluginPackageManifest | None = None
    provider_wheelhouse_dir: str | None = None

    def __post_init__(self) -> None:
        from ..artifacts.capsule import CapsuleDescriptor

        if not isinstance(self.descriptor, CapsuleDescriptor):
            raise RuntimeContractError("descriptor must be a CapsuleDescriptor")
        if not isinstance(self.execution_plan, ExecutionPlan):
            raise RuntimeContractError("execution_plan must be an ExecutionPlan")
        if (
            not isinstance(self.model_dir, str)
            or not self.model_dir.strip()
            or self.model_dir != self.model_dir.strip()
        ):
            raise RuntimeContractError("model_dir must be a canonical path string")
        if self.supply_chain is not None:
            from ..artifacts.supply_chain import SignedSupplyChainStatement

            if not isinstance(self.supply_chain, SignedSupplyChainStatement):
                raise RuntimeContractError(
                    "supply_chain must be a SignedSupplyChainStatement"
                )
            if self.supply_chain.statement.descriptor != self.descriptor:
                raise RuntimeContractError(
                    "supply-chain statement differs from Capsule descriptor"
                )
        if self.wheelhouse_dir is not None and (
            not isinstance(self.wheelhouse_dir, str)
            or not self.wheelhouse_dir.strip()
            or self.wheelhouse_dir != self.wheelhouse_dir.strip()
        ):
            raise RuntimeContractError(
                "wheelhouse_dir must be a canonical path string or null"
            )
        if self.supply_chain is not None and self.wheelhouse_dir is None:
            raise RuntimeContractError("signed Capsule loading requires wheelhouse_dir")
        package = self.provider_package
        provider_wheelhouse = self.provider_wheelhouse_dir
        if (package is None) != (provider_wheelhouse is None):
            raise RuntimeContractError(
                "Provider package and wheelhouse must be supplied together"
            )
        provider_name = self.execution_plan.parallel.provider
        if package is not None:
            from ..artifacts.plugin_package import SignedPluginPackageManifest
            from ..artifacts.supply_chain import SupplyChainError

            if provider_name == "local":
                raise RuntimeContractError(
                    "local execution plan cannot carry a Provider package"
                )
            if not isinstance(package, SignedPluginPackageManifest):
                raise RuntimeContractError(
                    "provider_package must be a SignedPluginPackageManifest"
                )
            if (
                not isinstance(provider_wheelhouse, str)
                or not provider_wheelhouse.strip()
                or provider_wheelhouse != provider_wheelhouse.strip()
                or not Path(provider_wheelhouse).is_absolute()
                or str(Path(provider_wheelhouse).resolve()) != provider_wheelhouse
            ):
                raise RuntimeContractError(
                    "provider_wheelhouse_dir must be a canonical absolute path"
                )
            try:
                package.manifest.dependency_lock.verify(provider_wheelhouse)
            except SupplyChainError as exc:
                raise RuntimeContractError(
                    f"Provider package wheelhouse verification failed: {exc}"
                ) from exc
            entrypoints = {item.kind: item for item in package.manifest.entrypoints}
            if (
                tuple(item.kind for item in package.manifest.entrypoints)
                != ("engine_provider", "model_plan")
                or entrypoints["engine_provider"].name != provider_name
                or entrypoints["model_plan"].name
                != self.execution_plan.target.arch
            ):
                raise RuntimeContractError(
                    "Provider package entrypoints differ from the execution plan"
                )
        self.verify_compiler_specializations()
        descriptor = self.descriptor
        target = self.execution_plan.target
        bindings = {
            "plan_hash": (descriptor.plan_hash, self.execution_plan.plan_hash),
            "model": (descriptor.model, target.model),
            "hardware": (descriptor.hardware, target.hardware),
            "workload": (descriptor.workload, target.workload),
            "precision": (descriptor.precision, target.precision),
            "arch": (descriptor.arch, target.arch),
            "capacity": (descriptor.capacity, target.capacity),
            "max_len": (descriptor.max_len, target.max_len),
        }
        mismatches = [
            name
            for name, (declared, planned) in bindings.items()
            if declared != planned
        ]
        if target.revision:
            if descriptor.revision != target.revision:
                mismatches.append("revision")
        elif not descriptor.revision.startswith("weights-sha256:"):
            mismatches.append("revision")
        if mismatches:
            raise RuntimeContractError(
                "Capsule descriptor differs from its execution plan at: "
                + ", ".join(mismatches)
            )

    def verify_compiler_specializations(self) -> None:
        """Recheck the optional manifest and artifact bytes at load time."""
        from ..artifacts.compiler_specialization import (
            CompilerSpecializationError,
            CompilerSpecializationManifest,
        )

        expected = self.descriptor.compiler_specializations_sha256
        manifest = self.compiler_specializations
        root = self.compiler_artifact_root
        if expected is None:
            if manifest is not None or root is not None:
                raise RuntimeContractError(
                    "legacy Capsule cannot carry compiler-specialization state"
                )
            return
        if not isinstance(manifest, CompilerSpecializationManifest) or root is None:
            raise RuntimeContractError(
                "specialized Capsule requires its manifest and artifact root"
            )
        if (
            not isinstance(root, str)
            or not root.strip()
            or root != root.strip()
            or not Path(root).is_absolute()
            or str(Path(root).resolve()) != root
        ):
            raise RuntimeContractError(
                "compiler_artifact_root must be a canonical absolute path"
            )
        if manifest.manifest_sha256 != expected:
            raise RuntimeContractError(
                "compiler-specialization manifest differs from Capsule descriptor"
            )
        if manifest.runtime_abi != self.descriptor.runtime_abi:
            raise RuntimeContractError(
                "compiler-specialization Runtime ABI differs from Capsule descriptor"
            )
        try:
            manifest.verify_artifacts(root)
        except CompilerSpecializationError as exc:
            raise RuntimeContractError(str(exc)) from exc


EngineFactory = Callable[[ExecutionPlan, str], Any]
DEFAULT_DEPLOYMENT_GENERATION = "default"


def _deployment_generation(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or len(value) > 128
        or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in value)
    ):
        raise RuntimeContractError(
            "deployment generation must be 1-128 canonical identifier characters"
        )
    return value


def _default_engine_factory(execution_plan: ExecutionPlan, model_dir: str) -> Any:
    from ..serve_openai import Engine

    return Engine.from_plan(execution_plan, model_dir=model_dir)


class _ManagedGenerationStream(Iterator[OutputEvent]):
    """Ensure an admitted request is released even before first iteration."""

    def __init__(
        self,
        stream: Iterator[OutputEvent],
        *,
        abandon_unstarted: Callable[[], None],
    ) -> None:
        self._stream = stream
        self._abandon_unstarted = abandon_unstarted
        self._started = False
        self._closed = False
        self._lock = threading.RLock()

    def __iter__(self) -> _ManagedGenerationStream:
        return self

    def __next__(self) -> OutputEvent:
        with self._lock:
            if self._closed:
                raise StopIteration
            self._started = True
            try:
                event = next(self._stream)
            except BaseException:
                self._closed = True
                raise
            if event.terminal:
                try:
                    self._stream.close()
                finally:
                    self._closed = True
            return event

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if not self._started:
                    self._abandon_unstarted()
            finally:
                self._stream.close()


class HostedEngineInstance:
    """Thread-safe lifecycle wrapper around a protocol-independent engine."""

    def __init__(
        self,
        *,
        identity: EngineIdentity,
        policy: DeploymentPolicy,
        engine: Any,
        on_close: Callable[[str], None],
        trace_sink: TraceSink | None = None,
        generation: str = DEFAULT_DEPLOYMENT_GENERATION,
    ) -> None:
        self._identity = identity
        self._policy = policy
        self._engine = engine
        self._on_close = on_close
        self._state = EngineLifecycle.READY
        self._condition = threading.Condition(threading.RLock())
        self._active: dict[str, threading.Event] = {}
        self._active_requests: dict[str, GenerationRequest] = {}
        self._traces = TraceBuffer()
        self._trace_sink = trace_sink
        self._generation = _deployment_generation(generation)
        scheduler = getattr(engine, "cbatch", None)
        configure_policy = getattr(scheduler, "configure_policy", None)
        if callable(configure_policy):
            configure_policy(policy)

    @property
    def identity(self) -> EngineIdentity:
        return self._identity

    @property
    def policy(self) -> DeploymentPolicy:
        return self._policy

    @property
    def generation(self) -> str:
        return self._generation

    @property
    def engine(self) -> Any:
        """Compatibility handle while protocol adapters migrate to this host."""
        return self._engine

    @property
    def state(self) -> EngineLifecycle:
        with self._condition:
            return self._state

    def snapshot(self) -> EngineServiceSnapshot:
        with self._condition:
            lifecycle = self._state
            active_requests = len(self._active)
        scheduler_metrics: SchedulerMetrics | None = None
        scheduler = getattr(self._engine, "cbatch", None)
        metrics_snapshot = getattr(scheduler, "metrics_snapshot", None)
        if callable(metrics_snapshot):
            observed = metrics_snapshot()
            if not isinstance(observed, SchedulerMetrics):
                raise RuntimeContractError(
                    "scheduler metrics_snapshot() returned an invalid contract"
                )
            scheduler_metrics = observed
        return EngineServiceSnapshot(
            identity=self._identity,
            lifecycle=lifecycle.value,
            live=lifecycle is not EngineLifecycle.CLOSED,
            ready=lifecycle is EngineLifecycle.READY,
            accepting_requests=lifecycle is EngineLifecycle.READY,
            active_requests=active_requests,
            scheduler_metrics=scheduler_metrics,
            observed_at_ns=time.monotonic_ns(),
            generation=self._generation,
        )

    def trace_events(
        self, trace_id: str | None = None
    ) -> tuple[RuntimeTraceEvent, ...]:
        return self._traces.snapshot(trace_id=trace_id)

    def prometheus_metrics(self) -> str:
        return self.snapshot().to_prometheus()

    def _record_trace(
        self,
        request: GenerationRequest,
        phase: TracePhase,
        *,
        output_index: int | None = None,
        finish_reason: FinishReason | None = None,
        error_type: str | None = None,
    ) -> None:
        event = self._traces.record(
            request_id=request.request_id,
            phase=phase,
            trace_id=request.trace_id,
            output_index=output_index,
            finish_reason=(None if finish_reason is None else finish_reason.value),
            error_type=error_type,
        )
        if self._trace_sink is not None:
            carries_output = phase in {TracePhase.OUTPUT, TracePhase.TERMINAL}
            self._trace_sink(
                RequestTraceEvent(
                    capsule_id=self._identity.capsule_id,
                    request_id=request.request_id,
                    phase=phase,
                    timestamp_ns=event.timestamp_ns,
                    trace_id=request.trace_id,
                    output_index=output_index if carries_output else None,
                    finish_reason=(
                        finish_reason if phase is TracePhase.TERMINAL else None
                    ),
                    error_type=error_type if phase is TracePhase.ERROR else None,
                    generation=self._generation,
                )
            )

    def _backend_events(
        self, request: GenerationRequest
    ) -> Iterator[tuple[str, str | None] | OutputEvent]:
        generate_request = getattr(self._engine, "generate_request", None)
        if callable(generate_request):
            if not request.legacy_greedy_compatible:
                declared = getattr(self._engine, "generation_capabilities", None)
                capabilities = declared() if callable(declared) else declared
                if not isinstance(capabilities, GenerationCapabilities):
                    raise RuntimeContractError(
                        "advanced generation requires an explicit "
                        "GenerationCapabilities contract"
                    )
                unsupported = capabilities.unsupported(request)
                if unsupported:
                    raise RuntimeContractError(
                        "engine does not support requested generation features: "
                        + ", ".join(unsupported)
                    )
            yield from generate_request(request)
            return
        if not request.legacy_greedy_compatible:
            raise RuntimeContractError(
                "engine exposes only the legacy greedy-text contract; "
                "advanced generation options require generate_request()"
            )
        cbatch = getattr(self._engine, "cbatch", None)
        if cbatch is None:
            generate = getattr(self._engine, "generate_tokens", None)
            if not callable(generate):
                raise RuntimeContractError(
                    "engine does not implement the generation compatibility contract"
                )
            yield from generate(request.prompt, request.max_tokens)
            return

        submit_request = getattr(cbatch, "submit_request", None)
        if callable(submit_request):
            output = submit_request(request)
        else:
            output = cbatch.submit(request.prompt, request.max_tokens)
        sentinel = getattr(type(cbatch), "_SENTINEL", None)
        while True:
            try:
                item = output.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is sentinel:
                return
            if isinstance(item, BaseException):
                raise item
            if not isinstance(item, tuple) or len(item) != 2:
                raise RuntimeContractError("engine emitted a malformed output event")
            yield item

    def generate(self, request: GenerationRequest) -> Iterator[OutputEvent]:
        """Normalize either legacy Engine path into ordered output events."""
        if not isinstance(request, GenerationRequest):
            raise TypeError("request must be a GenerationRequest")
        if request.priority >= self._policy.priority_levels:
            raise RuntimeContractError(
                "request priority is outside the deployment policy"
            )
        cancellation = threading.Event()
        with self._condition:
            if self._state is not EngineLifecycle.READY:
                raise RuntimeContractError(
                    f"engine is not accepting requests: {self._state.value}"
                )
            if request.request_id in self._active:
                raise RuntimeContractError(
                    f"request_id is already active: {request.request_id}"
                )
            self._active[request.request_id] = cancellation
            self._active_requests[request.request_id] = request
            self._record_trace(request, TracePhase.ACCEPTED)

        def _stream() -> Iterator[OutputEvent]:
            index = 0
            terminal_recorded = False
            backend_events = iter(self._backend_events(request))
            try:
                while True:
                    if cancellation.is_set():
                        event = OutputEvent(
                            request_id=request.request_id,
                            index=index,
                            text="",
                            finish_reason=FinishReason.CANCELLED,
                            trace_id=request.trace_id,
                        )
                        self._record_trace(
                            request,
                            TracePhase.TERMINAL,
                            output_index=index,
                            finish_reason=FinishReason.CANCELLED,
                        )
                        terminal_recorded = True
                        yield event
                        return
                    try:
                        backend_event = next(backend_events)
                    except StopIteration:
                        return
                    if isinstance(backend_event, OutputEvent):
                        if (
                            backend_event.request_id != request.request_id
                            or backend_event.index != index
                            or backend_event.trace_id != request.trace_id
                        ):
                            raise RuntimeContractError(
                                "engine emitted an out-of-order output event"
                            )
                        self._record_trace(
                            request,
                            phase=(
                                TracePhase.TERMINAL
                                if backend_event.terminal
                                else TracePhase.OUTPUT
                            ),
                            output_index=backend_event.index,
                            finish_reason=backend_event.finish_reason,
                        )
                        terminal_recorded = backend_event.terminal
                        yield backend_event
                        index += 1
                        if backend_event.terminal:
                            return
                        continue
                    text, raw_finish = backend_event
                    try:
                        finish = (
                            None if raw_finish is None else FinishReason(raw_finish)
                        )
                    except (TypeError, ValueError) as exc:
                        raise RuntimeContractError(
                            "engine emitted an unsupported finish reason: "
                            f"{raw_finish!r}"
                        ) from exc
                    event = OutputEvent(
                        request_id=request.request_id,
                        index=index,
                        text=text,
                        finish_reason=finish,
                        trace_id=request.trace_id,
                    )
                    self._record_trace(
                        request,
                        phase=TracePhase.TERMINAL
                        if event.terminal
                        else TracePhase.OUTPUT,
                        output_index=event.index,
                        finish_reason=event.finish_reason,
                    )
                    terminal_recorded = event.terminal
                    yield event
                    index += 1
                    if event.terminal:
                        return
            except Exception as exc:
                self._record_trace(
                    request,
                    TracePhase.ERROR,
                    error_type=type(exc).__name__,
                )
                terminal_recorded = True
                raise
            finally:
                close = getattr(backend_events, "close", None)
                if callable(close):
                    close()
                if not terminal_recorded:
                    self._record_trace(
                        request,
                        TracePhase.ABANDONED,
                        output_index=index,
                    )
                with self._condition:
                    self._active.pop(request.request_id, None)
                    self._active_requests.pop(request.request_id, None)
                    self._condition.notify_all()

        def _abandon_unstarted() -> None:
            try:
                self._record_trace(
                    request,
                    TracePhase.ABANDONED,
                    output_index=0,
                )
            finally:
                with self._condition:
                    self._active.pop(request.request_id, None)
                    self._active_requests.pop(request.request_id, None)
                    self._condition.notify_all()

        return _ManagedGenerationStream(
            _stream(),
            abandon_unstarted=_abandon_unstarted,
        )

    def cancel(self, request_id: str) -> bool:
        if not isinstance(request_id, str) or not request_id:
            raise RuntimeContractError("request_id must be a non-empty string")
        with self._condition:
            if self._state is EngineLifecycle.CLOSED:
                return False
            cancellation = self._active.get(request_id)
            if cancellation is not None:
                cancellation.set()
            cancel = getattr(self._engine, "cancel", None)
        backend_cancelled = bool(cancel(request_id)) if callable(cancel) else False
        return cancellation is not None or backend_cancelled

    def drain(self, timeout_ms: int | None = None) -> None:
        selected_timeout = (
            self._policy.drain_timeout_ms if timeout_ms is None else timeout_ms
        )
        if (
            isinstance(selected_timeout, bool)
            or not isinstance(selected_timeout, int)
            or selected_timeout < 0
        ):
            raise RuntimeContractError("drain timeout must be an integer >= 0")
        deadline = time.monotonic() + selected_timeout / 1000
        with self._condition:
            if self._state is EngineLifecycle.CLOSED:
                return
            self._state = EngineLifecycle.DRAINING
            drain = getattr(self._engine, "drain", None)
        if callable(drain):
            drain(selected_timeout)
        with self._condition:
            while self._active:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        "engine drain timed out with "
                        f"{len(self._active)} active request(s)"
                    )
                self._condition.wait(remaining)

    def close(self) -> None:
        with self._condition:
            if self._state is EngineLifecycle.CLOSED:
                return
            self._state = EngineLifecycle.CLOSED
            for cancellation in self._active.values():
                cancellation.set()
            close = getattr(self._engine, "close", None)
        try:
            if callable(close):
                close()
        finally:
            self._on_close(self._identity.capsule_id)


class LocalRuntimeHost:
    """Loads verified local Capsules under one host Runtime ABI."""

    def __init__(
        self,
        *,
        runtime_abi: RuntimeABI = CURRENT_RUNTIME_ABI,
        engine_factory: EngineFactory = _default_engine_factory,
        trace_sink: TraceSink | None = None,
        supply_chain_trust_store: Mapping[str, Ed25519PublicKey] | None = None,
        provider_plugin_trust_store: Mapping[str, Ed25519PublicKey] | None = None,
        require_signed_capsules: bool = False,
        engine_providers: Mapping[str, EngineProviderPlugin] | None = None,
    ) -> None:
        if not isinstance(runtime_abi, RuntimeABI):
            raise RuntimeContractError("runtime_abi must be a RuntimeABI")
        if not callable(engine_factory):
            raise RuntimeContractError("engine_factory must be callable")
        if trace_sink is not None and not callable(trace_sink):
            raise RuntimeContractError("trace_sink must be callable")
        if not isinstance(require_signed_capsules, bool):
            raise RuntimeContractError("require_signed_capsules must be boolean")
        trust_store = dict(supply_chain_trust_store or {})
        if trust_store:
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                    Ed25519PublicKey as PublicKeyType,
                )
            except ImportError as exc:
                raise RuntimeContractError(
                    "signed Capsule verification requires cryptography"
                ) from exc
            if any(
                not isinstance(key_id, str)
                or not key_id
                or not isinstance(key, PublicKeyType)
                for key_id, key in trust_store.items()
            ):
                raise RuntimeContractError("supply-chain trust store is invalid")
        if require_signed_capsules and not trust_store:
            raise RuntimeContractError(
                "signed Capsule enforcement requires a non-empty trust store"
            )
        plugin_trust_store = dict(provider_plugin_trust_store or {})
        if plugin_trust_store:
            try:
                from cryptography.hazmat.primitives.asymmetric.ed25519 import (
                    Ed25519PublicKey as PublicKeyType,
                )
            except ImportError as exc:
                raise RuntimeContractError(
                    "Provider plugin verification requires cryptography"
                ) from exc
            if any(
                not isinstance(key_id, str)
                or not key_id
                or not isinstance(key, PublicKeyType)
                for key_id, key in plugin_trust_store.items()
            ):
                raise RuntimeContractError("Provider plugin trust store is invalid")
        providers = dict(engine_providers or {})
        for name, provider in providers.items():
            if not isinstance(name, str):
                raise RuntimeContractError("engine provider key must be a string")
            validate_engine_provider(provider, expected_name=name)
        self.runtime_abi = runtime_abi
        self._engine_factory = engine_factory
        self._trace_sink = trace_sink
        self._supply_chain_trust_store = trust_store
        self._provider_plugin_trust_store = plugin_trust_store
        self._require_signed_capsules = require_signed_capsules
        self._engine_providers = providers
        self._instances: dict[tuple[str, str], HostedEngineInstance] = {}
        self._loading: set[tuple[str, str]] = set()
        self._lock = threading.RLock()
        self._closed = False

    def load(
        self,
        capsule: CapsuleLoadSpec,
        policy: DeploymentPolicy,
    ) -> HostedEngineInstance:
        return self.load_generation(
            capsule,
            policy,
            DEFAULT_DEPLOYMENT_GENERATION,
        )

    def load_generation(
        self,
        capsule: CapsuleLoadSpec,
        policy: DeploymentPolicy,
        generation: str,
    ) -> HostedEngineInstance:
        if not isinstance(capsule, CapsuleLoadSpec):
            raise RuntimeContractError("capsule must be a CapsuleLoadSpec")
        if not isinstance(policy, DeploymentPolicy):
            raise RuntimeContractError("policy must be a DeploymentPolicy")
        generation = _deployment_generation(generation)
        capsule.verify_compiler_specializations()
        self.runtime_abi.require_supports(capsule.descriptor.runtime_abi)
        signed = capsule.supply_chain
        if signed is None:
            if self._require_signed_capsules:
                raise RuntimeContractError("signed Capsule is required")
        else:
            from ..artifacts.supply_chain import (
                SupplyChainError,
                verify_supply_chain_statement,
            )

            try:
                statement = verify_supply_chain_statement(
                    signed,
                    self._supply_chain_trust_store,
                )
                assert capsule.wheelhouse_dir is not None
                statement.wheelhouse.verify(capsule.wheelhouse_dir)
            except SupplyChainError as exc:
                raise RuntimeContractError(
                    f"Capsule supply-chain verification failed: {exc}"
                ) from exc
        provider_name = capsule.execution_plan.parallel.provider
        provider = None
        if provider_name != "local":
            if capsule.provider_package is not None:
                if not self._provider_plugin_trust_store:
                    raise RuntimeContractError(
                        "Provider package requires a non-empty plugin trust store"
                    )
                try:
                    from ..artifacts.plugin_package import PluginPackageError
                    from ..plugin_sdk import (
                        PluginConformanceError,
                        discover_plugin_package,
                        resolve_engine_provider_bootstrap,
                    )

                    assert capsule.provider_wheelhouse_dir is not None
                    discovered = discover_plugin_package(
                        capsule.provider_package,
                        wheelhouse=capsule.provider_wheelhouse_dir,
                        trust_store=self._provider_plugin_trust_store,
                    )
                    bootstrap = resolve_engine_provider_bootstrap(discovered)
                    if bootstrap.model_plan.arch != capsule.execution_plan.target.arch:
                        raise RuntimeContractError(
                            "Provider package model-plan arch differs from the Capsule"
                        )
                    provider = bootstrap.engine_provider
                except (PluginPackageError, PluginConformanceError) as exc:
                    raise RuntimeContractError(
                        f"Provider package verification failed: {exc}"
                    ) from exc
            else:
                provider = self._engine_providers.get(provider_name)
                if provider is None:
                    raise RuntimeContractError(
                        f"engine provider is not registered: {provider_name}"
                    )
            require_engine_provider_support(provider, capsule.execution_plan)
        capsule_id = capsule.descriptor.capsule_id
        resident_key = (capsule_id, generation)
        with self._lock:
            if self._closed:
                raise RuntimeContractError("runtime host is closed")
            if resident_key in self._instances or resident_key in self._loading:
                raise RuntimeContractError(
                    "Capsule generation is already loaded: "
                    f"{capsule_id} ({generation})"
                )
            self._loading.add(resident_key)
        try:
            engine = (
                self._engine_factory(capsule.execution_plan, capsule.model_dir)
                if provider is None
                else provider.create(capsule.execution_plan, capsule.model_dir)
            )
            configure = getattr(engine, "configure_deployment", None)
            if callable(configure):
                try:
                    configure(policy)
                except BaseException:
                    close = getattr(engine, "close", None)
                    if callable(close):
                        close()
                    raise
            identity = EngineIdentity(
                capsule_id=capsule_id,
                bundle_id=capsule.descriptor.bundle_id,
                plan_hash=capsule.descriptor.plan_hash,
                model=capsule.descriptor.model,
            )
            instance = HostedEngineInstance(
                identity=identity,
                policy=policy,
                engine=engine,
                on_close=lambda _capsule_id: self._remove(capsule_id, generation),
                trace_sink=self._trace_sink,
                generation=generation,
            )
            with self._lock:
                if self._closed:
                    instance.close()
                    raise RuntimeContractError("runtime host closed while loading")
                self._instances[resident_key] = instance
            return instance
        finally:
            with self._lock:
                self._loading.discard(resident_key)

    def get(self, capsule_id: str) -> HostedEngineInstance:
        with self._lock:
            default = self._instances.get(
                (capsule_id, DEFAULT_DEPLOYMENT_GENERATION)
            )
            if default is not None:
                return default
            matches = tuple(
                instance
                for (resident_capsule_id, _generation), instance in self._instances.items()
                if resident_capsule_id == capsule_id
            )
        if len(matches) == 1:
            return matches[0]
        if not matches:
            raise RuntimeContractError(f"Capsule is not loaded: {capsule_id}")
        raise RuntimeContractError(
            "Capsule has multiple loaded generations; use get_generation: "
            + capsule_id
        )

    def get_generation(
        self,
        capsule_id: str,
        generation: str,
    ) -> HostedEngineInstance:
        generation = _deployment_generation(generation)
        with self._lock:
            try:
                return self._instances[(capsule_id, generation)]
            except KeyError as exc:
                raise RuntimeContractError(
                    f"Capsule generation is not loaded: {capsule_id} ({generation})"
                ) from exc

    def loaded_identities(self) -> tuple[EngineIdentity, ...]:
        with self._lock:
            return tuple(
                instance.identity for _, instance in sorted(self._instances.items())
            )

    def loaded_generations(self) -> tuple[tuple[str, str], ...]:
        with self._lock:
            return tuple(sorted(self._instances))

    def health_snapshot(self) -> HostHealthSnapshot:
        with self._lock:
            live = not self._closed
            instances = tuple(
                instance for _, instance in sorted(self._instances.items())
            )
        engines = tuple(instance.snapshot() for instance in instances)
        return HostHealthSnapshot(
            live=live,
            engines=engines,
        )

    def prometheus_metrics(self) -> str:
        return render_prometheus(self.health_snapshot())

    def unload(self, capsule_id: str, timeout_ms: int | None = None) -> bool:
        try:
            instance = self.get(capsule_id)
        except RuntimeContractError:
            return False
        instance.drain(timeout_ms)
        instance.close()
        return True

    def unload_generation(
        self,
        capsule_id: str,
        generation: str,
        timeout_ms: int | None = None,
    ) -> bool:
        try:
            instance = self.get_generation(capsule_id, generation)
        except RuntimeContractError:
            return False
        instance.drain(timeout_ms)
        instance.close()
        return True

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            instances = tuple(self._instances.values())
        for instance in instances:
            instance.close()

    def _remove(self, capsule_id: str, generation: str) -> None:
        with self._lock:
            self._instances.pop((capsule_id, generation), None)
