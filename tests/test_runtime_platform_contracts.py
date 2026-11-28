from __future__ import annotations

from dataclasses import replace

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from enginetailor.artifacts import (
    CapsuleCatalogEntry,
    CapsuleContractError,
    CapsuleDescriptor,
    CapsuleStatus,
    SupplyChainStatement,
    WheelhouseLock,
    sign_supply_chain_statement,
)
from enginetailor.artifacts.plugin_package import (
    PluginEntrypoint,
    PluginPackageManifest,
    sign_plugin_package_manifest,
)
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    ParallelExecutionPlan,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.plugin_sdk import PLUGIN_SDK_VERSION
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    ENGINE_PROVIDER_API,
    CapsuleLoadSpec,
    DeploymentPolicy,
    EngineLifecycle,
    FinishReason,
    GenerationCapabilities,
    GenerationRequest,
    InMemoryTraceSink,
    LoadedModelFamily,
    LocalRuntimeHost,
    ModelFamilyPlugin,
    OutputEvent,
    OutputOptions,
    PagedKVRuntime,
    RequestTraceEvent,
    RuntimeABI,
    RuntimeABIError,
    RuntimeContractError,
    SamplingParameters,
    StopConditions,
    StructuredOutput,
    TokenLogprob,
    TokenLogprobs,
    TraceBuffer,
    TracePhase,
    Usage,
    known_model_families,
    load_model_family,
    register_model_family_plugin,
)

_DIGEST = "a" * 64


def _capsule() -> CapsuleDescriptor:
    return CapsuleDescriptor(
        capsule_id="qwen3-4b-sm100-bf16-c16/" + _DIGEST,
        bundle_id="bundle-001",
        manifest_sha256=_DIGEST,
        qualification_receipt_sha256="b" * 64,
        plan_hash="c" * 64,
        runtime_abi=CURRENT_RUNTIME_ABI,
        model="Qwen3-4B",
        revision="0123456789abcdef",
        hardware="1x NVIDIA SM100",
        workload="OpenAI serving c16",
        precision="bf16",
        arch="qwen3",
        capacity=16,
        max_len=2048,
    )


def test_runtime_abi_is_fail_closed_and_minor_forward_compatible() -> None:
    host = RuntimeABI(name="enginetailor.runtime", major=1, minor=3)
    host.require_supports(RuntimeABI(name="enginetailor.runtime", major=1, minor=2))

    with pytest.raises(RuntimeABIError, match="incompatible"):
        host.require_supports(RuntimeABI(name="enginetailor.runtime", major=2, minor=0))
    with pytest.raises(RuntimeABIError, match="incompatible"):
        host.require_supports(RuntimeABI(name="enginetailor.runtime", major=1, minor=4))


def test_runtime_abi_and_deployment_policy_round_trip_strictly() -> None:
    assert RuntimeABI.from_dict(CURRENT_RUNTIME_ABI.to_dict()) == CURRENT_RUNTIME_ABI
    policy = DeploymentPolicy(
        max_queue_size=64,
        request_timeout_ms=15_000,
        drain_timeout_ms=45_000,
        priority_levels=4,
    )
    assert DeploymentPolicy.from_dict(policy.to_dict()) == policy

    with pytest.raises(RuntimeABIError, match="invalid schema"):
        RuntimeABI.from_dict({**CURRENT_RUNTIME_ABI.to_dict(), "future": True})
    with pytest.raises(RuntimeContractError, match="invalid schema"):
        DeploymentPolicy.from_dict({**policy.to_dict(), "kernel": "fast"})


def test_deployment_policy_rejects_unbounded_or_invalid_contracts() -> None:
    with pytest.raises(RuntimeContractError, match="max_queue_size"):
        DeploymentPolicy(max_queue_size=0)
    with pytest.raises(RuntimeContractError, match="request_timeout_ms"):
        DeploymentPolicy(request_timeout_ms=-1)
    with pytest.raises(RuntimeContractError, match="priority_levels"):
        DeploymentPolicy(priority_levels=True)


def test_capsule_and_catalog_contracts_round_trip() -> None:
    capsule = _capsule()
    assert CapsuleDescriptor.from_dict(capsule.to_dict()) == capsule

    entry = CapsuleCatalogEntry(
        descriptor=capsule,
        status=CapsuleStatus.QUALIFIED,
        uri="oci://registry.example/enginetailor/qwen3@sha256:" + _DIGEST,
        aliases=("qwen3-sm100-c16",),
    )
    assert CapsuleCatalogEntry.from_dict(entry.to_dict()) == entry


def test_capsule_contract_rejects_tampering_and_catalog_ambiguity() -> None:
    capsule = _capsule()
    with pytest.raises(CapsuleContractError, match="SHA-256"):
        replace(capsule, plan_hash="NOT-A-DIGEST")
    with pytest.raises(CapsuleContractError, match="sorted and unique"):
        CapsuleCatalogEntry(
            descriptor=capsule,
            status=CapsuleStatus.PRODUCTION,
            uri="file:///srv/enginetailor/qwen3",
            aliases=("stable", "stable"),
        )


def test_capsule_reader_rejects_unknown_fields() -> None:
    value = _capsule().to_dict()
    value["search_history"] = []
    with pytest.raises(CapsuleContractError, match="invalid schema"):
        CapsuleDescriptor.from_dict(value)


def _load_spec():
    target = TargetSpec(
        model="Qwen3-4B",
        revision="0123456789abcdef",
        hardware="1x NVIDIA SM100",
        workload="OpenAI serving c16",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=16,
        max_len=2048,
        served_model_name="qwen3",
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "bf16"}),
    )
    descriptor = replace(_capsule(), plan_hash=plan.plan_hash)
    return CapsuleLoadSpec(
        descriptor=descriptor,
        execution_plan=plan,
        model_dir="/models/Qwen3-4B",
    )


def _tp2_load_spec() -> CapsuleLoadSpec:
    target = TargetSpec(
        model="Qwen3-4B",
        revision="0123456789abcdef",
        hardware="2x NVIDIA SM100",
        workload="OpenAI serving c16 TP2",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=16,
        max_len=2048,
        served_model_name="qwen3",
        accelerator_count=2,
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({"ENGINETAILOR_PREFILL_GEMM": "bf16"}),
        parallel=ParallelExecutionPlan(
            provider="sglang",
            world_size=2,
            tensor_parallel_size=2,
            collective_backend="nccl",
        ),
    )
    descriptor = replace(
        _capsule(),
        capsule_id="qwen3-4b-sm100-bf16-c16-tp2/" + _DIGEST,
        plan_hash=plan.plan_hash,
        hardware=target.hardware,
        workload=target.workload,
    )
    return CapsuleLoadSpec(descriptor, plan, "/models/Qwen3-4B")


def test_local_runtime_host_verifies_capsule_and_owns_lifecycle() -> None:
    calls: list[object] = []

    class FakeEngine:
        def cancel(self, request_id: str) -> bool:
            calls.append(("cancel", request_id))
            return True

        def drain(self, timeout_ms: int) -> None:
            calls.append(("drain", timeout_ms))

        def close(self) -> None:
            calls.append("close")

    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: FakeEngine())
    policy = DeploymentPolicy(drain_timeout_ms=1234)
    instance = host.load(_load_spec(), policy)

    assert instance.state is EngineLifecycle.READY
    assert host.get(instance.identity.capsule_id) is instance
    assert instance.cancel("request-1")
    instance.drain()
    assert instance.state is EngineLifecycle.DRAINING
    instance.close()
    assert instance.state is EngineLifecycle.CLOSED
    assert calls == [("cancel", "request-1"), ("drain", 1234), "close"]
    assert host.loaded_identities() == ()
    instance.close()


def test_runtime_host_routes_plan_bound_tp2_to_registered_provider() -> None:
    calls = []

    class Provider:
        name = "sglang"
        api_version = ENGINE_PROVIDER_API

        def supports(self, plan):
            calls.append(("supports", plan.parallel))
            return (
                plan.parallel.world_size == 2
                and plan.parallel.tensor_parallel_size == 2
                and plan.parallel.collective_backend == "nccl"
            )

        def create(self, plan, model_dir):
            calls.append(("create", plan.plan_hash, model_dir))
            return object()

    host = LocalRuntimeHost(
        engine_factory=lambda *_args: calls.append(("local",)),
        engine_providers={"sglang": Provider()},
    )
    capsule = _tp2_load_spec()
    instance = host.load(capsule, DeploymentPolicy())
    assert calls == [
        ("supports", capsule.execution_plan.parallel),
        ("create", capsule.execution_plan.plan_hash, capsule.model_dir),
    ]
    instance.close()

    missing = LocalRuntimeHost(engine_factory=lambda *_args: calls.append(("local",)))
    with pytest.raises(RuntimeContractError, match="not registered"):
        missing.load(capsule, DeploymentPolicy())

    class RefusingProvider(Provider):
        def supports(self, plan):
            return False

    refusing = LocalRuntimeHost(engine_providers={"sglang": RefusingProvider()})
    with pytest.raises(RuntimeContractError, match="does not support"):
        refusing.load(capsule, DeploymentPolicy())


def test_runtime_host_keeps_per_capsule_provider_versions_isolated(
    tmp_path,
    monkeypatch,
) -> None:
    created: list[str] = []

    class Engine:
        def __init__(self, version: str) -> None:
            self.version = version

    class Provider:
        name = "sglang"
        api_version = ENGINE_PROVIDER_API

        def __init__(self, version: str) -> None:
            self.version = version

        def supports(self, _plan):
            return True

        def create(self, _plan, _model_dir):
            created.append(self.version)
            return Engine(self.version)

    providers = {version: Provider(version) for version in ("1.0", "2.0")}

    class ModelPlan:
        arch = "qwen3"

    class Bootstrap:
        def __init__(self, version: str) -> None:
            self.model_plan = ModelPlan()
            self.engine_provider = providers[version]

    monkeypatch.setattr(
        "enginetailor.plugin_sdk.discover_plugin_package",
        lambda signed, **_kwargs: (signed.manifest.version,),
    )
    monkeypatch.setattr(
        "enginetailor.plugin_sdk.resolve_engine_provider_bootstrap",
        lambda discovered: Bootstrap(discovered[0]),
    )
    signer = Ed25519PrivateKey.generate()

    def packaged(version: str) -> CapsuleLoadSpec:
        wheelhouse = (tmp_path / f"provider-{version}").resolve()
        wheelhouse.mkdir()
        wheel = wheelhouse / f"fixture_provider-{version}-py3-none-any.whl"
        wheel.write_bytes(f"provider-{version}".encode())
        lock = WheelhouseLock.from_directory(wheelhouse)
        manifest = PluginPackageManifest(
            distribution="fixture-provider",
            version=version,
            sdk_version=PLUGIN_SDK_VERSION,
            runtime_abi=CURRENT_RUNTIME_ABI,
            dependency_lock=lock,
            wheel=lock.records[0],
            entrypoints=(
                PluginEntrypoint(
                    "engine_provider",
                    "sglang",
                    "fixture_provider",
                    "ENGINE_PROVIDER",
                ),
                PluginEntrypoint(
                    "model_plan",
                    "qwen3",
                    "fixture_provider",
                    "MODEL_PLAN",
                ),
            ),
        )
        signed = sign_plugin_package_manifest(
            manifest,
            key_id="provider-root",
            private_key=signer,
        )
        base = _tp2_load_spec()
        return replace(
            base,
            descriptor=replace(
                base.descriptor,
                capsule_id=f"provider-{version}/" + _DIGEST,
            ),
            provider_package=signed,
            provider_wheelhouse_dir=str(wheelhouse),
        )

    class StaticProvider(Provider):
        def create(self, _plan, _model_dir):
            raise AssertionError("static provider shadowed per-Capsule evidence")

    host = LocalRuntimeHost(
        provider_plugin_trust_store={"provider-root": signer.public_key()},
        engine_providers={"sglang": StaticProvider("static")},
    )
    first = host.load(packaged("1.0"), DeploymentPolicy())
    second = host.load(packaged("2.0"), DeploymentPolicy())

    assert first.engine.version == "1.0"
    assert second.engine.version == "2.0"
    assert created == ["1.0", "2.0"]
    first.close()
    second.close()


def test_local_runtime_host_binds_deployment_policy_into_engine() -> None:
    calls = []

    class FakeEngine:
        def configure_deployment(self, policy):
            calls.append(("configure", policy))

        def close(self):
            calls.append("close")

    policy = DeploymentPolicy(
        max_queue_size=7,
        request_timeout_ms=50,
        priority_levels=3,
    )
    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: FakeEngine())
    instance = host.load(_load_spec(), policy)
    assert calls == [("configure", policy)]
    instance.close()
    assert calls == [("configure", policy), "close"]


def test_local_runtime_host_fails_closed_before_engine_construction() -> None:
    capsule = _load_spec()
    incompatible = replace(
        capsule.descriptor,
        runtime_abi=RuntimeABI(name="enginetailor.runtime", major=2, minor=0),
    )
    calls = []
    host = LocalRuntimeHost(engine_factory=lambda *_args: calls.append(True))

    with pytest.raises(RuntimeABIError, match="incompatible"):
        host.load(replace(capsule, descriptor=incompatible), DeploymentPolicy())
    assert calls == []

    with pytest.raises(RuntimeContractError, match="differs"):
        replace(
            capsule,
            descriptor=replace(capsule.descriptor, capacity=8),
        )


def test_runtime_host_verifies_signed_capsule_before_engine_construction(
    tmp_path,
) -> None:
    capsule = _load_spec()
    wheelhouse = (tmp_path / "wheelhouse").resolve()
    wheelhouse.mkdir()
    private = Ed25519PrivateKey.generate()
    statement = SupplyChainStatement(
        capsule.descriptor,
        WheelhouseLock.from_directory(wheelhouse),
        "sha256:" + "f" * 64,
    )
    signed = sign_supply_chain_statement(
        statement, key_id="release", private_key=private
    )
    signed_capsule = replace(
        capsule,
        supply_chain=signed,
        wheelhouse_dir=str(wheelhouse),
    )
    calls = []
    host = LocalRuntimeHost(
        engine_factory=lambda *_args: calls.append("constructed") or object(),
        supply_chain_trust_store={"release": private.public_key()},
        require_signed_capsules=True,
    )
    instance = host.load(signed_capsule, DeploymentPolicy())
    assert calls == ["constructed"]
    instance.close()

    rejected_calls = []
    rejecting = LocalRuntimeHost(
        engine_factory=lambda *_args: rejected_calls.append(True),
        supply_chain_trust_store={"release": Ed25519PrivateKey.generate().public_key()},
        require_signed_capsules=True,
    )
    with pytest.raises(RuntimeContractError, match="supply-chain verification"):
        rejecting.load(signed_capsule, DeploymentPolicy())
    assert rejected_calls == []

    with pytest.raises(RuntimeContractError, match="signed Capsule is required"):
        host.load(capsule, DeploymentPolicy())


def test_protocol_independent_request_and_output_contracts() -> None:
    request = GenerationRequest(
        request_id="request-1",
        prompt="Hello",
        max_tokens=8,
        priority=2,
    )
    event = OutputEvent(
        request_id=request.request_id,
        index=0,
        text=" world",
        finish_reason=FinishReason.STOP,
    )

    assert event.finish_reason is FinishReason.STOP
    with pytest.raises(RuntimeContractError, match="max_tokens"):
        replace(request, max_tokens=0)
    with pytest.raises(RuntimeContractError, match="finish_reason"):
        replace(event, finish_reason="stop")


def test_generation_feature_contracts_are_immutable_and_strict() -> None:
    sampling = SamplingParameters(temperature=0.7, top_p=0.9, top_k=20, seed=7)
    stop = StopConditions(token_ids=(2, 3), text=("DONE",))
    structured = StructuredOutput("json_schema", '{"type":"object"}')
    output = OutputOptions(
        top_logprobs=2,
        include_usage=True,
        structured=structured,
    )
    request = GenerationRequest(
        "advanced",
        "prompt",
        4,
        sampling=sampling,
        stop=stop,
        output=output,
        tenant_id="tenant-a",
        trace_id="trace-a",
    )
    selected = TokenLogprob(7, " token", -0.1)
    event = OutputEvent(
        "advanced",
        0,
        " token",
        FinishReason.STOP,
        token_id=7,
        logprobs=TokenLogprobs(selected, (TokenLogprob(8, " alt", -1.5),)),
        usage=Usage(3, 1, cached_prompt_tokens=2),
        trace_id="trace-a",
    )

    assert not request.legacy_greedy_compatible
    assert event.usage.total_tokens == 4
    with pytest.raises(RuntimeContractError, match="top_p"):
        replace(sampling, top_p=0)
    with pytest.raises(RuntimeContractError, match="unique"):
        StopConditions(token_ids=(2, 2))
    with pytest.raises(RuntimeContractError, match="invalid"):
        StructuredOutput("json_schema", "not-json")
    with pytest.raises(RuntimeContractError, match="terminal"):
        replace(event, finish_reason=None)


def test_generation_contract_wire_schemas_round_trip_and_fail_closed() -> None:
    request = GenerationRequest(
        "wire-request",
        "prompt",
        4,
        priority=1,
        sampling=SamplingParameters(temperature=0.7, top_p=0.9, top_k=20, seed=7),
        stop=StopConditions(token_ids=(2, 3), text=("DONE",)),
        output=OutputOptions(
            top_logprobs=2,
            include_usage=True,
            structured=StructuredOutput("json_schema", '{"type":"object"}'),
        ),
        tenant_id="tenant-a",
        trace_id="trace-a",
    )
    event = OutputEvent(
        request.request_id,
        3,
        " token",
        FinishReason.STOP,
        token_id=7,
        logprobs=TokenLogprobs(
            TokenLogprob(7, " token", -0.1),
            (TokenLogprob(8, " alt", -1.5),),
        ),
        usage=Usage(3, 1, cached_prompt_tokens=2),
        trace_id=request.trace_id,
    )

    assert GenerationRequest.from_dict(request.to_dict()) == request
    assert OutputEvent.from_dict(event.to_dict()) == event
    assert event.to_dict()["usage"]["total_tokens"] == 4

    with pytest.raises(RuntimeContractError, match="invalid schema"):
        GenerationRequest.from_dict({**request.to_dict(), "http_header": "secret"})
    invalid_usage = event.to_dict()
    invalid_usage["usage"]["total_tokens"] = 99
    with pytest.raises(RuntimeContractError, match="inconsistent"):
        OutputEvent.from_dict(invalid_usage)


def test_runtime_host_fails_closed_or_routes_native_generation_contract() -> None:
    class LegacyEngine:
        cbatch = None

        def generate_tokens(self, _prompt, _max_tokens):
            yield "ignored", "stop"

    legacy_host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: LegacyEngine()
    )
    legacy = legacy_host.load(_load_spec(), DeploymentPolicy())
    advanced = GenerationRequest(
        "advanced",
        "prompt",
        1,
        sampling=SamplingParameters(temperature=0.5, seed=1),
    )
    with pytest.raises(RuntimeContractError, match="advanced generation options"):
        list(legacy.generate(advanced))
    legacy_host.close()

    class NativeEngine:
        cbatch = None
        generation_capabilities = GenerationCapabilities(sampling=True)

        def generate_request(self, request):
            yield OutputEvent(
                request.request_id,
                0,
                "native",
                FinishReason.STOP,
                token_id=4,
                usage=Usage(1, 1),
                trace_id=request.trace_id,
            )

    native_host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: NativeEngine()
    )
    native = native_host.load(_load_spec(), DeploymentPolicy())
    request = replace(advanced, request_id="native", trace_id="trace-native")
    events = list(native.generate(request))
    assert events[0].token_id == 4
    assert events[0].trace_id == "trace-native"
    native_host.close()


def test_runtime_host_requires_exact_native_generation_capabilities() -> None:
    class UndeclaredNativeEngine:
        cbatch = None

        def generate_request(self, request):
            yield OutputEvent(request.request_id, 0, "ignored", FinishReason.STOP)

    host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: UndeclaredNativeEngine()
    )
    instance = host.load(_load_spec(), DeploymentPolicy())
    advanced = GenerationRequest(
        "structured",
        "prompt",
        1,
        output=OutputOptions(
            structured=StructuredOutput("json_object", "{}"),
        ),
    )
    with pytest.raises(RuntimeContractError, match="explicit GenerationCapabilities"):
        list(instance.generate(advanced))
    host.close()

    class PartialNativeEngine(UndeclaredNativeEngine):
        generation_capabilities = GenerationCapabilities(
            sampling=True,
            structured_output_kinds=frozenset({"grammar"}),
        )

    host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: PartialNativeEngine()
    )
    instance = host.load(_load_spec(), DeploymentPolicy())
    with pytest.raises(RuntimeContractError, match="structured_output:json_object"):
        list(instance.generate(advanced))
    host.close()


def test_host_normalizes_generation_and_cancellation_without_http() -> None:
    paged_kv = PagedKVRuntime(total_pages=2, page_size=4)

    class FakeEngine:
        cbatch = None

        def generate_tokens(self, _prompt: str, _max_tokens: int):
            paged_kv.create("backend-request")
            paged_kv.append("backend-request", 2)
            try:
                yield " first", None
                yield " second", None
                yield " done", "stop"
            finally:
                paged_kv.release("backend-request")

    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: FakeEngine())
    instance = host.load(_load_spec(), DeploymentPolicy(priority_levels=2))
    stream = instance.generate(
        GenerationRequest(
            request_id="request-generate",
            prompt="Hello",
            max_tokens=3,
            priority=1,
        )
    )

    first = next(stream)
    assert first == OutputEvent(
        request_id="request-generate",
        index=0,
        text=" first",
    )
    assert instance.cancel("request-generate")
    assert list(stream) == [
        OutputEvent(
            request_id="request-generate",
            index=1,
            text="",
            finish_reason=FinishReason.CANCELLED,
        )
    ]
    assert not instance.cancel("request-generate")
    assert paged_kv.pool.free_pages == paged_kv.pool.total_pages
    paged_kv.assert_consistent()

    with pytest.raises(RuntimeContractError, match="priority"):
        instance.generate(
            GenerationRequest(
                request_id="bad-priority",
                prompt="Hello",
                max_tokens=1,
                priority=2,
            )
        )


def test_host_reclaims_paged_kv_on_normal_end_and_consumer_close() -> None:
    paged_kv = PagedKVRuntime(total_pages=2, page_size=4)

    class FakeEngine:
        cbatch = None

        def generate_tokens(self, prompt: str, _max_tokens: int):
            paged_kv.create(prompt)
            paged_kv.append(prompt, 2)
            try:
                yield " first", None
                yield " done", "stop"
            finally:
                paged_kv.release(prompt)

    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: FakeEngine())
    instance = host.load(_load_spec(), DeploymentPolicy())

    completed = instance.generate(
        GenerationRequest(request_id="normal", prompt="normal", max_tokens=2)
    )
    assert list(completed)[-1].finish_reason is FinishReason.STOP
    assert paged_kv.pool.free_pages == paged_kv.pool.total_pages

    abandoned = instance.generate(
        GenerationRequest(request_id="abandoned", prompt="abandoned", max_tokens=2)
    )
    assert next(abandoned).text == " first"
    abandoned.close()
    assert paged_kv.pool.free_pages == paged_kv.pool.total_pages
    paged_kv.assert_consistent()


def test_runtime_snapshot_prometheus_and_trace_lifecycle() -> None:
    class FakeEngine:
        cbatch = None

        def generate_tokens(self, _prompt: str, _max_tokens: int):
            yield " first", None
            yield " done", "stop"

    trace_sink = InMemoryTraceSink()
    host = LocalRuntimeHost(
        engine_factory=lambda _plan, _model_dir: FakeEngine(),
        trace_sink=trace_sink,
    )
    instance = host.load(_load_spec(), DeploymentPolicy())
    initial = instance.snapshot()
    assert initial.live and initial.ready
    assert initial.active_requests == 0

    stream = instance.generate(
        GenerationRequest(
            request_id="observed",
            prompt="Hello",
            max_tokens=2,
            trace_id="trace-observed",
        )
    )
    assert instance.snapshot().active_requests == 1
    assert next(stream).text == " first"
    assert [event.phase for event in instance.trace_events("trace-observed")] == [
        TracePhase.ACCEPTED,
        TracePhase.OUTPUT,
    ]
    stream.close()
    assert instance.snapshot().active_requests == 0
    assert instance.trace_events("trace-observed")[-1].phase is TracePhase.ABANDONED
    public_events = trace_sink.snapshot("trace-observed")
    assert all(isinstance(event, RequestTraceEvent) for event in public_events)
    assert [event.phase for event in public_events] == [
        TracePhase.ACCEPTED,
        TracePhase.OUTPUT,
        TracePhase.ABANDONED,
    ]
    assert {event.capsule_id for event in public_events} == {
        instance.identity.capsule_id
    }
    assert public_events[1].output_index == 0
    assert public_events[-1].output_index is None
    exposition = instance.prometheus_metrics()
    assert "enginetailor_runtime_live{" in exposition
    assert "enginetailor_runtime_active_requests{" in exposition

    instance.drain()
    draining = instance.snapshot()
    assert draining.live and not draining.ready
    instance.close()
    closed = instance.snapshot()
    assert not closed.live and not closed.ready


def test_runtime_close_before_first_output_releases_admitted_request() -> None:
    class FakeEngine:
        cbatch = None

        def generate_tokens(self, _prompt: str, _max_tokens: int):
            yield "must-not-run", "stop"

    host = LocalRuntimeHost(engine_factory=lambda *_args: FakeEngine())
    instance = host.load(_load_spec(), DeploymentPolicy())
    stream = instance.generate(GenerationRequest("unstarted", "Hello", 1))
    assert instance.snapshot().active_requests == 1
    stream.close()
    assert instance.snapshot().active_requests == 0
    assert instance.trace_events()[-1].phase is TracePhase.ABANDONED
    instance.drain()
    instance.close()


def test_trace_buffer_is_bounded_and_filterable() -> None:
    traces = TraceBuffer(capacity=2)
    traces.record(request_id="a", trace_id="trace-a", phase=TracePhase.ACCEPTED)
    traces.record(request_id="b", trace_id="trace-b", phase=TracePhase.ACCEPTED)
    traces.record(
        request_id="b",
        trace_id="trace-b",
        phase=TracePhase.TERMINAL,
        output_index=0,
        finish_reason="stop",
    )
    assert [event.sequence for event in traces.snapshot()] == [1, 2]
    assert len(traces.snapshot("trace-b")) == 2


def test_model_family_plugins_share_one_executable_conformance_boundary() -> None:
    class FakePlugin:
        def __init__(self, name: str, eos_token: int) -> None:
            self.name = name
            self.eos_token = eos_token

        def load(self, cfg, weights, device, execution_plan):
            assert (cfg, weights, device, execution_plan) == (
                "cfg",
                "weights",
                "cuda",
                None,
            )
            return LoadedModelFamily(
                model={"family": self.name},
                eos_token_ids=frozenset({self.eos_token}),
            )

    plugins = (
        FakePlugin("test-qwen-contract", 101),
        FakePlugin("test-llama-contract", 202),
    )
    for plugin in plugins:
        assert isinstance(plugin, ModelFamilyPlugin)
        register_model_family_plugin(plugin)
        loaded = load_model_family(
            plugin.name,
            "cfg",
            "weights",
            "cuda",
        )
        assert loaded.model == {"family": plugin.name}
        assert loaded.eos_token_ids == frozenset({plugin.eos_token})

    assert {plugin.name for plugin in plugins} <= known_model_families()


def test_closed_runtime_host_rejects_new_capsules() -> None:
    host = LocalRuntimeHost(engine_factory=lambda _plan, _model_dir: object())
    host.close()
    with pytest.raises(RuntimeContractError, match="closed"):
        host.load(_load_spec(), DeploymentPolicy())
