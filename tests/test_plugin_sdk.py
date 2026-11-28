from __future__ import annotations

import json
from dataclasses import dataclass

import torch

from enginetailor.artifacts import LocalCatalogStorage
from enginetailor.engine_plan import (
    CapabilitySnapshot,
    RuntimeOptions,
    ParallelExecutionPlan,
    TargetSpec,
    compile_execution_plan,
)
from enginetailor.plugin_sdk import (
    ENGINE_PROVIDER_API,
    PLUGIN_SDK_VERSION,
    AdmissionContext,
    AdmissionGrant,
    ConformanceReport,
    PluginConformanceError,
    PluginSDKDescriptor,
    check_admission_plugin,
    check_auth_plugin,
    check_catalog_storage_plugin,
    check_engine_provider_plugin,
    check_model_family_plugin,
    check_model_plan_plugin,
    check_paged_decode_plugin,
    check_structured_output_plugin,
    check_trace_lifecycle_plugin,
    check_trace_sink_plugin,
)
from enginetailor.runtime import (
    CURRENT_RUNTIME_ABI,
    FinishReason,
    InMemoryTraceSink,
    LoadedModelFamily,
    PagedDecodeConfig,
    Principal,
    RequestTraceEvent,
    StaticBearerAuth,
    StructuredOutput,
    TracePhase,
)


def test_public_sdk_descriptor_binds_runtime_abi() -> None:
    descriptor = PluginSDKDescriptor()
    assert descriptor.sdk_version == PLUGIN_SDK_VERSION
    assert descriptor.runtime_abi == CURRENT_RUNTIME_ABI
    try:
        PluginSDKDescriptor(sdk_version="enginetailor.plugin/2.0")
    except PluginConformanceError as exc:
        assert "unsupported" in str(exc)
    else:
        raise AssertionError("unsupported SDK descriptor did not fail closed")

    for report in (
        lambda: ConformanceReport("fixture", True, ("failure",)),
        lambda: ConformanceReport("fixture", False),
    ):
        try:
            report()
        except PluginConformanceError:
            pass
        else:
            raise AssertionError("inconsistent conformance report was accepted")


def test_model_and_auth_plugin_conformance_reports() -> None:
    class ModelPlugin:
        name = "fixture"

        def load(self, cfg, weights, device, execution_plan):
            assert (cfg, weights, device, execution_plan) == (1, 2, "cpu", None)
            return LoadedModelFamily(object(), frozenset({2}))

    model = check_model_family_plugin(ModelPlugin(), cfg=1, weights=2, device="cpu")
    model.require()

    principal = Principal("subject", ("tenant",), "tenant")
    auth = check_auth_plugin(
        StaticBearerAuth({"secret": principal}),
        valid_credential="Bearer secret",
        invalid_credential="Bearer wrong",
        expected=principal,
    )
    assert auth.passed

    class BrokenPlugin:
        name = "broken"

        def load(self, *_args):
            return object()

    failed = check_model_family_plugin(
        BrokenPlugin(), cfg=None, weights=None, device="cpu"
    )
    assert not failed.passed
    try:
        failed.require()
    except PluginConformanceError as exc:
        assert "LoadedModelFamily" in str(exc)
    else:
        raise AssertionError("failed conformance report did not raise")


def test_model_plan_plugin_conformance_round_trips_without_registration() -> None:
    @dataclass(frozen=True)
    class Plan:
        options: RuntimeOptions
        kind: str = "fixture_sdk_plan"

        def to_dict(self):
            return {"kind": self.kind, "runtime_options": self.options.to_dict()}

    class Plugin:
        arch = "fixture_sdk_plan"

        def compile(self, *, capabilities, options, precision):
            assert capabilities.device_kind == "cuda" and precision == "fp8"
            return Plan(options)

        def from_dict(self, value):
            assert set(value) == {"kind", "runtime_options"}
            return Plan(RuntimeOptions.from_dict(value["runtime_options"]))

    report = check_model_plan_plugin(
        Plugin(),
        capabilities=CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({}),
        precision="fp8",
    )
    report.require()

    class Broken(Plugin):
        arch = "different_kind"

    failed = check_model_plan_plugin(
        Broken(),
        capabilities=CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions.from_dict({}),
        precision="fp8",
    )
    assert not failed.passed and "kind differs" in failed.failures[0]


def test_paged_decode_and_trace_plugin_conformance() -> None:
    config = PagedDecodeConfig(
        device="cpu",
        dtype=torch.float32,
        num_qo_heads=1,
        num_kv_heads=1,
        head_dim=2,
        page_size=4,
        max_pages=2,
    )
    expected = torch.tensor([[1.0, 2.0]])

    class Backend:
        name = "fixture"

        def __init__(self, selected):
            self.config = selected

        def run(self, storage, layer, query, table, *, scale=None):
            assert (storage, layer, table, scale) == ("storage", 0, "table", None)
            return query.clone()

    report = check_paged_decode_plugin(
        "fixture",
        Backend,
        config=config,
        storage="storage",
        layer=0,
        query=expected,
        table="table",
        expected=expected,
    )
    report.require()

    event = RequestTraceEvent(
        capsule_id="capsule",
        request_id="request",
        phase=TracePhase.ADMITTED,
        timestamp_ns=1,
    )
    sink = InMemoryTraceSink()
    check_trace_sink_plugin(sink, event=event).require()
    assert sink.snapshot() == (event,)

    lifecycle = (
        RequestTraceEvent(
            capsule_id="capsule",
            request_id="lifecycle",
            phase=TracePhase.ACCEPTED,
            timestamp_ns=2,
            trace_id="trace-lifecycle",
        ),
        RequestTraceEvent(
            capsule_id="capsule",
            request_id="lifecycle",
            phase=TracePhase.OUTPUT,
            timestamp_ns=3,
            trace_id="trace-lifecycle",
            output_index=0,
        ),
        RequestTraceEvent(
            capsule_id="capsule",
            request_id="lifecycle",
            phase=TracePhase.TERMINAL,
            timestamp_ns=4,
            trace_id="trace-lifecycle",
            output_index=1,
            finish_reason=FinishReason.STOP,
        ),
    )
    check_trace_lifecycle_plugin(
        sink,
        events=lifecycle,
        snapshot=sink.snapshot,
    ).require()
    assert sink.snapshot()[-3:] == lifecycle


def test_admission_plugin_conformance_covers_failure_semantics() -> None:
    principal = Principal("subject", ("tenant",), "tenant")

    class RateLimiter:
        def allow(self, subject, tenant_id, cost):
            assert subject == "subject" and tenant_id == "tenant"
            return cost < 9

    report = check_admission_plugin(
        StaticBearerAuth({"secret": principal}),
        RateLimiter(),
        admitted=AdmissionContext("Bearer secret", "tenant", 1),
        expected=AdmissionGrant("subject", "tenant"),
        invalid_credential=AdmissionContext("Bearer wrong", "tenant", 1),
        forbidden_tenant=AdmissionContext("Bearer secret", "other", 1),
        rate_limited=AdmissionContext("Bearer secret", "tenant", 9),
    )
    report.require()

    class PermissiveLimiter:
        def allow(self, _subject, _tenant_id, _cost):
            return True

    failed = check_admission_plugin(
        StaticBearerAuth({"secret": principal}),
        PermissiveLimiter(),
        admitted=AdmissionContext("Bearer secret", "tenant", 1),
        expected=AdmissionGrant("subject", "tenant"),
        invalid_credential=AdmissionContext("Bearer wrong", "tenant", 1),
        forbidden_tenant=AdmissionContext("Bearer secret", "other", 1),
        rate_limited=AdmissionContext("Bearer secret", "tenant", 9),
    )
    assert not failed.passed and "rate-limited request" in failed.failures[0]

    class NonBooleanLimiter:
        def allow(self, _subject, _tenant_id, cost):
            return 1 if cost < 9 else 0

    malformed = check_admission_plugin(
        StaticBearerAuth({"secret": principal}),
        NonBooleanLimiter(),
        admitted=AdmissionContext("Bearer secret", "tenant", 1),
        expected=AdmissionGrant("subject", "tenant"),
        invalid_credential=AdmissionContext("Bearer wrong", "tenant", 1),
        forbidden_tenant=AdmissionContext("Bearer secret", "other", 1),
        rate_limited=AdmissionContext("Bearer secret", "tenant", 9),
    )
    assert not malformed.passed and "must return a boolean" in malformed.failures[0]


def test_trace_lifecycle_conformance_rejects_invalid_state_order() -> None:
    def event(
        phase,
        timestamp,
        *,
        output_index=None,
        finish_reason=None,
        error_type=None,
    ):
        return RequestTraceEvent(
            capsule_id="capsule",
            request_id="invalid-lifecycle",
            phase=phase,
            timestamp_ns=timestamp,
            trace_id="trace-invalid",
            output_index=output_index,
            finish_reason=finish_reason,
            error_type=error_type,
        )

    fixtures = (
        (
            event(TracePhase.ADMITTED, 1),
            event(TracePhase.TERMINAL, 2, output_index=0, finish_reason=FinishReason.STOP),
        ),
        (
            event(TracePhase.ACCEPTED, 1),
            event(TracePhase.ERROR, 2, error_type="RuntimeError"),
            event(
                TracePhase.TERMINAL,
                3,
                output_index=0,
                finish_reason=FinishReason.STOP,
            ),
        ),
        (
            event(TracePhase.ACCEPTED, 1),
            event(TracePhase.CANCEL_REQUESTED, 2),
            event(TracePhase.OUTPUT, 3, output_index=0),
            event(TracePhase.TERMINAL, 4, output_index=1, finish_reason=FinishReason.STOP),
        ),
    )
    for lifecycle in fixtures:
        sink = InMemoryTraceSink()
        report = check_trace_lifecycle_plugin(
            sink,
            events=lifecycle,
            snapshot=sink.snapshot,
        )
        assert not report.passed
        assert sink.snapshot() == ()


def test_structured_output_and_catalog_storage_plugin_conformance(tmp_path) -> None:
    specification = StructuredOutput("json_object", "{}")

    class Constraint:
        kind = "json_object"

        def allowed_token_ids(self, generated_token_ids, decoded_text):
            assert generated_token_ids == (1,) and decoded_text == "{"
            return frozenset({2, 3})

        def can_terminate(self, generated_token_ids, decoded_text):
            return decoded_text == '{"answer":1}'

        def validate_complete(self, decoded_text):
            value = json.loads(decoded_text)
            if not isinstance(value, dict) or "answer" not in value:
                raise ValueError("answer is required")

    class Compiler:
        name = "fixture-json"
        kinds = frozenset({"json_object"})

        def compile(self, selected, tokenizer):
            assert selected == specification and tokenizer == "tokenizer"
            return Constraint()

    report = check_structured_output_plugin(
        Compiler(),
        specification=specification,
        tokenizer="tokenizer",
        generated_token_ids=(1,),
        partial_text="{",
        complete_text='{"answer":1}',
        invalid_complete_text="{}",
    )
    report.require()

    storage = LocalCatalogStorage((tmp_path / "catalog").resolve())
    catalog_report = check_catalog_storage_plugin(storage)
    catalog_report.require()
    assert storage.load().revision == 1


def test_target_bound_engine_provider_conformance() -> None:
    target = TargetSpec(
        model="fixture",
        hardware="2x NVIDIA SM100",
        workload="serve TP2",
        arch="qwen3",
        precision="bf16",
        device_kind="cuda",
        capacity=2,
        max_len=128,
        accelerator_count=2,
    )
    plan = compile_execution_plan(
        target,
        CapabilitySnapshot(device_kind="cuda"),
        options=RuntimeOptions(),
        parallel=ParallelExecutionPlan(
            provider="sglang",
            world_size=2,
            tensor_parallel_size=2,
            collective_backend="nccl",
        ),
    )
    engine = object()

    class Provider:
        name = "sglang"
        api_version = ENGINE_PROVIDER_API

        def supports(self, selected):
            return selected == plan

        def create(self, selected, model_dir):
            assert selected == plan and model_dir == "/models/fixture"
            return engine

    report = check_engine_provider_plugin(
        Provider(),
        plan=plan,
        model_dir="/models/fixture",
        validate_engine=lambda observed: (
            observed is engine or (_ for _ in ()).throw(AssertionError("wrong engine"))
        ),
    )
    report.require()
