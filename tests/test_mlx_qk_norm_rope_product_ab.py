"""Protocol tests for the sole Q/K norm-RoPE product discriminator."""

from __future__ import annotations

from argparse import Namespace
import queue
from types import SimpleNamespace

import pytest

from scripts import mlx_qk_norm_rope_product_ab as product


def _args(**overrides):
    values = {
        "mode": "campaign",
        "accepted_variant": product.EXPECTED_ACCEPTED_VARIANT,
        "candidate_variant": product.EXPECTED_CANDIDATE_VARIANT,
        "model": product.EXPECTED_MODEL,
        "revision": product.EXPECTED_REVISION,
        "prompt_tokens": product.EXPECTED_PROMPT_TOKENS,
        "steps": product.EXPECTED_STEPS,
        "max_context": product.EXPECTED_MAX_CONTEXT,
        "output": None,
        "diagnostic_output": None,
    }
    values.update(overrides)
    return Namespace(**values)


def _sample(post_first, *, ttft=100.0, e2e=1200.0):
    return {
        "output_tokens": 128,
        "post_first_tokens": 127,
        "time_to_first_token_ms": ttft,
        "post_first_token_ms": post_first * 127,
        "post_first_ms_per_token": post_first,
        "post_first_tokens_per_second": 1000.0 / post_first,
        "end_to_end_ms": e2e,
        "end_to_end_tokens_per_second": 128000.0 / e2e,
    }


def _timed_requests(a_values, b_values, *, ttft_b=100.0, e2e_b=1200.0):
    a_iter, b_iter = iter(a_values), iter(b_values)
    records = []
    global_index = 4
    for block_index, order in enumerate(product.BLOCK_ORDERS):
        for position, arm in enumerate(order):
            value = next(a_iter if arm == "A" else b_iter)
            records.append(
                {
                    "phase": "timed",
                    "global_request_index": global_index,
                    "block_index": block_index,
                    "position": position,
                    "order": order,
                    "arm": arm,
                    "request_id": f"r-{global_index}",
                    "sample": _sample(
                        value,
                        ttft=100.0 if arm == "A" else ttft_b,
                        e2e=1200.0 if arm == "A" else e2e_b,
                    ),
                }
            )
            global_index += 1
    return records


def test_frozen_schedule_and_product_summary_pass():
    assert product.WARMUP_ORDER == "ABBA"
    assert product.BLOCK_ORDERS == (
        "ABBA",
        "BAAB",
        "ABBA",
        "BAAB",
        "ABBA",
        "BAAB",
    )
    result = product.summarize_product_samples(
        _timed_requests([10.0] * 12, [9.0] * 12)
    )
    assert result["win"] is True
    assert result["comparison"][
        "candidate_over_accepted_post_first_ms_per_token_ratio"
    ] == pytest.approx(0.9)
    assert result["comparison"]["block_ratio_population_cv"] == 0.0
    assert len(result["blocks"]) == 6
    assert all(
        block["comparison"]["candidate_minus_accepted_ms_per_token"] < 0
        for block in result["blocks"]
    )


@pytest.mark.parametrize(
    "requests,failed_check",
    [
        (
            _timed_requests([10.0] * 12, [9.6] * 12),
            "headline_ratio_at_most_0_950",
        ),
        (
            _timed_requests([10.0] * 12, [9.0] * 10 + [10.1, 10.1]),
            "all_six_block_effects_negative",
        ),
        (
            _timed_requests([10.0] * 12, [9.0] * 12, ttft_b=104.0),
            "ttft_regression_at_most_0_03",
        ),
        (
            _timed_requests([10.0] * 12, [9.0] * 12, e2e_b=1240.0),
            "request_e2e_regression_at_most_0_03",
        ),
    ],
)
def test_every_product_guardrail_can_stop(requests, failed_check):
    result = product.summarize_product_samples(requests)
    assert result["win"] is False
    assert result["checks"][failed_check] is False


def test_product_summary_rejects_missing_or_reordered_raw_requests():
    requests = _timed_requests([10.0] * 12, [9.0] * 12)
    with pytest.raises(ValueError, match="24"):
        product.summarize_product_samples(requests[:-1])
    requests[0] = {**requests[0], "arm": "B"}
    with pytest.raises(ValueError, match="schedule position"):
        product.summarize_product_samples(requests)


def test_child_environment_preserves_shipping_policy_and_exact_variant(monkeypatch):
    base = {
        product.POLICY_ENV: "poison",
        product.MAX_OPS_ENV: "4096",
        product.MAX_MB_ENV: "512",
        product.KILL_SWITCH_ENV: "0",
        "CUDA_VISIBLE_DEVICES": "0",
    }
    accepted = product.child_environment(
        base, product.EXPECTED_ACCEPTED_VARIANT
    )
    candidate = product.child_environment(
        base, product.EXPECTED_CANDIDATE_VARIANT
    )
    for env in (accepted, candidate):
        assert product.POLICY_ENV not in env
        assert product.MAX_OPS_ENV not in env
        assert product.MAX_MB_ENV not in env
        assert env["CUDA_VISIBLE_DEVICES"] == "0"
    assert product.KILL_SWITCH_ENV not in accepted
    assert candidate[product.KILL_SWITCH_ENV] == "1"
    with pytest.raises(ValueError, match="unknown variant"):
        product.child_environment(base, "other")


def test_hidden_child_command_is_exact_and_preimport():
    command = product._child_command(
        _args(),
        kind="product",
        variant=product.EXPECTED_CANDIDATE_VARIANT,
        arm="B",
    )
    assert command[1:3] == [
        "-m",
        "scripts.mlx_qk_norm_rope_product_ab",
    ]
    assert command[command.index("--_variant") + 1] == (
        product.EXPECTED_CANDIDATE_VARIANT
    )
    original = product.sys.modules.get("mlx")
    product.sys.modules["mlx"] = object()
    try:
        with pytest.raises(RuntimeError, match="before explicit"):
            product._assert_no_mlx_imported()
    finally:
        if original is None:
            product.sys.modules.pop("mlx", None)
        else:
            product.sys.modules["mlx"] = original


class _FakeChild:
    events = []
    instances = []
    fail_arm = None

    def __init__(self, *, args, arm, variant):
        self.arm = arm
        self.variant = variant
        self.request_count = 0
        self.aborted = False
        self.transcript = product.ChildTranscript(
            arm=arm,
            variant=variant,
            command=["fake", arm],
            environment={"variant": variant},
            raw_stdout=[f"ready-{arm}"],
            raw_stderr=[],
        )
        self.__class__.instances.append(self)

    def receive(self, expected_type):
        assert expected_type == "ready"
        self.__class__.events.append(("ready", self.arm))
        return {
            "type": "ready",
            "arm": self.arm,
            "variant": self.variant,
            "model_load_count": 1,
            "load_seconds": 1.0,
            "memory_after_load": {"active_bytes": 100},
        }

    def send(self, command, expected_type):
        self.__class__.events.append((command["cmd"], self.arm, command))
        if command["cmd"] == "run":
            self.request_count += 1
            if self.__class__.fail_arm == self.arm:
                raise product.ProtocolError("synthetic child crash")
            value = 10.0 if self.arm == "A" else 9.0
            return {"type": "sample", "sample": _sample(value)}
        if command["cmd"] == "reset_peak":
            return {"type": "peak_reset"}
        if command["cmd"] == "stats":
            return {
                "type": "stats",
                "peak_memory_bytes": 200,
                "memory": {"active_bytes": 100},
            }
        raise AssertionError(command)

    def close(self):
        self.transcript.exit_status = 0
        self.__class__.events.append(("close", self.arm))
        return {"type": "closed", "model_load_count": 1}

    def abort(self):
        self.aborted = True
        self.transcript.exit_status = -15


@pytest.fixture
def fake_children():
    _FakeChild.events = []
    _FakeChild.instances = []
    _FakeChild.fail_arm = None
    yield
    _FakeChild.events = []
    _FakeChild.instances = []
    _FakeChild.fail_arm = None


def test_protocol_loads_once_runs_serial_and_retains_every_raw_sample(fake_children):
    record = product.run_product_protocol(_args(), child_factory=_FakeChild)
    assert [child.arm for child in _FakeChild.instances] == ["A", "B"]
    run_events = [event for event in _FakeChild.events if event[0] == "run"]
    assert "".join(event[1] for event in run_events) == (
        product.WARMUP_ORDER + "".join(product.BLOCK_ORDERS)
    )
    assert len(record["warmup_requests"]) == 4
    assert len(record["timed_requests"]) == 24
    assert record["summary"]["win"] is True
    assert record["combined_residency_disclosure"][
        "combined_active_bytes_after_load"
    ] == 200
    assert record["children"]["A"]["transcript"]["raw_stdout"] == ["ready-A"]


def test_child_failure_aborts_both_without_restart_or_retry(fake_children):
    _FakeChild.fail_arm = "B"
    with pytest.raises(product.ProtocolError, match="synthetic child crash"):
        product.run_product_protocol(_args(), child_factory=_FakeChild)
    assert len(_FakeChild.instances) == 2
    assert all(child.aborted for child in _FakeChild.instances)
    assert _FakeChild.instances[1].request_count == 1


def test_malformed_error_and_timeout_fail_closed():
    with pytest.raises(product.ProtocolError, match="malformed child JSON"):
        product._json_message("not-json")
    with pytest.raises(product.ProtocolError, match="child reported"):
        product._json_message(
            '{"type":"error","error_type":"Boom","detail":"bad"}'
        )
    child = product.ProductChild.__new__(product.ProductChild)
    child.arm = "A"
    child.timeout_seconds = 0.001
    child._messages = queue.Queue()
    child.process = SimpleNamespace(poll=lambda: None)
    with pytest.raises(product.ProtocolError, match="timed out"):
        child.receive("ready")


def _mechanism_summaries():
    accepted = {
        "dispatch_count": 1046,
        "kernel_counts": {
            "affine_qmv_fast_bfloat16": 169,
            "sdpa_vector_bfloat16": 28,
            "gg2_copybfloat16bfloat16": 168,
        },
        "dispatch_signature_counts": [],
    }
    candidate_summary = {
        "dispatch_count": 626,
        "kernel_counts": {
            product.RUNTIME_CUSTOM_KERNEL: 28,
            "affine_qmv_fast_bfloat16": 169,
            "sdpa_vector_bfloat16": 28,
            "gg2_copybfloat16bfloat16": 56,
            "v_copybfloat16float32": 57,
            "v_Squarefloat32float32": 57,
            "row_reduce_looped_1_reduce_sumfloat32": 57,
        },
        "dispatch_signature_counts": [
            {
                "kernel": product.RUNTIME_CUSTOM_KERNEL,
                "grid": [6144, 1, 1],
                "threads_per_threadgroup": [256, 1, 1],
                "count": 28,
            }
        ],
    }
    return accepted, candidate_summary


def test_mechanism_requires_exact_counts_geometry_and_old_grid_absence():
    accepted, candidate_summary = _mechanism_summaries()
    result = product.evaluate_mechanism(
        {"A": accepted, "B": candidate_summary}
    )
    assert result["pass"] is True
    assert all(result["checks"].values())

    for mutation, failed_check in (
        ({"dispatch_count": 627}, "candidate_dispatch_count_exact_626"),
        (
            {
                "kernel_counts": {
                    **candidate_summary["kernel_counts"],
                    product.RUNTIME_CUSTOM_KERNEL: 27,
                }
            },
            "candidate_has_exactly_28_custom_calls",
        ),
        (
            {"kernel_counts": {**candidate_summary["kernel_counts"], "gg2_copybfloat16bfloat16": 57}},
            "candidate_preserves_56_kv_copy",
        ),
        (
            {"kernel_counts": {**candidate_summary["kernel_counts"], "gn1_Negativebfloat16bfloat16": 1}},
            "old_qk_rope_grids_absent",
        ),
    ):
        changed = {**candidate_summary, **mutation}
        observed = product.evaluate_mechanism({"A": accepted, "B": changed})
        assert observed["pass"] is False
        assert observed["checks"][failed_check] is False

    undecorated = {
        **candidate_summary,
        "kernel_counts": {
            **candidate_summary["kernel_counts"],
            product.RUNTIME_CUSTOM_KERNEL: 0,
            product.CUSTOM_KERNEL: 28,
        },
        "dispatch_signature_counts": [
            {
                **candidate_summary["dispatch_signature_counts"][0],
                "kernel": product.CUSTOM_KERNEL,
            }
        ],
    }
    observed = product.evaluate_mechanism({"A": accepted, "B": undecorated})
    assert observed["pass"] is False
    assert (
        observed["checks"]["candidate_has_exactly_28_custom_calls"] is False
    )


def test_campaign_preflight_refuses_drift_and_existing_artifacts(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    output = tmp_path / "product.json"
    diagnostic = tmp_path / "mechanism.json"
    args = _args(output=output, diagnostic_output=diagnostic)
    product._validate_campaign_args(args)
    output.write_text("already exists")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        product._validate_campaign_args(args)
    output.unlink()
    with pytest.raises(ValueError, match="contract drifted"):
        product._validate_campaign_args(
            _args(
                accepted_variant=product.EXPECTED_CANDIDATE_VARIANT,
                output=output,
                diagnostic_output=diagnostic,
            )
        )
