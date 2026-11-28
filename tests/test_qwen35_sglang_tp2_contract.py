from __future__ import annotations

import base64
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from enginetailor.models.qwen35 import bench_sglang_tp2 as bench
from enginetailor.models.qwen35 import capture_sglang_tp2_ncu as ncu_capture
from enginetailor.models.qwen35 import capture_sglang_tp2_profile as capture
from enginetailor.models.qwen35.sglang_tp2_contract import (
    BENCHMARK_ROUNDS,
    BENCHMARK_SERVER_CONTEXT_LENGTH,
    DECODE_BATCHES,
    DECODE_INPUT_LEN,
    DECODE_OUTPUT_LEN,
    PREFILL_LENGTHS,
    PREFILL_OUTPUT_LEN,
    PROCESS_AUDIT_SECONDS,
    SGLANG_INPUT_ADMISSION_HEADROOM,
    TEACHER_BATCH_SIZE,
    TEACHER_PROMPT_TOKENS,
    NativeOracleError,
    validate_inputs,
    validate_workload,
)


def test_profile_capture_requires_complete_gzip_trace(tmp_path: Path) -> None:
    complete = tmp_path / "complete.trace.json.gz"
    with gzip.open(complete, "wb") as handle:
        handle.write(b'{"traceEvents":[]}\n')
    assert capture._trace_stream_is_complete(complete)

    truncated = tmp_path / "truncated.trace.json.gz"
    truncated.write_bytes(complete.read_bytes()[:-5])
    assert not capture._trace_stream_is_complete(truncated)


def test_ncu_arm_uses_real_2026_sets_and_exact_launch_filters(tmp_path: Path) -> None:
    full = ncu_capture._ncu_command_prefix(
        ncu=Path("/usr/bin/ncu"),
        report_stem=tmp_path / "full",
        lane=ncu_capture.NCU_LANES["moe-b-m16"],
        profile_set="full",
    )
    assert full[full.index("--set") + 1] == "full"
    assert "PmSampling" in full
    assert full[full.index("--launch-skip") + 1] == "0"

    source = ncu_capture._ncu_command_prefix(
        ncu=Path("/usr/bin/ncu"),
        report_stem=tmp_path / "source",
        lane=ncu_capture.NCU_LANES["deepgemm-m16"],
        profile_set="source",
    )
    assert "--set" not in source
    assert "SourceCounters" in source
    assert source[source.index("--launch-skip") + 1] == "192"


def test_full_service_ncu_replay_fails_before_gpu_or_environment_access() -> None:
    with pytest.raises(
        ncu_capture.NcuCaptureError,
        match="full-service kernel replay is disabled",
    ):
        ncu_capture.run_arm(
            run_dir="profile/never-created",
            lane_name="moe-b-m16",
            profile_set="full",
            devices_text="0,2",
        )


def test_ncu_profile_control_accepts_only_sglang_text_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        ncu_capture.profile_capture,
        "_post",
        lambda base_url, path, payload: "Start profiling.\n",
    )
    assert (
        ncu_capture._profile_control(
            "http://provider",
            "/start_profile",
            {},
            expected_text="Start profiling.",
        )
        == "Start profiling."
    )
    with pytest.raises(ncu_capture.NcuCaptureError, match="unexpected SGLang"):
        ncu_capture._profile_control(
            "http://provider",
            "/start_profile",
            {},
            expected_text="Stop profiling. This will take some time.",
        )


def test_frozen_workload_accepts_only_the_exact_p0_matrix() -> None:
    values = {
        "decode_batches": DECODE_BATCHES,
        "decode_input_len": DECODE_INPUT_LEN,
        "decode_output_len": DECODE_OUTPUT_LEN,
        "prefill_lengths": PREFILL_LENGTHS,
        "prefill_output_len": PREFILL_OUTPUT_LEN,
        "rounds": BENCHMARK_ROUNDS,
        "process_audit_seconds": PROCESS_AUDIT_SECONDS,
    }
    validate_workload(**values)
    with pytest.raises(NativeOracleError, match="owner-frozen"):
        validate_workload(**{**values, "rounds": 2})


def test_server_context_preserves_the_32767_token_cell_without_truncation() -> None:
    assert SGLANG_INPUT_ADMISSION_HEADROOM == 7
    assert BENCHMARK_SERVER_CONTEXT_LENGTH == 32774
    # SGLang rejects input_len >= context_len - 6.
    assert max(PREFILL_LENGTHS) < BENCHMARK_SERVER_CONTEXT_LENGTH - 6
    assert max(PREFILL_LENGTHS) + PREFILL_OUTPUT_LEN <= BENCHMARK_SERVER_CONTEXT_LENGTH


def test_native_teacher_contract_requires_frozen_equal_natural_prompt_shape() -> None:
    inputs = {
        "teacher_forced_ids": [
            list(range(TEACHER_PROMPT_TOKENS)) for _ in range(TEACHER_BATCH_SIZE)
        ],
        "paris_ids": [1, 2],
        "prefix_batch_ids": [[3, 4], [3, 5]],
    }
    validate_inputs(inputs)
    inputs["teacher_forced_ids"][0].pop()
    with pytest.raises(NativeOracleError, match="teacher rows"):
        validate_inputs(inputs)


def test_random_inputs_are_reproducible_valid_and_digest_bound() -> None:
    first = bench._random_inputs(
        batch_size=3,
        input_length=8,
        vocab_size=1024,
        seed=7,
    )
    second = bench._random_inputs(
        batch_size=3,
        input_length=8,
        vocab_size=1024,
        seed=7,
    )
    assert first == second
    assert all(256 <= token < 1024 for row in first for token in row)
    assert bench._input_digest(first) == bench._input_digest(second)


def test_summary_requires_all_rounds_and_keeps_b108_capacity() -> None:
    samples = []
    for case_id, kind in (
        ("decode-b1-i1024-o64", "decode"),
        ("decode-b108-i1024-o64", "decode"),
        ("prefill-b1-i1024-o1", "prefill"),
    ):
        for round_index in range(BENCHMARK_ROUNDS):
            samples.append(
                {
                    "case_id": case_id,
                    "kind": kind,
                    "generated_tokens_per_second": 10.0 + round_index,
                    "input_tokens_per_second": 20.0 + round_index,
                }
            )
    summary = bench.summarize(samples)
    assert summary["b108_capacity"] == "pass"
    assert summary["buckets"]["decode-b1-i1024-o64"]["p50"] == 11.0
    with pytest.raises(bench.BenchmarkError, match="expected 3"):
        bench.summarize(samples[:-1])


def test_report_path_is_atomic_relative_and_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert bench._write_report("runs/p0.json", {"status": "pass"}) == "runs/p0.json"
    assert (tmp_path / "runs" / "p0.json").read_text() == '{"status":"pass"}\n'
    with pytest.raises(bench.BenchmarkError, match="normalized relative"):
        bench._write_report("../escape.json", {"status": "pass"})


def test_retained_case_flushes_prefix_state_before_measurement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(
        bench.gate,
        "_flush_cache",
        lambda base_url: calls.append(f"flush:{base_url}"),
    )
    monkeypatch.setattr(
        bench,
        "_run_case",
        lambda **kwargs: calls.append("measure") or {"status": "pass"},
    )
    assert bench._run_uncached_case(base_url="http://provider") == {"status": "pass"}
    assert calls == ["flush:http://provider", "measure"]


def test_profile_capture_normalizes_tp_counts_and_freezes_replay_controls() -> None:
    def one_pass(assignments: int) -> list[list[int]]:
        row = [0] * capture.EXPECTED_EXPERTS
        for index in range(assignments):
            row[index % capture.EXPECTED_EXPERTS] += 2  # TP2 replicated
        return [list(row) for _ in range(capture.EXPECTED_LAYERS)]

    # B2, input=4, output=3: 8 prefill tokens and two B2 decode steps.
    summary = capture.summarize_expert_counts(
        [
            one_pass(0),  # Unused bounded-recorder capacity is ignored.
            one_pass(8 * capture.TOP_K),
            one_pass(2 * capture.TOP_K),
            one_pass(2 * capture.TOP_K),
        ],
        batch_size=2,
        input_length=4,
        output_length=3,
    )
    assert summary["tp_replication_factor_removed"] == 2
    assert summary["prefill_forward_passes"] == 1
    assert summary["decode_forward_passes"] == 2
    assert summary["expected_assignments_per_layer"] == 12 * capture.TOP_K
    assert all(
        sum(row) == summary["expected_assignments_per_layer"]
        for row in summary["combined_per_layer"]
    )
    uniform = summary["replay_controls"]["uniform"]
    adversarial = summary["replay_controls"]["adversarial_top8"]
    assert all(sum(row) == 12 * capture.TOP_K for row in uniform)
    assert all(sum(row) == 12 * capture.TOP_K for row in adversarial)
    assert all(all(value == 0 for value in row[capture.TOP_K :]) for row in adversarial)

    with pytest.raises(capture.CaptureError, match="no routed counts"):
        capture.summarize_expert_counts(
            [one_pass(0)], batch_size=2, input_length=4, output_length=3
        )


def test_profile_capture_reduces_exact_routed_expert_tensors() -> None:
    route_tokens = 3  # input=2 plus one decode step
    encoded_rows = []
    for request_index in range(2):
        routed = np.empty(
            (route_tokens, capture.EXPECTED_LAYERS, capture.TOP_K), dtype="<i4"
        )
        for token in range(route_tokens):
            for layer in range(capture.EXPECTED_LAYERS):
                routed[token, layer, :] = (
                    request_index + token + layer + np.arange(capture.TOP_K)
                ) % capture.EXPECTED_EXPERTS
        encoded_rows.append(base64.b64encode(routed.tobytes()).decode("ascii"))

    summary = capture.summarize_routed_expert_rows(
        encoded_rows,
        batch_size=2,
        input_length=2,
        output_length=2,
    )
    assert (
        summary["source"]
        == "flashinfer_routing_replay_out_via_sglang_capturer"
    )
    assert len(summary["raw_row_sha256"]) == 2
    assert all(
        sum(row) == 2 * 2 * capture.TOP_K for row in summary["prefill_per_layer"]
    )
    assert all(
        sum(row) == 2 * capture.TOP_K for row in summary["decode_per_layer"]
    )
    assert all(
        sum(row) == 2 * route_tokens * capture.TOP_K
        for row in summary["combined_per_layer"]
    )

    repeated = np.zeros(
        (route_tokens, capture.EXPECTED_LAYERS, capture.TOP_K),
        dtype="<i4",
    )
    with pytest.raises(capture.CaptureError, match="repeats an expert"):
        capture.summarize_routed_expert_rows(
            [base64.b64encode(repeated.tobytes()).decode("ascii")],
            batch_size=1,
            input_length=2,
            output_length=2,
        )

    invalid = np.full(
        (route_tokens, capture.EXPECTED_LAYERS, capture.TOP_K),
        capture.EXPECTED_EXPERTS,
        dtype="<i4",
    )
    with pytest.raises(capture.CaptureError, match="invalid expert id"):
        capture.summarize_routed_expert_rows(
            [base64.b64encode(invalid.tobytes()).decode("ascii")],
            batch_size=1,
            input_length=2,
            output_length=2,
        )


def test_profile_capture_output_must_be_relative_and_contained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert capture._normalized_output_root("runs/p0-profile") == (
        tmp_path / "runs/p0-profile"
    )
    with pytest.raises(capture.CaptureError, match="normalized relative"):
        capture._normalized_output_root("../escape")


def test_frozen_capture_hashes_are_stable_per_case(tmp_path: Path) -> None:
    matrix = tmp_path / "matrix.json"
    matrix.write_text(
        json.dumps(
            {
                "raw_samples": [
                    {
                        "case_id": "case-a",
                        "input_sha256": "a" * 64,
                        "output_sha256": "b" * 64,
                    },
                    {
                        "case_id": "case-a",
                        "input_sha256": "a" * 64,
                        "output_sha256": "b" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    assert capture._frozen_case_hashes(matrix) == {
        "case-a": {"input_sha256": "a" * 64, "output_sha256": "b" * 64}
    }
    payload = json.loads(matrix.read_text(encoding="utf-8"))
    payload["raw_samples"][1]["output_sha256"] = "c" * 64
    matrix.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(capture.CaptureError, match="drift within case-a"):
        capture._frozen_case_hashes(matrix)


def test_profile_capture_journals_case_records_and_final_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    root = capture._normalized_output_root("runs/profile")
    record = {
        "case_id": "decode-b1-i1024-o64",
        "profile_kind": "mapping",
        "output_sha256": "a" * 64,
    }
    receipt = capture._persist_case_record(root, record)
    assert receipt["path"].endswith("mapping/record.json")

    monkeypatch.setattr(
        capture,
        "run",
        lambda output_dir: (_ for _ in ()).throw(
            capture.CaptureError("three-way output hash diverged")
        ),
    )
    assert capture.main(["--output-dir", "runs/profile"]) == 1
    failure = json.loads((root / "failure.json").read_text(encoding="utf-8"))
    assert failure["status"] == "fail"
    assert failure["error_type"] == "CaptureError"
    assert failure["error"] == "three-way output hash diverged"
    assert failure["completed_case_records"] == [receipt]


def test_profile_capture_requires_exact_three_arm_semantic_join() -> None:
    frozen = {
        "case-a": {"input_sha256": "a" * 64, "output_sha256": "f" * 64}
    }
    common = {"case_id": "case-a", "input_sha256": "a" * 64}
    joined = capture.join_execution_form_cases(
        [{**common, "output_sha256": "f" * 64}],
        [{**common, "output_sha256": "f" * 64}],
        [{**common, "output_sha256": "f" * 64}],
        frozen,
    )
    assert joined[0]["semantic_join"] == "exact_three_arm_and_frozen_hash_match"

    with pytest.raises(capture.CaptureError, match="mapping/routing/formal"):
        capture.join_execution_form_cases(
            [{**common, "output_sha256": "m" * 64}],
            [{**common, "output_sha256": "m" * 64}],
            [{**common, "output_sha256": "f" * 64}],
            frozen,
        )


def test_profile_capture_cli_dispatches_graph_on_routing_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[object, ...]] = []

    def fake_probe(*args: object) -> dict[str, object]:
        calls.append(args)
        return {"status": "pass", "cases": [{"case_id": "decode-b108-i1024-o64"}]}

    monkeypatch.setattr(capture, "run_routing_probe", fake_probe)
    assert (
        capture.main(
            [
                "--output-dir",
                "runs/route-graph-on",
                "--routing-probe",
                "--routing-cuda-graph",
                "--routing-cuda-graph-bs-decode",
                "1",
                "108",
                "109",
                "--capture-cuda-graph-mapping",
                "--formal-record-root",
                "runs/formal",
                "--retain-output-ids",
                "--case-id",
                "decode-b108-i1024-o64",
            ]
        )
        == 0
    )
    assert calls == [
        (
            "runs/route-graph-on",
            ["decode-b108-i1024-o64"],
            None,
            "runs/formal",
            True,
            True,
            [1, 108, 109],
            True,
        )
    ]


def test_profile_capture_cli_dispatches_resumable_arm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)
    calls: list[tuple[str, str, tuple[str, ...]]] = []

    def fake_arm(
        output_dir: str, profile_kind: str, case_ids: list[str]
    ) -> dict[str, object]:
        calls.append((output_dir, profile_kind, tuple(case_ids)))
        return {"status": "pass", "cases": [{"case_id": case_ids[0]}]}

    monkeypatch.setattr(capture, "run_profile_arm", fake_arm)
    assert (
        capture.main(
            [
                "--output-dir",
                "runs/formal-arm",
                "--profile-arm",
                "formal",
                "--case-id",
                "decode-b1-i1024-o64",
            ]
        )
        == 0
    )
    assert calls == [
        ("runs/formal-arm", "formal", ("decode-b1-i1024-o64",))
    ]
    summary = json.loads(capsys.readouterr().out)
    assert summary["output"] == "runs/formal-arm/arm.json"


def test_cli_rejects_workload_drift_before_running_live(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        bench,
        "run",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("live run reached")),
    )
    assert (
        bench.main(
            [
                "--decode-batches",
                "1",
                "8",
                "32",
                "--decode-input-len",
                "1024",
                "--decode-output-len",
                "64",
                "--prefill-lengths",
                "1024",
                "8192",
                "32767",
                "--prefill-output-len",
                "1",
                "--rounds",
                "3",
                "--process-audit-seconds",
                "1",
            ]
        )
        == 1
    )
