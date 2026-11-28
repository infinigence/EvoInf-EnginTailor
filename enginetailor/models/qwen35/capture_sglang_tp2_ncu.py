"""Retained full-service NCU contract for Qwen3.5 TP2 Phase 1.

Kernel replay of the 122B service is fail-closed after an observed NCU
ContextSaveFailed. Exact counters must use a hash-bound bounded replay while
the unchanged full service remains the semantic and end-to-end authority.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from enginetailor.models.qwen35 import bench_sglang_tp2 as bench
from enginetailor.models.qwen35 import capture_sglang_tp2_profile as profile_capture
from enginetailor.models.qwen35 import gate_sglang_tp2 as gate
from enginetailor.models.qwen35.sglang_tp2_contract import BENCHMARK_SERVER_CONTEXT_LENGTH
from orchestrate.campaign import gpu

REPORT_SCHEMA = "enginetailor.qwen35-sglang-tp2-ncu-arm/1"
CASE_ID = "decode-b1-i1024-o64"
FULL_SERVICE_REPLAY_BLOCKER = (
    "full-service kernel replay is disabled after NCU ContextSaveFailed while "
    "saving the 122B TP2 device context; use a hash-bound exact-artifact "
    "bounded replay and retain the frozen full service as semantic authority"
)
NCU_REPORT_MODULE_DIR = Path(
    "/opt/nvidia/nsight-compute/2026.1.1/extras/python"
)
NCU_LANES: dict[str, dict[str, Any]] = {
    "moe-b-m16": {
        "kernel_regex": (
            "bmm_Bfloat16_E4m3E4m3_Fp32_t128x16x128_s6_.*"
            "schedS_.*_sm100f"
        ),
        "launch_skip": 0,
        "artifact_token": "fused_moe_trtllm_sm100.so",
        "p0_role": "FlashInfer routed MoE B-side M16 decode BMM",
    },
    "deepgemm-m16": {
        "kernel_regex": (
            "deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl.*"
            "0u, 0u, 0u, 16u, 128u"
        ),
        "launch_skip": 192,
        "artifact_token": "deep_gemm/_C.so",
        "p0_role": "DeepGEMM M16 dense/shared projection",
    },
}


class NcuCaptureError(RuntimeError):
    pass


def _normalized_run_root(value: str) -> Path:
    path = Path(value)
    if path.is_absolute() or any(part in ("", ".", "..") for part in path.parts):
        raise NcuCaptureError("run directory must be a normalized relative path")
    root = (Path.cwd() / path).resolve()
    if not root.is_relative_to(Path.cwd().resolve()):
        raise NcuCaptureError("run directory escapes the task worktree")
    for child in ("harness", "reports", "analysis"):
        (root / child).mkdir(parents=True, exist_ok=True)
    return root


def _ncu_command_prefix(
    *, ncu: Path, report_stem: Path, lane: Mapping[str, Any], profile_set: str
) -> list[str]:
    if profile_set not in {"full", "source"}:
        raise NcuCaptureError("profile set must be full or source")
    command = [
        str(ncu),
        "--target-processes",
        "all",
        "--profile-from-start",
        "off",
        "--forward-signals",
        "--check-exit-code",
        "no",
        "--replay-mode",
        "kernel",
        "--kernel-name-base",
        "demangled",
        "--rename-kernels",
        "0",
    ]
    if profile_set == "full":
        command.extend(
            [
                "--set",
                "full",
                "--section",
                "PmSampling",
                "--section",
                "PmSampling_WarpStates",
            ]
        )
    else:
        # Nsight Compute 2026.1 has no named `source` set. Select the
        # source/SASS counters explicitly rather than inventing an invalid set.
        command.extend(
            [
                "--section",
                "SourceCounters",
                "--section",
                "InstructionStats",
                "--section",
                "LaunchStats",
                "--section",
                "Occupancy",
                "--section",
                "SpeedOfLight",
            ]
        )
    command.extend(
        [
            "--kernel-name",
            f"regex:{lane['kernel_regex']}",
            "--launch-skip",
            str(lane["launch_skip"]),
            "--launch-count",
            "1",
            "--export",
            str(report_stem),
        ]
    )
    return command


def _ncu_kernel_names(report_path: Path) -> list[str]:
    if str(NCU_REPORT_MODULE_DIR) not in sys.path:
        sys.path.insert(0, str(NCU_REPORT_MODULE_DIR))
    try:
        import ncu_report
    except ImportError as exc:  # pragma: no cover - SM100 host contract
        raise NcuCaptureError(f"cannot import ncu_report: {exc}") from exc
    report = ncu_report.load_report(str(report_path))
    names: list[str] = []
    for range_index in range(report.num_ranges()):
        report_range = report.range_by_idx(range_index)
        for action_index in range(report_range.num_actions()):
            names.append(str(report_range.action_by_idx(action_index).name()))
    return names


def _wait_for_report(path: Path, timeout: float = 180.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.stat().st_size > 0:
            return
        time.sleep(0.5)
    raise NcuCaptureError(f"NCU report was not finalized: {path}")


def _stop_ncu_wrapper(process: Any) -> int:
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            return int(process.wait(timeout=180))
        except subprocess.TimeoutExpired as exc:
            raise NcuCaptureError("NCU wrapper did not finalize after SIGINT") from exc
    return int(process.returncode)


def _profile_control(
    base_url: str,
    path: str,
    payload: Mapping[str, Any] | None,
    *,
    expected_text: str,
) -> str:
    """Call SGLang's text/plain profiler endpoints with a strict receipt."""
    response = profile_capture._post(base_url, path, payload).strip()
    if response != expected_text:
        raise NcuCaptureError(
            f"unexpected SGLang profiler response from {path}: {response!r}"
        )
    return response


def _case() -> dict[str, Any]:
    model_config = gate._read_json(
        Path(os.environ["ENGINETAILOR_MODEL_DIR"]).resolve() / "config.json"
    )
    text_config = model_config.get("text_config")
    if not isinstance(text_config, Mapping):
        raise NcuCaptureError("checkpoint config has no text_config")
    cases = {
        str(case["case_id"]): case
        for case in bench._cases(int(text_config["vocab_size"]), include_b128=False)
    }
    return cases[CASE_ID]


def run_arm(
    *, run_dir: str, lane_name: str, profile_set: str, devices_text: str
) -> dict[str, Any]:
    if lane_name not in NCU_LANES:
        raise NcuCaptureError(f"unknown NCU lane: {lane_name}")
    # This check intentionally precedes environment validation and GPU locking.
    # Repeating the known-bad collection cannot add evidence and can leave a
    # very large profiler context in a failed teardown path.
    raise NcuCaptureError(FULL_SERVICE_REPLAY_BLOCKER)


def _historical_run_arm_implementation(
    *, run_dir: str, lane_name: str, profile_set: str, devices_text: str
) -> dict[str, Any]:
    """Retain the exact failed collection recipe for evidence archaeology."""
    if os.environ.get("ENGINETAILOR_PREFILL_GEMM") != "fp8":
        raise NcuCaptureError("NCU capture requires ENGINETAILOR_PREFILL_GEMM=fp8")
    devices = gate.validate_lease(
        devices_text, os.environ.get("CUDA_VISIBLE_DEVICES", "")
    )
    root = _normalized_run_root(run_dir)
    lane = NCU_LANES[lane_name]
    arm_id = f"{profile_set}-{lane_name}"
    report_stem = root / "reports" / arm_id
    report_path = report_stem.with_suffix(".ncu-rep")
    receipt_path = root / "analysis" / f"{arm_id}.json"
    server_log = root / "analysis" / f"{arm_id}-server.log"
    for path in (report_path, receipt_path, server_log):
        if path.exists():
            raise NcuCaptureError(f"refusing to overwrite existing arm artifact: {path}")

    ncu_name = shutil.which("ncu")
    if ncu_name is None:
        raise NcuCaptureError("ncu is unavailable")
    ncu = Path(ncu_name).resolve()
    prefix = _ncu_command_prefix(
        ncu=ncu,
        report_stem=report_stem,
        lane=lane,
        profile_set=profile_set,
    )
    config = gate.load_provider_contract()
    provider = gate._validate_provider(config)
    checkpoint = gate.checkpoint_manifest(provider["model_root"])
    if checkpoint["manifest_sha256"] != gate.EXPECTED_CHECKPOINT_MANIFEST_SHA256:
        raise NcuCaptureError("complete checkpoint content is not owner-approved")
    case = _case()
    frozen_path = profile_capture.FROZEN_MATRIX.resolve()
    frozen = profile_capture._frozen_case_hashes(frozen_path)[CASE_ID]
    gpu_rows_before = gate._query_gpu_rows(devices)
    nvidia_smi = str(config["nvidia_smi"])
    sample: dict[str, Any] | None = None
    runtime_artifacts: list[dict[str, Any]] = []
    wrapper_returncode: int | None = None

    with gate._server(
        provider,
        devices,
        backend=gate.CANDIDATE_BACKEND,
        disable_cuda_graph=False,
        context_length=BENCHMARK_SERVER_CONTEXT_LENGTH,
        command_prefix=prefix,
        startup_timeout=2400.0,
    ) as (base_url, process, log_path):
        gate._flush_cache(base_url)
        started = False
        try:
            _profile_control(
                base_url,
                "/start_profile",
                {
                    "output_dir": str((root / "analysis").resolve()),
                    "activities": ["CUDA_PROFILER"],
                    "with_stack": False,
                    "record_shapes": False,
                    "profile_by_stage": False,
                    "merge_profiles": False,
                    "profile_prefix": arm_id,
                },
                expected_text="Start profiling.",
            )
            started = True
            sample = bench._run_case(
                base_url=base_url,
                devices=devices,
                nvidia_smi=nvidia_smi,
                server_pid=process.pid,
                case=case,
            )
        finally:
            if started and process.poll() is None:
                _profile_control(
                    base_url,
                    "/stop_profile",
                    None,
                    expected_text="Stop profiling. This will take some time.",
                )
        provider_pids = gate._audit_server_processes(
            devices, nvidia_smi, process.pid
        )
        runtime_artifacts = gate.mapped_runtime_artifacts(provider_pids)
        wrapper_returncode = _stop_ncu_wrapper(process)
        shutil.copy2(log_path, server_log)

    if sample is None:
        raise NcuCaptureError("NCU arm did not complete the frozen request")
    if sample["input_sha256"] != frozen["input_sha256"]:
        raise NcuCaptureError("NCU arm input differs from frozen matrix v2")
    if sample["output_sha256"] != frozen["output_sha256"]:
        raise NcuCaptureError("NCU arm output differs from frozen matrix v2")
    _wait_for_report(report_path)
    kernel_names = _ncu_kernel_names(report_path)
    if len(kernel_names) != 1:
        raise NcuCaptureError(
            f"NCU arm must contain exactly one action, got {kernel_names}"
        )
    selected_artifacts = [
        artifact
        for artifact in runtime_artifacts
        if str(lane["artifact_token"]) in artifact["path"]
    ]
    if len(selected_artifacts) != 1:
        raise NcuCaptureError(
            f"NCU lane has ambiguous reached artifact: {selected_artifacts}"
        )
    gpu_rows_after = profile_capture._wait_for_gpu_release(devices, nvidia_smi)
    report = {
        "schema": REPORT_SCHEMA,
        "status": "pass",
        "arm_id": arm_id,
        "lane": lane_name,
        "profile_set": profile_set,
        "kernel_regex": lane["kernel_regex"],
        "launch_skip": lane["launch_skip"],
        "kernel_names": kernel_names,
        "case": {
            "case_id": CASE_ID,
            "input_sha256": sample["input_sha256"],
            "output_sha256": sample["output_sha256"],
            "frozen_input_match": True,
            "frozen_output_match": True,
        },
        "provider": {
            "source_head": provider["source_head"],
            "checkpoint_manifest_sha256": checkpoint["manifest_sha256"],
            "candidate_backend": gate.CANDIDATE_BACKEND,
            "physical_devices": list(devices),
            "selected_runtime_artifact": selected_artifacts[0],
            "loaded_runtime_artifacts": runtime_artifacts,
        },
        "ncu": {
            "binary": profile_capture._source_artifact(ncu),
            "command_prefix": prefix,
            "wrapper_returncode_after_sigint": wrapper_returncode,
            "report": profile_capture._source_artifact(report_path),
        },
        "frozen_matrix": profile_capture._source_artifact(frozen_path),
        "server_log": profile_capture._source_artifact(server_log),
        "gpu_rows_before": gpu_rows_before,
        "gpu_rows_after": gpu_rows_after,
        "candidate_conclusion_allowed": False,
    }
    profile_capture._write_json(receipt_path, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--lane", choices=tuple(NCU_LANES), required=True)
    parser.add_argument("--profile-set", choices=("full", "source"), required=True)
    parser.add_argument("--devices", default="0,2")
    args = parser.parse_args(argv)
    try:
        devices = gate.validate_lease(
            args.devices, os.environ.get("CUDA_VISIBLE_DEVICES", "")
        )
        with gpu.exclusive_locks(devices):
            report = run_arm(
                run_dir=args.run_dir,
                lane_name=args.lane,
                profile_set=args.profile_set,
                devices_text=args.devices,
            )
        print(json.dumps(report, sort_keys=True))
        return 0
    except (
        NcuCaptureError,
        gate.GateError,
        profile_capture.CaptureError,
        gpu.GPUExclusiveLockError,
        OSError,
    ) as exc:
        print(f"NCU ARM FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
