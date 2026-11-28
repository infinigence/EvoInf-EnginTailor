"""Controller-owned M4 real-answer quality and paired HTTP latency authority.

gain admits only a prospectively stable positive source gain. calibrate records
an A/A set. qualify checks and measures the exact unchanged source without
claiming a gain. All modes retain the gate_m4 bilingual scorer and oracle.
Complete semantic answer review remains an independent required authority.
The canonical verifier owns the common Metal lock through lock_run.py. Direct
invocations must use that wrapper too; this gate must never nest its lease.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.mlx import gate_m4 as quality
from enginetailor.models.mlx.bench_realqa import (
    canonical_hash, runtime_bindings, runtime_module, run_pair, trusted_inputs,
    validate_worker_receipt, worker_output)
from enginetailor.models.mlx.bench_realqa import selected_stream, selected_api, swap_state
from enginetailor.models.mlx import gate_semantic_realqa as semantic_adapter
from enginetailor.models.mlx.contracts import MlxWorkload, DEFAULT_REPEATS, DEFAULT_WARMUP
from enginetailor.models.mlx.m4.support import (
    benchmark_decode, build_prompt_ids, environment_manifest, load_tokenizer, resolve_snapshot)
from orchestrate.semantic_compare import clean_commit, sha256, snapshot_identity, git
from orchestrate.semantic_compare import baseline_worktree


def validate_mode_contract(root, mode):
    path = Path(root) / ".task-contract.json"
    if not path.is_file():
        if mode != "qualify":
            raise ValueError("gain/calibration require a compiled bounded task contract")
        return
    contract = json.loads(path.read_text())
    policy = contract["policy"]
    argv = contract["acceptance"]["argv"]
    pinned = next((arg.split("=", 1)[1] for arg in argv if arg.startswith("--mode=")), "gain")
    if contract["acceptance"]["gate_module"] != "enginetailor.models.mlx.gate_realqa" or pinned != mode:
        raise ValueError("gate mode differs from compiled acceptance authority")
    if policy["change_class"] == "candidate":
        if mode != "gain":
            raise ValueError("candidate source can only use stable-gain admission mode")
    elif (policy["change_class"] != "measurement" or policy["integration_policy"] != "archive_only"
          or mode not in {"qualify", "calibrate"} or policy["source_change_paths"]):
        raise ValueError("qualification/calibration require read-only archive-only tasks")


def checked_semantic(path, tree):
    request = json.loads((path / "request.json").read_text())
    reference = request.get("reference", {}).get("path")
    if not reference:
        raise ValueError("measured source review lacks experiment's immutable originals")
    code = semantic_adapter.main(["--check-review", "--runtime", "mlx-m4",
        "--suite", str(quality.SUITE_PATH), "--candidate-worktree", str(tree),
        "--baseline", request["original_commit"], "--baseline-variant", "fusion",
        "--candidate-variant", "fusion", "--output", str(path),
        "--snapshot", request["snapshot"]["path"], "--reference", reference])
    if code:
        raise ValueError("measured source semantic review failed")
    return request, json.loads((path / "original.json").read_text()), json.loads((path / "candidate.json").read_text())


def validate_measured_answers(root, evidence, *, same_source=False):
    """Every raw occurrence must join to that exact source's reviewed answers."""
    root = Path(root).resolve(strict=True)
    semantic_path = worker_output(root).parents[1] / "semantic"
    request, original, candidate = checked_semantic(semantic_path, root)
    pair_request = json.loads((Path(evidence) / "request.json").read_text())
    base = pair_request["base_commit"]
    if same_source:
        base_answers, base_api = candidate, candidate.get("selected_api")
    elif base == request["original_commit"]:
        base_answers, base_api = original, "Session.prefill_top1/decode_top1"
    else:
        base_semantic = worker_output(root).parent / "base-semantic"
        with baseline_worktree(root, base) as tree:
            base_request, _original, base_answers = checked_semantic(base_semantic, tree)
        if (base_request["original_commit"] != request["original_commit"]
                or base_request["reference"] != request["reference"]):
            raise ValueError("paired base and candidate must review against SAME frozen originals")
        base_api = base_answers.get("selected_api")
    expected = {"base": base_answers, "candidate": candidate}
    apis = {"base": base_api, "candidate": candidate.get("selected_api")}
    count = 0
    for index in range(40):
        arm = json.loads((Path(evidence) / ("arm%02d.json" % index)).read_text())
        accepted = expected[arm["role"]]
        answers = {row["id"]: row for row in accepted["answers"]}
        if arm["source_commit"] != accepted["source_commit"] or arm["selected_api"] != apis[arm["role"]]:
            raise ValueError("measured source/API differs from reviewed semantic source")
        for row in arm["rows"] + arm["native_diagnostic"]:
            reviewed = answers[row["id"]]
            finish = "stop" if reviewed["finish_reason"] == "eos" else "length"
            if (row["output_token_ids"] != reviewed["token_ids"]
                    or row["raw_text"] != reviewed["raw_text"] or row["finish_reason"] != finish
                    or "text" in row and row["text"] != reviewed["text"]):
                raise ValueError("measured answer lacks exact meaning-review join; review each unique full output")
            count += 1
    return {"checked_occurrences": count, "candidate_collection_sha256": sha256(semantic_path / "candidate.json"),
        "candidate_review_sha256": sha256(semantic_path / "review.json"),
        "base_output_sha256": canonical_hash(base_answers), "original_output_sha256": canonical_hash(original),
        "source_pair": {"base": base, "candidate": pair_request["candidate_commit"]}}


def quality_resources(source, swap_before, swap_after, peaks, phases):
    """Keep host swap as telemetry; enforce valid counters and allocator limits."""
    observation = {"schema": "enginetailor.realqa_quality_resources.v1",
        "source_commit": source, "swap_before": swap_before, "swap_after": swap_after,
        "peak_memory_bytes_by_phase": peaks, "phase_swap_observations": phases,
        "swap_counter_scope": "whole host; process attribution unknown",
        "resource_policy": "host-swap-telemetry-v1"}
    print("REALQA_RESOURCE_JSON " + json.dumps(observation), flush=True)
    if not peaks or any(type(value) is not int or not 0 <= value <= 17179869184
                        for value in peaks.values()):
        raise ValueError("quality lifetime exceeds16GiB or has invalid memory observations")
    if any(type(state.get(key)) is not int or state[key] < 0
           for state in (swap_before, swap_after) for key in ("swapins", "swapouts")):
        raise ValueError("invalid numerical quality swap counters")
    if any(swap_after[key] < swap_before[key] for key in ("swapins", "swapouts")):
        raise ValueError("numerical quality host swap counters decreased")
    return max(peaks.values())


def run_quality(snapshot, root, *, corrupt=False):
    root = Path(root).resolve(strict=True)
    source, bindings = clean_commit(root), runtime_bindings(root)
    swap_before = swap_state()
    resource_phases = [{"phase": "lifetime_start", "swap": swap_before}]
    inputs = trusted_inputs(snapshot)
    identity = snapshot_identity(Path(snapshot))
    os.environ["ENGINETAILOR_MODEL_DIR"] = str(Path(snapshot).resolve())
    workload = MlxWorkload().validate()
    snap = resolve_snapshot(workload.model, workload.revision)
    tokenizer = load_tokenizer(snap)
    cases = quality.load_suite()
    # Resolve every oracle dependency in the trusted checkout BEFORE changing
    # package search paths for candidate runtime execution. The scorer and
    # reference generation bodies are unchanged gate_m4 code.
    references = quality._reference_questions(snap, tokenizer, cases)
    resource_phases.append({"phase": "oracle_complete", "swap": swap_state()})
    expected_prompts = {c["id"]: c["prompt_token_ids"] for c in inputs["cases"]}
    if any(list(r.prompt_ids) != expected_prompts[r.case.id] for r in references):
        raise ValueError("HTTP and numerical prompts differ")
    runtime = runtime_module(root)
    runner = runtime.MlxRunner(snap, variant="fusion")
    resource_peaks = {}
    timing = None
    try:
        resource_peaks["preparation"] = runner.memory_stats()["peak_bytes"]
        resource_phases.append({"phase": "candidate_ready", "swap": swap_state()})
        if (runner.variant != "fusion" or set(runner.weight_dtypes) != {"bfloat16"}
                or set(runtime.mlx_parameter_dtype_summary(runner.model)) != {"bfloat16"}):
            raise ValueError("numerical path must execute selected BF16 fusion")
        environment = environment_manifest(snap, mlx_variant="fusion", runtime_weight_dtypes=runner.weight_dtypes)
        hardware = environment.get("mlx_device", {})
        if (hardware.get("device_name") != "Apple M4" or hardware.get("memory_size") != 17179869184
                or environment["packages"].get("mlx") != "0.31.2"
                or environment["packages"].get("mlx-lm") != "0.31.3"):
            raise ValueError("M4/16GiB or pinned MLX environment mismatch")
        results = quality.evaluate_questions(runner.new_session, references, corrupt=corrupt)
        quality._print_results(results, control=corrupt)
        # Supplemental scheduling path on the SAME frozen oracle trajectories.
        # The original gate_m4 Session authority also remains mandatory.
        stream_rows, stream_cases = [], []
        for reference in references:
            predictions = list(selected_stream(runner, reference.prompt_ids, inputs["eos_token_ids"],
                                                teacher_tokens=reference.tokens))
            if corrupt:
                predictions = [(token + 1) % 151936 for token in predictions]
            scored = quality.agreement(predictions, reference.tokens)
            stream_cases.append((reference.case, scored))
            stream_rows.append({"id": reference.case.id, "predictions": predictions})
        stream_results = quality.QuestionResults(tuple(stream_cases),
            quality.Agreement(sum(r.agree for _, r in stream_cases), sum(r.total for _, r in stream_cases)),
            tuple((language, quality.Agreement(
                sum(r.agree for c, r in stream_cases if c.language == language),
                sum(r.total for c, r in stream_cases if c.language == language))) for language in quality.LANGUAGES))
        print("selected_stream_api=" + selected_api(runner), flush=True)
        quality._print_results(stream_results, control=corrupt)
        resource_peaks["quality"] = runner.memory_stats()["peak_bytes"]
        resource_phases.append({"phase": "quality_complete", "swap": swap_state()})
        # Keep the original P512/O128 synchronized measurement as a diagnostic,
        # never substitute it for real-answer client E2E admission.
        if not corrupt:
            timing = benchmark_decode(runner, build_prompt_ids(tokenizer, workload.prompt_tokens),
                                      workload, warmup=DEFAULT_WARMUP, repeats=DEFAULT_REPEATS).to_dict()
        resource_peaks["post_diagnostic"] = runner.memory_stats()["peak_bytes"]
    finally:
        runner.close()
    if (clean_commit(root) != source or runtime_bindings(root) != bindings
            or snapshot_identity(Path(snapshot)) != identity):
        raise ValueError("numerical source/checkpoint changed")
    swap_after = swap_state()
    resource_phases.append({"phase": "candidate_closed", "swap": swap_after})
    peak = quality_resources(source, swap_before, swap_after, resource_peaks, resource_phases)
    reference_rows = [{"id": r.case.id, "language": r.case.language,
        "prompt_token_ids": list(r.prompt_ids), "token_ids": list(r.tokens)} for r in references]
    result = {"source_commit": source, "runtime_bindings": bindings,
        "snapshot": identity, "suite_sha256": quality.SUITE_SHA256,
        "inputs_sha256": canonical_hash(inputs), "oracle_sha256": sha256(Path(quality.__file__)),
        "reference_trajectories": reference_rows, "reference_trajectories_sha256": canonical_hash(reference_rows),
        "aggregate": {"agree": results.aggregate.agree, "total": results.aggregate.total},
        "languages": {language: {"agree": r.agree, "total": r.total} for language, r in results.languages},
        "cases": [{"id": c.id, "agree": r.agree, "total": r.total} for c, r in results.cases],
        "passed": results.passed and stream_results.passed,
        "control_passed": results.control_convicted and stream_results.control_convicted,
        "selected_stream_predictions": stream_rows,
        "selected_stream_aggregate": {"agree": stream_results.aggregate.agree, "total": stream_results.aggregate.total},
        "selected_stream_languages": {language: {"agree": r.agree, "total": r.total}
                                      for language, r in stream_results.languages},
        "peak_memory_bytes": peak, "environment": environment,
        "swap_before": swap_before, "swap_after": swap_after,
        "quality_resource_observations": {"peaks": resource_peaks, "phases": resource_phases},
        "fixed_shape_diagnostic": timing, "semantic_review": "separate_required_review"}
    print("REALQA_QUALITY_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def _run(snapshot, root, mode="gain", *, corrupt=False, confirmation_destination=None):
    validate_mode_contract(root, mode)
    worker = validate_worker_receipt(snapshot, root) if mode == "gain" and not corrupt else None
    worker_join = validate_measured_answers(root, worker["path"]) if worker is not None else None
    numerical = run_quality(snapshot, root, corrupt=corrupt)
    paired = None
    if not corrupt and numerical["passed"]:
        if mode == "gain":
            destination = confirmation_destination
        else:
            branch = git(Path(root), "branch", "--show-current")
            if branch.startswith("task/"):
                destination = worker_output(root).parent / ("%s-%d-%d" % (mode, time.time_ns(), os.getpid()))
            else:
                destination = Path(root) / "runs" / ("realqa-%s-%s-%d" % (mode, numerical["source_commit"][:12], time.time_ns()))
        paired = run_pair(snapshot, root, mode, output=destination)
    ok = numerical["control_passed"] if corrupt else numerical["passed"] and (
        (mode != "gain" or paired["gain_passed"])
        and (mode != "calibrate" or paired["calibration_passed"]))
    if paired is not None and paired["candidate_commit"] != numerical["source_commit"]:
        raise ValueError("numerical/performance source binding mismatch")
    if worker is not None and paired is not None and (
            paired["execution_identity"] != worker["summary"]["execution_identity"]):
        raise ValueError("worker/independent hardware, environment or selected execution differ")
    independent_join = validate_measured_answers(root, paired["evidence_directory"]) if worker is not None and paired is not None else None
    if mode in {"qualify", "calibrate"} and paired is not None and (Path(root) / ".task-contract.json").is_file():
        independent_join = validate_measured_answers(root, paired["evidence_directory"], same_source=True)
    result = {"schema": "enginetailor.realqa_gate.v1", "mode": mode,
        "source_commit": numerical["source_commit"], "quality": numerical, "paired": paired,
        "worker_draw": worker,
        "worker_measured_answer_review": worker_join,
        "independent_measured_answer_review": independent_join,
        "trusted_gate_sha256": sha256(Path(__file__)), "corrupt": corrupt,
        "passed": bool(not corrupt and ok), "control_passed": bool(corrupt and ok),
        "speed_admission": bool(not corrupt and mode == "gain" and ok),
        "metric": {"name": "equal_category_geomean_complete_answer_e2e_ms", "direction": "lower",
            "base_ms": paired["primary_values_ms"]["base"] if paired else None,
            "candidate_ms": paired["primary_values_ms"]["candidate"] if paired else None,
            "candidate_base_ratio": paired["candidate_base_ratio"] if paired else None},
        "semantic_review": "separate_required_review", "independent_repeat_required": True}
    print("MEASUREMENT_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def run(snapshot, root, mode="gain", *, corrupt=False):
    validate_mode_contract(root, mode)
    admission_path = None
    destination = None
    if mode == "gain" and not corrupt:
        worker = validate_worker_receipt(snapshot, root)
        parent = worker_output(root).parent
        for prior in parent.glob("confirm-*"):
            if not prior.is_dir():
                continue
            status_path = prior / "admission.json"
            if (not status_path.is_file() or json.loads(status_path.read_text()).get("status") != "passed"):
                raise ValueError("earlier same-source confirmation incomplete/failed; no redraw")
        invocation = parent / ("confirm-%d-%d" % (time.time_ns(), os.getpid()))
        invocation.mkdir(parents=True, exist_ok=False)
        admission_path = invocation / "admission.json"
        destination = invocation / "draw"
        admission = {"status": "running", "candidate_commit": worker["summary"]["candidate_commit"],
            "base_commit": worker["summary"]["base_commit"], "worker_receipt_sha256": worker["receipt_sha256"],
            "trusted_gate_sha256": sha256(Path(__file__)), "started_at_ns": time.time_ns()}
        admission_path.write_text(json.dumps(admission) + "\n")
    try:
        result, code = _run(snapshot, root, mode, corrupt=corrupt, confirmation_destination=destination)
        if admission_path is not None:
            admission.update(status="passed" if code == 0 else "failed",
                measurement_sha256=canonical_hash(result), finished_at_ns=time.time_ns())
            admission_path.write_text(json.dumps(admission) + "\n")
            print("REALQA_ADMISSION_JSON " + json.dumps({"path": str(admission_path),
                "sha256": sha256(admission_path), "status": admission["status"]}), flush=True)
        return result, code
    except BaseException as exc:
        if admission_path is not None:
            admission.update(status="failed", error=type(exc).__name__ + ": " + str(exc),
                             finished_at_ns=time.time_ns())
            admission_path.write_text(json.dumps(admission) + "\n")
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--mode", choices=("gain", "qualify", "calibrate"), default="gain")
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if not args.snapshot:
        parser.error("an existing local pinned checkpoint is required")
    _, code = run(args.snapshot, args.runtime_worktree, args.mode, corrupt=args.negative_control)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
