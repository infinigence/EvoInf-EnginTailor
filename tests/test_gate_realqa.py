"""CPU protocol regressions; these tests never load model weights or Metal."""
import contextlib
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from enginetailor.models.mlx import bench_realqa as bench, gate_realqa as gate
from orchestrate.gate_registry import capability, validate_invocation

BASE, CANDIDATE = "a" * 40, "b" * 40
CASES = [{"id": f"case{i}", "category": f"category{i // 4}",
          "language": "en" if i % 2 else "zh", "prompt_token_ids": [1, i + 2]}
         for i in range(16)]
INPUTS = {"eos_token_ids": [151645], "cases": CASES}
IDENTITY = {"manifest_sha256": "weights"}
BINDINGS = {"base": {"runtime.py": "old"}, "candidate": {"runtime.py": "new"}}
ENVIRONMENT = {"mlx_device": {"device_name": "Apple M4", "memory_size": bench.LIMIT},
               "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}}


def fixture(ratio=.999, quartet_ratios=None):
    arms = []
    for index, role in enumerate(bench.ORDER):
        source = BASE if role == "base" else CANDIDATE
        scale = (quartet_ratios[index // 4] if quartet_ratios else ratio) if role == "candidate" else 1.
        latency = 100. * scale
        rows = []
        for warmup in (True, False):
            for case in CASES:
                payload = {"output_token_ids": [2, 3, 151645], "raw_text": "full answer<eos>",
                           "text": "full answer", "finish_reason": "stop"}
                times = [latency * .2, latency * .7, latency * .8]
                rows.append({**case, **payload, "output_sha256": bench.canonical_hash(payload),
                    "visible_token_ids": [2, 3], "e2e_ms": latency, "ttft_ms": times[0],
                    "tpot_ms": times[1] - times[0], "token_arrivals_ms": times,
                    "cached_tokens": 0, "done_received": True, "warmup": warmup,
                    "quartet": index // 4, "position": index % 4, "role": role, "source_commit": source})
        native = [{**case, "output_token_ids": [2, 3, 151645], "raw_text": "full answer<eos>",
                   "finish_reason": "stop", "native_e2e_ms": latency - 1.} for case in CASES]
        arms.append({"quartet": index // 4, "position": index % 4, "role": role,
            "source_commit": source, "runtime_bindings": BINDINGS[role], "snapshot": IDENTITY,
            "inputs_sha256": bench.canonical_hash(INPUTS), "suite_sha256": bench.quality.SUITE_SHA256,
            "protocol_sha256": bench.canonical_hash(bench.PROTOCOL), "bridge_sha256": bench.sha256(Path(bench.__file__)),
            "variant": "fusion", "selected_api": "Session.prefill_top1/decode_top1",
            "environment": copy.deepcopy(ENVIRONMENT), "rows": rows, "native_diagnostic": native,
            "preparation_peak_memory_bytes": 1000, "peak_memory_bytes": 2000,
            "swap_before": {"swapins": 0, "swapouts": 0}, "swap_after": {"swapins": 0, "swapouts": 0}})
    return arms


def decide(arms):
    return bench.decide(arms, BASE, CANDIDATE, INPUTS, BINDINGS, IDENTITY)


def test_small_gain_has_no_effect_floor_and_t_df9():
    result = decide(fixture())
    assert result["gain_passed"]
    assert result["candidate_base_ratio"] == pytest.approx(.999)
    assert result["one_sided95_upper_ratio"] == pytest.approx(.999)
    assert result["student_t_df"] == 9
    assert len(result["quartets"]) == 10
    assert len(result["case_quartet_ratios"]["case0"]) == 10


def test_quality_memory_peak_survives_diagnostic_reset(capsys):
    stable = {"swapins": 24, "swapouts": 0}
    peaks = {"preparation": 6000, "quality": 9000, "post_diagnostic": 1000}
    assert gate.quality_resources(BASE, stable, stable, peaks, []) == 9000
    record = json.loads(capsys.readouterr().out.removeprefix("REALQA_RESOURCE_JSON "))
    assert record["peak_memory_bytes_by_phase"] == peaks
    assert record["source_commit"] == BASE


@pytest.mark.parametrize("failure", ["swapin", "swapout", "initial_peak", "invalid_peak", "invalid_counter"])
def test_quality_resource_rejection_retains_observations(failure, capsys):
    before, after = {"swapins": 10, "swapouts": 20}, {"swapins": 10, "swapouts": 20}
    peaks = {"preparation": 1000, "quality": 2000, "post_diagnostic": 100}
    if failure == "swapin": after["swapins"] -= 1
    elif failure == "swapout": after["swapouts"] -= 1
    elif failure == "initial_peak": peaks["preparation"] = bench.LIMIT + 1
    elif failure == "invalid_peak": peaks["quality"] = True
    elif failure == "invalid_counter": after["swapins"] = True
    with pytest.raises(ValueError):
        gate.quality_resources(BASE, before, after, peaks, [{"phase": "candidate_closed", "swap": after}])
    output = capsys.readouterr().out
    record = json.loads(output.removeprefix("REALQA_RESOURCE_JSON "))
    assert record["swap_before"] == before and record["swap_after"] == after
    assert record["peak_memory_bytes_by_phase"] == peaks
    assert "GATE PASS" not in output and "CONTROL PASS" not in output


def test_aa_needs_containment_one_and_is_not_a_gain():
    result = decide(fixture(1.))
    assert result["calibration_passed"]
    assert not result["gain_passed"]
    assert not decide(fixture(.999))["calibration_passed"]
    assert not decide(fixture(1.001))["calibration_passed"]


def test_positive_point_estimate_without_confidence_fails():
    result = decide(fixture(quartet_ratios=[.90] * 6 + [1.12] * 4))
    assert result["candidate_base_ratio"] < 1
    assert result["one_sided95_upper_ratio"] >= 1
    assert not result["gain_passed"]


@pytest.mark.parametrize("mutation", ["missing_arm", "missing_row", "missing_native", "duplicate",
    "order", "source", "runtime", "inputs", "protocol", "tool", "api", "variant", "env",
    "hardware", "memory", "swap", "payload", "nan", "arrival", "ttft", "tpot", "done", "cache", "native_stop"])
def test_incomplete_or_tampered_evidence_fails_closed(mutation):
    arms = fixture()
    arm, row = arms[0], arms[0]["rows"][0]
    if mutation == "missing_arm": arms.pop()
    elif mutation == "missing_row": arm["rows"].pop()
    elif mutation == "missing_native": arm["native_diagnostic"].pop()
    elif mutation == "duplicate": arm["rows"][1] = copy.deepcopy(row)
    elif mutation == "order": arm["position"] = 1
    elif mutation == "source": arm["source_commit"] = CANDIDATE
    elif mutation == "runtime": arm["runtime_bindings"] = {}
    elif mutation == "inputs": arm["inputs_sha256"] = "stale"
    elif mutation == "protocol": arm["protocol_sha256"] = "stale"
    elif mutation == "tool": arm["bridge_sha256"] = "stale"
    elif mutation == "api": arm["selected_api"] = "unknown"
    elif mutation == "variant": arm["variant"] = "public"
    elif mutation == "env": arm["environment"]["packages"]["mlx"] = "0.31.1"
    elif mutation == "hardware": arm["environment"]["mlx_device"]["memory_size"] = 0
    elif mutation == "memory": arm["peak_memory_bytes"] = bench.LIMIT + 1
    elif mutation == "swap": arm["swap_before"]["swapouts"] = 1
    elif mutation == "payload": row["raw_text"] += "unreviewed"
    elif mutation == "nan": row["e2e_ms"] = float("nan")
    elif mutation == "arrival": row["token_arrivals_ms"] = [70., 20., 80.]
    elif mutation == "ttft": row["ttft_ms"] = 1.
    elif mutation == "tpot": row["tpot_ms"] = 1.
    elif mutation == "done": row["done_received"] = False
    elif mutation == "cache": row["cached_tokens"] = 1
    elif mutation == "native_stop": arm["native_diagnostic"][0]["finish_reason"] = "length"
    with pytest.raises(ValueError):
        decide(arms)


def test_increasing_host_swap_is_retained_telemetry(capsys):
    before, after = {"swapins": 10, "swapouts": 20}, {"swapins": 74, "swapouts": 22}
    assert gate.quality_resources(BASE, before, after, {"quality": 2000}, []) == 2000
    assert json.loads(capsys.readouterr().out.removeprefix("REALQA_RESOURCE_JSON "))["swap_after"] == after
    arms = fixture()
    arms[0].update(swap_before=before, swap_after=after)
    assert decide(arms)["gain_passed"]


@pytest.mark.parametrize("counter", [None, True, -1, 0.5, "2"])
def test_invalid_host_swap_does_not_become_telemetry(counter):
    arms = fixture()
    arms[0]["swap_after"]["swapins"] = counter
    with pytest.raises(ValueError, match="swap counters"):
        decide(arms)


def test_previous_zero_swap_protocol_cannot_be_reused():
    old = {k: v for k, v in bench.PROTOCOL.items() if k != "resource_policy"}
    old["schema"] = "enginetailor.realqa_pair.v1"
    arms = fixture()
    arms[0]["protocol_sha256"] = bench.canonical_hash(old)
    with pytest.raises(ValueError, match="protocol binding"):
        decide(arms)


class Session:
    def __init__(self): self.inputs = []
    def prefill_top1(self, ids): return 2
    def decode_top1(self, token):
        self.inputs.append(token)
        return 151645 if len(self.inputs) == 2 else 3


def test_original_session_teacher_forcing_uses_reference_tokens_even_after_predicted_eos():
    session = Session()
    runner = SimpleNamespace(new_session=lambda: session, mx=SimpleNamespace(synchronize=lambda: None))
    assert list(bench.selected_stream(runner, [1], [151645], teacher_tokens=[10, 11, 12, 13])) == [2, 3, 151645, 3]
    assert session.inputs == [10, 11, 12]


def test_stream_normal_and_teacher_modes_are_same_selected_interface():
    calls, closed = [], []
    def generate(ids, *, max_new_tokens, eos_token_ids, teacher_tokens):
        calls.append((ids, max_new_tokens, eos_token_ids, teacher_tokens))
        try:
            yield 2
            yield 151645
            if teacher_tokens is not None:
                yield 3
        finally:
            closed.append(True)
    runner = SimpleNamespace(stream_tokens=generate, mx=SimpleNamespace(synchronize=lambda: None))
    assert list(bench.selected_stream(runner, [1], [151645])) == [2, 151645]
    assert list(bench.selected_stream(runner, [1], [151645], teacher_tokens=[10, 11, 12])) == [2, 151645, 3]
    assert calls[0][-1] is None and calls[1][-1] == [10, 11, 12]
    assert len(closed) == 2


def test_stream_without_teacher_keyword_is_rejected():
    runner = SimpleNamespace(stream_tokens=lambda ids, max_new_tokens, eos_token_ids: iter([2, 151645]),
                             mx=SimpleNamespace(synchronize=lambda: None))
    with pytest.raises(TypeError):
        list(bench.selected_stream(runner, [1], [151645]))


def test_close_exception_still_drains_trusted_boundary():
    drained = []
    class Stream:
        def __iter__(self): return self
        def __next__(self): return 151645
        def close(self): raise RuntimeError("close failed")
    runner = SimpleNamespace(stream_tokens=lambda *args, **kwargs: Stream(),
                             mx=SimpleNamespace(synchronize=lambda: drained.append(True)))
    with pytest.raises(RuntimeError, match="close failed"):
        list(bench.selected_stream(runner, [1], [151645]))
    assert drained == [True]


def test_partial_arm_failure_preserves_every_completed_observation(tmp_path, monkeypatch):
    output = tmp_path / "arm00.json"
    def fail(*args, state, **kwargs):
        state["rows"].append({"raw_text": "complete saved answer", "output_token_ids": [2, 151645]})
        raise RuntimeError("request failed")
    monkeypatch.setattr(bench, "_run_arm", fail)
    with pytest.raises(RuntimeError):
        bench.run_arm("weights", tmp_path, BASE, 0, 0, "base", output=output)
    partial = json.loads(Path(str(output) + ".partial.json").read_text())
    assert partial["status"] == "failed" and partial["rows"][0]["raw_text"] == "complete saved answer"


@pytest.mark.parametrize("subprocess_path", [False, True])
def test_controller_runs_all40_and_persists_raw_receipt(tmp_path, monkeypatch, subprocess_path):
    root, baseline = tmp_path / "candidate", tmp_path / "base"
    arms = fixture()
    monkeypatch.setattr(bench, "source_pair", lambda *_: (root, BASE, CANDIDATE))
    monkeypatch.setattr(bench, "trusted_inputs", lambda _: INPUTS)
    monkeypatch.setattr(bench, "snapshot_identity", lambda _: IDENTITY)
    monkeypatch.setattr(bench, "runtime_bindings", lambda p: BINDINGS["base" if p == baseline else "candidate"])
    monkeypatch.setattr(bench, "clean_commit", lambda p: BASE if p == baseline else CANDIDATE)
    monkeypatch.setattr(bench, "baseline_worktree", lambda *_: contextlib.nullcontext(baseline))
    calls = []
    def execute(snapshot, tree, source, quartet, position, role):
        calls.append((tree, source, quartet, position, role))
        return arms[len(calls)-1]
    def captured(argv, **kwargs):
        path = Path(argv[argv.index("--arm-output") + 1])
        quartet = int(argv[argv.index("--quartet") + 1])
        position = int(argv[argv.index("--position") + 1])
        index = quartet * 4 + position
        calls.append(index)
        bench.save_json_exclusive(path, arms[index])
        return 0, bench.ARM_PREFIX + json.dumps({"path": str(path.resolve()), "sha256": bench.sha256(path)})
    monkeypatch.setattr(bench, "_run_captured", captured)
    output = tmp_path / "draw"
    result = bench.run_pair("weights", root, arm_executor=None if subprocess_path else execute, output=output)
    assert len(calls) == 40 and result["gain_passed"]
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["status"] == "completed" and len(receipt["artifacts"]) == 43
    assert all(bench.sha256(output / name) == digest for name, digest in receipt["artifacts"].items())
    with pytest.raises(FileExistsError):
        bench.run_pair("weights", root, arm_executor=execute, output=output)


def test_all_measured_warmup_and_native_outputs_join_to_reviewed_full_answers(tmp_path, monkeypatch):
    root, evidence = tmp_path / "candidate", tmp_path / "draw"
    root.mkdir()
    evidence.mkdir()
    worker = root / "runs" / "test" / "realqa" / "worker"
    semantic = root / "runs" / "test" / "semantic"
    semantic.mkdir(parents=True)
    (semantic / "candidate.json").write_text("{}")
    (semantic / "review.json").write_text("{}")
    answers = [{"id": c["id"], "token_ids": [2, 3, 151645], "raw_text": "full answer<eos>",
                "text": "full answer", "finish_reason": "eos"} for c in CASES]
    original = {"source_commit": BASE, "answers": answers}
    candidate = {"source_commit": CANDIDATE, "answers": answers,
                 "selected_api": "Session.prefill_top1/decode_top1"}
    monkeypatch.setattr(gate, "worker_output", lambda _: worker)
    monkeypatch.setattr(gate, "checked_semantic", lambda *_: ({"original_commit": BASE}, original, candidate))
    bench.save_json_exclusive(evidence / "request.json", {"base_commit": BASE, "candidate_commit": CANDIDATE})
    for index, arm in enumerate(fixture()):
        bench.save_json_exclusive(evidence / ("arm%02d.json" % index), arm)
    assert gate.validate_measured_answers(root, evidence)["checked_occurrences"] == 1920
    path = evidence / "arm39.json"
    arm = json.loads(path.read_text())
    arm["native_diagnostic"][-1]["output_token_ids"] = [4, 3, 151645]
    path.write_text(json.dumps(arm))
    with pytest.raises(ValueError, match="meaning-review"):
        gate.validate_measured_answers(root, evidence)


def test_registered_trusted_mode_cannot_bypass_candidate_gain(tmp_path):
    registered = capability("enginetailor.models.mlx.gate_realqa")
    assert registered.trusted_entry and registered.semantic_module.endswith("gate_semantic_realqa")
    validate_invocation("enginetailor.models.mlx.gate_realqa", ["python", "-m",
        "enginetailor.models.mlx.gate_realqa", "--mode=gain"], precision="bf16", fp8_baseline_attr="")
    path = tmp_path / ".task-contract.json"
    contract = {"policy": {"change_class": "candidate", "integration_policy": "eligible_source",
        "source_change_paths": ["enginetailor/models/mlx/m4/engine.py"]}, "acceptance": {
        "gate_module": "enginetailor.models.mlx.gate_realqa", "argv": ["python", "-m",
            "enginetailor.models.mlx.gate_realqa", "--mode=qualify"]}}
    path.write_text(json.dumps(contract))
    with pytest.raises(ValueError): gate.validate_mode_contract(tmp_path, "qualify")
    contract["acceptance"]["argv"][-1] = "--mode=gain"
    path.write_text(json.dumps(contract))
    gate.validate_mode_contract(tmp_path, "gain")


def test_semantic_failure_after_full_draw_blocks_same_source_redraw(tmp_path, monkeypatch):
    worker = tmp_path / "realqa" / "worker"
    worker.parent.mkdir()
    monkeypatch.setattr(gate, "validate_mode_contract", lambda *_: None)
    monkeypatch.setattr(gate, "worker_output", lambda _: worker)
    monkeypatch.setattr(gate, "validate_worker_receipt", lambda *_: {
        "summary": {"candidate_commit": CANDIDATE, "base_commit": BASE}, "receipt_sha256": "worker"})
    attempts = []
    def fail(*args, **kwargs):
        attempts.append(True)
        raise ValueError("measured semantic join failed after complete draw")
    monkeypatch.setattr(gate, "_run", fail)
    with pytest.raises(ValueError, match="semantic join"):
        gate.run("weights", tmp_path)
    markers = list(worker.parent.glob("confirm-*/admission.json"))
    assert len(markers) == 1 and json.loads(markers[0].read_text())["status"] == "failed"
    with pytest.raises(ValueError, match="no redraw"):
        gate.run("weights", tmp_path)
    assert len(attempts) == 1


def test_identical_answers_still_require_reviewer_identity(tmp_path, monkeypatch):
    from enginetailor.models.mlx import gate_semantic_realqa as adapter
    (tmp_path / "review.json").write_text(json.dumps({"reviewer": {"name": "", "kind": "agent", "method": "read complete paired answers"}}))
    monkeypatch.setattr(adapter.semantic, "main", lambda _: 0)
    argv = ["--check-review", "--output", str(tmp_path), "--reference", str(tmp_path)]
    with pytest.raises(ValueError, match="identified"):
        adapter.main(argv)
    (tmp_path / "review.json").write_text(json.dumps({"reviewer": {"name": "reviewer", "kind": "agent", "method": "read complete paired answers"}}))
    assert adapter.main(argv) == 0


def test_missing_frozen_originals_rejects_even_check_review(tmp_path, monkeypatch):
    from enginetailor.models.mlx import gate_semantic_realqa as adapter
    monkeypatch.setattr(adapter.semantic, "reference_directory", lambda _: None)
    with pytest.raises(ValueError, match="frozen originals"):
        adapter.main(["--check-review", "--output", str(tmp_path)])


def test_semantic_adapter_runs_when_the_shared_collector_gains_another_runtime(monkeypatch, tmp_path):
    # The frozen originals bind their producing collector through request.json;
    # the live shared collector may change for other runtimes (docs/HASHING.md).
    from enginetailor.models.mlx import gate_semantic_realqa as adapter
    from orchestrate import semantic_compare as semantic
    calls = []
    monkeypatch.setattr(semantic, "main", lambda argv: calls.append(argv) or 0)
    for name in ("SCRIPT", "frozen_reference", "worker"):
        monkeypatch.setattr(semantic, name, getattr(semantic, name))
    assert semantic.sha256(adapter.ROOT / "orchestrate/semantic_compare.py") != adapter.ORIGINAL_WORKER_SHA256
    assert adapter.main(["--reference", str(tmp_path)]) == 0
    assert calls == [["--reference", str(tmp_path)]]
