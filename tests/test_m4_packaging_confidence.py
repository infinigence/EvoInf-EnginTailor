"""CPU-only checks for the new prospective 20-pair protocol."""
import fcntl
import json
import math
import os
from types import SimpleNamespace

import pytest

from scripts import check_m4_packaging_confidence as check


def record(ms=10.0):
    return {"schema": "enginetailor.mlx_decode_benchmark.v1", "workload": check.original.WORKLOAD.copy(),
        "metric": {"name": "synchronized_decode_ms_per_token", "direction": "lower",
                   "samples_ms_per_token": [ms] * 5, "median_ms_per_token": ms,
                   "tokens_per_second": 1000 / ms, "warmup": 2, "timed_decode_tokens": 127},
        "environment": {"python": "3.14.3", "platform": "Darwin-arm64",
            "mlx_variant": "fusion", "mlx_device": {"device_name": "Apple M4"},
            "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3", "tokenizers": "0.22.0"},
            "runtime_weight_dtypes": {"bfloat16": 310},
            "model": {"repo": "Qwen/Qwen3-0.6B", "revision": check.original.REVISION,
                      "requested_revision": check.original.REVISION, "manifest_sha256": "a" * 64,
                      "manifest_algorithm": "sha256", "identity_policy": "revision",
                      "snapshot_size_bytes": 1234, "manifest_file_count": 5,
                      "safetensors_weight_dtypes": {"BF16": {"tensor_count": 310, "element_count": 1234}}}}}


def test_t_critical_by_independent_student_pdf_integration():
    # Composite Simpson integration, independent of SciPy or decision code.
    df, panels = 19, 10000
    h = check.T_CRITICAL / panels
    normalization = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    def pdf(x):
        return normalization * (1 + x*x/df) ** (-(df + 1) / 2)
    area = h / 3 * (pdf(0) + pdf(check.T_CRITICAL) + sum(
        (4 if i % 2 else 2) * pdf(i*h) for i in range(1, panels)))
    assert 0.5 + area == pytest.approx(0.95, abs=2e-13)


def test_formula_and_noisy_flat_pass():
    ratios = [math.exp(x / 1000) for x in (-20, 20, -10, 10) * 5]
    logs = [math.log(x) for x in ratios]
    mean = sum(logs) / 20
    sample_variance = sum((x - mean)**2 for x in logs) / 19
    expected = math.exp(mean + 1.729132811521367 * math.sqrt(sample_variance / 20))
    report = check.decide(ratios)
    assert report["upper_geometric_mean_ratio_95"] == pytest.approx(expected, abs=1e-15)
    assert report["status"] == "pass"
    assert report["maximum_ratio_observed"] > 1.02


def test_stable_two_percent_regression_fails_median():
    result = check.decide([1.02] * 20)
    assert result["status"] == "fail"
    assert result["median_pass"] is False


def test_single_large_outlier_fails_confidence_and_is_not_dropped():
    result = check.decide([1.0] * 19 + [1.25])
    assert result["median_pass"] is True
    assert result["confidence_bound_pass"] is False
    assert result["status"] == "fail"
    assert result["ratios"][-1] == 1.25
    with pytest.raises(ValueError):
        check.decide(result["ratios"][:-1])


@pytest.mark.parametrize("ratios", [[1.0]*19, [1.0]*21, [1.0]*19+[0],
    [1.0]*19+[float("nan")], [1.0]*19+[float("inf")], [1.0]*19+[True]])
def test_decision_requires_exact_finite_positive_pairs(ratios):
    with pytest.raises(ValueError):
        check.decide(ratios)


def setup_fake(monkeypatch, tmp_path, mutate=None, fail_at=None, source_drift=False):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    calls = []
    monkeypatch.setattr(check, "LOCK", tmp_path / "metal.lock")
    monkeypatch.setattr(check, "clean_commit", lambda p:
        "c"*40 if source_drift and len(calls) >= 40 else ("a"*40 if p == a else "b"*40))

    def run(argv, **kwargs):
        arm = "A" if kwargs["cwd"] == a else "B"
        calls.append(arm)
        assert argv[1:] == list(check.original.COMMAND)
        assert len(kwargs["pass_fds"]) == 1
        assert os.fstat(kwargs["pass_fds"][0]).st_ino == check.LOCK.stat().st_ino
        with check.LOCK.open() as second:
            with pytest.raises(BlockingIOError):
                fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert "PYTHONPATH" not in kwargs["env"]
        assert kwargs["env"]["HF_HUB_OFFLINE"] == "1"
        row = record(10 if arm == "A" else 10.001)
        if mutate and len(calls) == 40:
            mutate(row)
        kwargs["stdout"].write("BENCHMARK_JSON " + json.dumps(row) + "\n")
        return SimpleNamespace(returncode=1 if len(calls) == fail_at else 0)

    monkeypatch.setattr(check.subprocess, "run", run)
    return a, b, calls


def test_complete_order_evidence_and_no_redraw(monkeypatch, tmp_path):
    a, b, calls = setup_fake(monkeypatch, tmp_path)
    output = tmp_path / "result"
    report = check.run_set(a, b, output)
    assert report["status"] == "pass"
    assert report["schema"] == "enginetailor.m4_packaging_confirmation.v1"
    assert "".join(calls) == "ABBA" * 10
    assert len(report["arms"]) == 40 and len(report["pairs"]) == 20
    assert report["protocol"]["individual_ratio_limit"] is None
    assert report["protocol"]["required_independent_sets"] == 2
    assert report["original_helper_sha256"] == check.original.digest(check.original.__file__)
    assert report["helper_sha256"] == check.original.digest(check.__file__)
    for arm in report["arms"]:
        assert arm["log_sha256"] == check.original.digest(output / arm["log"])
        assert len(arm["benchmark"]["metric"]["samples_ms_per_token"]) == 5
    with pytest.raises(FileExistsError):
        check.run_set(a, b, output)
    assert len(calls) == 40


@pytest.mark.parametrize("mutate", [
    lambda r: r["workload"].update(steps=129),
    lambda r: r["metric"].update(samples_ms_per_token=[10] * 4),
    lambda r: r["metric"].update(samples_ms_per_token=[10]*4+[float("nan")]),
    lambda r: r["metric"].update(median_ms_per_token=7),
    lambda r: r["metric"].update(warmup=1),
    lambda r: r["metric"].update(timed_decode_tokens=128),
    lambda r: r["metric"].update(peak_memory_bytes=float("nan")),
    lambda r: r["environment"].update(runtime_weight_dtypes={"float32": 310}),
    lambda r: r["environment"]["model"].update(revision="b"*40),
    lambda r: r["environment"]["model"].update(manifest_sha256="b"*64),
    lambda r: r["environment"]["packages"].update(mlx="changed"),
    lambda r: r["environment"].update(mlx_device={"device_name": "Apple M2"}),
])
def test_late_protocol_drift_fails_without_omitting_last_pair(monkeypatch, tmp_path, mutate):
    a, b, calls = setup_fake(monkeypatch, tmp_path, mutate=mutate)
    output = tmp_path / "result"
    report = check.run_set(a, b, output)
    assert report["status"] == "fail" and report["error"]
    assert len(calls) == 40 and len(report["pairs"]) == 19
    assert len(report["arms"]) == 40
    assert json.loads((output / "report.json").read_text())["status"] == "fail"


@pytest.mark.parametrize("source_drift", [False, True])
def test_late_process_or_source_failure_preserves_failed_receipt(monkeypatch, tmp_path, source_drift):
    a, b, calls = setup_fake(monkeypatch, tmp_path,
        fail_at=None if source_drift else 40, source_drift=source_drift)
    report = check.run_set(a, b, tmp_path / "result")
    assert report["status"] == "fail" and report["error"]
    assert len(calls) == 40 and len(report["arms"]) == 40
    assert len(report["pairs"]) == 19


def test_imported_helper_identity_checked_during_run(monkeypatch, tmp_path):
    a, b, calls = setup_fake(monkeypatch, tmp_path)
    real_digest = check.original.digest
    monkeypatch.setattr(check.original, "digest", lambda path:
        "f"*64 if str(path) == str(check.original.__file__) and calls else real_digest(path))
    report = check.run_set(a, b, tmp_path / "result")
    assert report["status"] == "fail"
    assert "helper changed" in report["error"]
    assert len(calls) == 1
