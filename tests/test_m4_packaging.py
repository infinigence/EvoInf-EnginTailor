"""CPU-only tests for the fixed M4 packaging paired measurement helper."""
import json
import fcntl
import os
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import check_m4_packaging as check


def record(ms=10.0):
    return {"schema": "enginetailor.mlx_decode_benchmark.v1", "workload": check.WORKLOAD.copy(),
        "metric": {"name": "synchronized_decode_ms_per_token", "direction": "lower",
                   "samples_ms_per_token": [ms] * 5, "median_ms_per_token": ms,
                   "tokens_per_second": 1000 / ms, "warmup": 2, "timed_decode_tokens": 127},
        "environment": {"python": "3.14.3", "platform": "Darwin-arm64",
            "mlx_variant": "fusion", "mlx_device": {"device_name": "Apple M4"},
            "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3", "tokenizers": "0.22.0"},
            "runtime_weight_dtypes": {"bfloat16": 310},
            "model": {"repo": "Qwen/Qwen3-0.6B", "revision": check.REVISION,
                      "requested_revision": check.REVISION, "manifest_sha256": "a" * 64,
                      "manifest_algorithm": "sha256", "identity_policy": "revision",
                      "snapshot_size_bytes": 1234, "manifest_file_count": 5,
                      "safetensors_weight_dtypes": {"BF16": {"tensor_count": 310, "element_count": 1234}}}}}


def encoded(row):
    return "human report\nBENCHMARK_JSON " + json.dumps(row) + "\n"


def test_parse_and_exact_boundaries():
    assert check.parse_benchmark(encoded(record())) == record()
    assert check.decide([1.01, 1.01, 1.01, 1.0, 1.03])["status"] == "pass"
    assert check.decide([1.011] * 5)["status"] == "fail"
    assert check.decide([0.9] * 4 + [1.031])["status"] == "fail"


@pytest.mark.parametrize("mutate", [
    lambda r: r["workload"].update(steps=129),
    lambda r: r["metric"].update(samples_ms_per_token=[10] * 4),
    lambda r: r["metric"].update(samples_ms_per_token=[10] * 4 + [float("nan")]),
    lambda r: r["metric"].update(median_ms_per_token=9),
    lambda r: r["metric"].update(tokens_per_second=50),
    lambda r: r["metric"].update(warmup=0),
    lambda r: r["metric"].update(timed_decode_tokens=128),
    lambda r: r["environment"].update(runtime_weight_dtypes={"float32": 310}),
    lambda r: r["environment"]["model"].update(revision="b" * 40),
    lambda r: r["environment"]["model"].update(manifest_sha256="not-a-digest"),
    lambda r: r["environment"].update(mlx_device={"device_name": "Apple M2"}),
])
def test_reject_bad_record(mutate):
    row = record()
    mutate(row)
    with pytest.raises(ValueError):
        check.parse_benchmark(encoded(row))


def test_no_record_or_duplicate_record():
    for value in ("", encoded(record()) * 2):
        with pytest.raises(ValueError, match="exactly one"):
            check.parse_benchmark(value)


def test_ratios_require_five_finite_positive_pairs():
    for ratios in ([1] * 4, [1] * 6, [1] * 4 + [0], [1] * 4 + [float("inf")]):
        with pytest.raises(ValueError):
            check.decide(ratios)


def fake_setup(monkeypatch, tmp_path, *, fail_at=None, drift_at=None):
    baseline, candidate = tmp_path / "base", tmp_path / "candidate"
    baseline.mkdir()
    candidate.mkdir()
    calls = []
    monkeypatch.setattr(check, "LOCK", tmp_path / "metal.lock")
    monkeypatch.setattr(check, "clean_commit", lambda p: "a" * 40 if p == baseline else "b" * 40)

    def run(argv, **kw):
        arm = "A" if kw["cwd"] == baseline else "B"
        calls.append(arm)
        assert argv[1:] == list(check.COMMAND)
        assert len(kw["pass_fds"]) == 1
        assert os.fstat(kw["pass_fds"][0]).st_ino == (tmp_path / "metal.lock").stat().st_ino
        with (tmp_path / "metal.lock").open() as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert kw["env"]["HF_HUB_OFFLINE"] == "1"
        assert "PYTHONPATH" not in kw["env"]
        row = record(10 if arm == "A" else 10.01)
        if len(calls) == drift_at:
            row["environment"]["model"]["manifest_sha256"] = "b" * 64
        kw["stdout"].write(encoded(row))
        return SimpleNamespace(returncode=1 if len(calls) == fail_at else 0)

    monkeypatch.setattr(check.subprocess, "run", run)
    return baseline, candidate, calls


def test_fixed_pair_order_and_raw_evidence(monkeypatch, tmp_path):
    baseline, candidate, calls = fake_setup(monkeypatch, tmp_path)
    output = tmp_path / "result"
    report = check.run_set(baseline, candidate, output)
    assert report["status"] == "pass"
    assert "".join(calls) == "ABBAABBAAB"
    assert len(report["arms"]) == 10
    assert len(report["ratios"]) == 5
    assert all(a["log_sha256"] == check.digest(output / a["log"]) for a in report["arms"])
    assert json.loads((output / "report.json").read_text())["status"] == "pass"
    with pytest.raises(FileExistsError):
        check.run_set(baseline, candidate, output)
    assert len(calls) == 10  # existing output cannot silently repeat the trial


@pytest.mark.parametrize("kind", ["exit", "identity", "source"])
def test_failed_trial_records_failure_without_retry(monkeypatch, tmp_path, kind):
    baseline, candidate, calls = fake_setup(monkeypatch, tmp_path,
        fail_at=2 if kind == "exit" else None, drift_at=2 if kind == "identity" else None)
    if kind == "source":
        monkeypatch.setattr(check, "clean_commit", lambda p:
            "c" * 40 if len(calls) >= 2 else ("a" * 40 if p == baseline else "b" * 40))
    report = check.run_set(baseline, candidate, tmp_path / "result")
    assert report["status"] == "fail"
    assert report["error"]
    assert len(calls) == 2
    assert len(report["arms"]) == 2


def test_identity_ignores_path_only():
    a, b = record(), deepcopy(record())
    a["environment"]["model"]["path"] = "/cache/a"
    b["environment"]["model"]["path"] = "/cache/b"
    assert check.identity(a) == check.identity(b)
    b["environment"]["packages"]["mlx"] = "different"
    assert check.identity(a) != check.identity(b)


def test_timeout_keeps_raw_log_and_failure(monkeypatch, tmp_path):
    baseline, candidate, _ = fake_setup(monkeypatch, tmp_path)

    def timed_out(argv, **kwargs):
        kwargs["stdout"].write("partial benchmark\n")
        raise check.subprocess.TimeoutExpired(argv, 1800)

    monkeypatch.setattr(check.subprocess, "run", timed_out)
    output = tmp_path / "result"
    report = check.run_set(baseline, candidate, output)
    assert report["status"] == "fail"
    assert report["error"].startswith("TimeoutExpired")
    assert len(report["arms"]) == 1
    arm = report["arms"][0]
    assert (output / arm["log"]).read_text() == "partial benchmark\n"
    assert arm["log_sha256"] == check.digest(output / arm["log"])
