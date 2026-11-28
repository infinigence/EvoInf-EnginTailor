"""Fail-closed evidence boundaries for the one-command Mac measurement entry."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from unittest import mock

import pytest

from orchestrate import local_experiment as experiment


def test_config_rejects_model_gate_mismatch_and_path_injection(tmp_path):
    config = experiment.load_config(experiment.DEFAULT_CONFIG)
    for field, value in [("model", "Other/model"), ("variants", ["metal-qk-norm-rope"])]:
        bad = {**config, field: value}
        path = tmp_path / "config.json"
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            experiment.load_config(path)
    bad = copy.deepcopy(config)
    bad["workloads"][0]["name"] = "../outside"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        experiment.load_config(path)


def test_gate_evidence_cannot_turn_failed_or_incomplete_run_green():
    text = 'timing_samples_ms_per_token=[1, 2, 3, 4, 5]\nGATE PASS top1=126/128 median_ms_per_token=3\n'
    assert experiment.parse_gate(text, 0)["median_ms_per_token"] == 3
    failed = experiment.parse_gate("stage=teacher_forced agree=125 total=128 percent=97.656 FAIL\nGATE FAIL\n", 1)
    assert failed["status"] == "failed" and failed["top1"] == "125/128"
    for bad, code in [(text, 1), (text + "GATE FAIL\n", 0),
                      (text.replace("126/128", "125/128"), 0),
                      (text.replace("1, 2, 3, 4, 5", "1, 2, 3, 4"), 0),
                      (text.replace("1, 2, 3, 4, 5", "1, 2, 3, 4, NaN"), 0)]:
        assert experiment.parse_gate(bad, code)["status"] == "failed"


def test_workload_identical_between_control_and_candidate():
    config = experiment.load_config(experiment.DEFAULT_CONFIG)
    for workload in config["workloads"]:
        base = experiment.gate_command(config, workload, "public")
        control = experiment.gate_command(config, workload, "public", negative=True)
        assert control == base + ["--negative-control"]
        candidate = experiment.gate_command(config, workload, experiment.VARIANTS[-1])
        i = candidate.index("--candidate-variant") + 1
        candidate[i] = "public"
        assert candidate == base


def test_timeout_reaps_child_and_records_failure(tmp_path):
    log = tmp_path / "timeout.log"
    code, text = experiment.run_command([sys.executable, "-c", "import time; time.sleep(5)"], log, {}, 0.05)
    assert code == 124 and "EXPERIMENT TIMEOUT" in text


def test_failed_preflight_preserves_report_and_cannot_overwrite(tmp_path):
    config = experiment.load_config(experiment.DEFAULT_CONFIG)
    output = tmp_path / "result"
    with mock.patch.object(experiment, "preflight", side_effect=ValueError("hardware mismatch")):
        assert experiment.run(config, output, ablations=False) == 1
    report = json.loads((output / "summary.json").read_text())
    assert report["status"] == "failed" and report["error"] == "hardware mismatch"
    with pytest.raises(FileExistsError):
        experiment.run(config, output, ablations=False)


def test_metal_lock_excludes_another_process():
    with experiment.metal_lock():
        result = subprocess.run([sys.executable, "-c", "from orchestrate.local_experiment import metal_lock; "
                                 "lock=metal_lock(); lock.__enter__()"], cwd=experiment.ROOT, capture_output=True)
    assert result.returncode != 0
    assert b"holds the Metal lock" in result.stderr


def test_baseline_failure_stops_ablation_dispatch(tmp_path):
    config = experiment.load_config(experiment.DEFAULT_CONFIG)
    config["workloads"] = config["workloads"][:1]
    snapshot = tmp_path / "weights"
    snapshot.mkdir()
    (snapshot / "config.json").write_text("{}")
    calls = []

    def command(argv, log, env, timeout):
        calls.append(argv)
        if "enginetailor.smoke" in argv:
            return 0, "SMOKE PASS"
        if "--negative-control" in argv:
            return 0, "CONTROL PASS: rolled logits rejected"
        return 1, "GATE FAIL"

    with mock.patch.object(experiment, "preflight", return_value={}), \
         mock.patch.object(experiment, "resolve_model", return_value=snapshot), \
         mock.patch.object(experiment.subprocess, "check_output", side_effect=["a" * 40, ""]), \
         mock.patch.object(experiment, "run_command", side_effect=command):
        assert experiment.run(config, tmp_path / "out", ablations=True) == 1
    assert not any(any(v in call for v in experiment.VARIANTS[1:]) for call in calls)
