"""Broker mode never mistakes a logical worker slot for a physical GPU."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest

from orchestrate.campaign import broker, gpu, lifecycle, state, supervisor


def test_worker_shell_explicitly_exports_broker_identity():
    source = (Path(__file__).resolve().parents[1] / "orchestrate" / "spawn.sh").read_text()
    assert "ENGINETAILOR_GPU_RUN=$(printf %q" in source
    assert "ENGINETAILOR_BROKER_SOCKET=$(printf %q" in source
    assert "ENGINETAILOR_BROKER_OWNER=$(printf %q" in source
    assert "$GPU_EXPORT$BROKER_EXPORT" in source


def test_broker_slot_is_cpu_only_and_avoids_local_gpu_probes(monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_GPU_ALLOCATOR", "broker")
    campaign = state.CampaignState("broker-slot")
    with patch.object(gpu, "_hardware_busy", side_effect=AssertionError("local GPU probe")):
        assert gpu.free_count(campaign) == 1
        assert gpu.lease(campaign) == 0
        campaign.tasks["first"] = {"status": "running", "gpus": [0]}
        assert gpu.free_count(campaign) == 0
        with pytest.raises(gpu.NoFreeGPU):
            gpu.lease(campaign)
    with patch.object(gpu, "exclusive_lock", side_effect=AssertionError("local flock")):
        with gpu.exclusive_locks((0,)):
            pass


def test_broker_command_owns_visibility_and_uses_full_resource_bounds(tmp_path):
    env = {"ENGINETAILOR_GPU_RUN": "/usr/bin/true", "ENGINETAILOR_BROKER_SOCKET": "/tmp/broker.sock",
           "ENGINETAILOR_BROKER_OWNER": "research", "CUDA_VISIBLE_DEVICES": "-1",
           "ENGINETAILOR_CAMPAIGN_GPUS": "0", "PATH": "/opt/venv/bin:/usr/bin",
           "ENGINETAILOR_MODEL_DIR": "/weights/qwen3-4b", "ENGINETAILOR_PYTHON": "/opt/venv/bin/python",
           "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED": "1",
           "ENGINETAILOR_SEMANTIC_RUNTIME": "qwen3-cuda", "ENGINETAILOR_SEMANTIC_SUITE": "/target/questions.json"}
    expected = broker.command(env, label="one-gate", mode="exclusive",
                              queue_timeout=120, run_timeout=600,
                              cwd=tmp_path, argv=["python", "-m", "enginetailor.models.qwen3.gate", "128"])
    assert expected[0] == env["ENGINETAILOR_GPU_RUN"]
    assert expected[expected.index("--mode") + 1] == "exclusive"
    assert expected[expected.index("--gpu-count") + 1] == "1"
    assert expected[expected.index("--queue-timeout") + 1] == "120"
    assert expected[expected.index("--run-timeout") + 1] == "600"
    assert "PATH=/opt/venv/bin:/usr/bin" in expected
    assert "ENGINETAILOR_MODEL_DIR=/weights/qwen3-4b" in expected
    assert "ENGINETAILOR_PYTHON=/opt/venv/bin/python" in expected
    assert "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1" in expected
    assert "ENGINETAILOR_SEMANTIC_RUNTIME=qwen3-cuda" in expected
    assert "ENGINETAILOR_SEMANTIC_SUITE=/target/questions.json" in expected
    assert expected[-4:] == ["python", "-m", "enginetailor.models.qwen3.gate", "128"]
    with patch.object(broker.subprocess, "run", return_value=subprocess.CompletedProcess(expected, 0)) as run:
        broker.run(env, label="one-gate", mode="exclusive", queue_timeout=120,
                   run_timeout=600, cwd=tmp_path, argv=expected[-4:])
        assert "ENGINETAILOR_CAMPAIGN_GPUS" not in run.call_args.kwargs["env"]
        assert run.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"] == "-1"
    with pytest.raises(broker.BrokerConfigError, match="CPU-shielded"):
        broker.run({**env, "CUDA_VISIBLE_DEVICES": "0"}, label="one-gate",
                   mode="exclusive", queue_timeout=120, run_timeout=600,
                   cwd=tmp_path, argv=expected[-4:])


def test_broker_receipt_requires_started_and_terminal_events():
    output = ("[gpu-run] accepted job gpuq-123abc label=verify mode=exclusive gpus=1\n"
              "[gpu-run] running on physical GPUs 4 (run limit 1h)\n"
              "verify: ALL GREEN\n"
              "[gpu-run] finished state=completed exit=0\n")
    assert broker.receipt(output) == ("gpuq-123abc", "4", "completed", 0)
    assert broker.receipt(output.split("[gpu-run] finished")[0]) is None


def test_broker_verifier_requires_pinned_cpu_shield():
    task = {"gpu_allocator": "broker", "gpus": [0], "verify_env": {
        "CUDA_VISIBLE_DEVICES": "-1", "ENGINETAILOR_CAMPAIGN_GPUS": "0",
        "ENGINETAILOR_GPU_ALLOCATOR": "broker", "ENGINETAILOR_GPU_RUN": "/usr/bin/true",
        "ENGINETAILOR_BROKER_SOCKET": "/tmp/broker.sock", "ENGINETAILOR_BROKER_OWNER": "research",
        "ENGINETAILOR_PYTHON": sys.executable, "TMPDIR": "/tmp"}}
    env, reason = supervisor.trusted_verify_env(task)
    assert reason == "" and env is not None
    task["verify_env"]["CUDA_VISIBLE_DEVICES"] = "0"
    assert supervisor.trusted_verify_env(task)[0] is None


def _git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def test_existing_target_seed_is_exact_trusted_main_commit(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    (repo / "engine.py").write_text("target = 'qwen3'\n")
    _git(repo, "add", "engine.py")
    _git(repo, "commit", "-qm", "accepted target")
    seed = _git(repo, "rev-parse", "HEAD")
    campaign = state.CampaignState("sm103-replay")
    lifecycle.configure(campaign, repo=repo, target_id="qwen3-sm103",
                        substrate_ref=seed, substrate_kind="existing_target")
    assert campaign.substrate_commit == seed
    assert campaign.substrate_kind == "existing_target"
    lifecycle.validate_state(campaign, repo=repo)
    restored = state.CampaignState.from_dict(campaign.to_dict())
    assert restored.substrate_kind == "existing_target"
    with pytest.raises(lifecycle.LifecycleError, match="exact commit SHA"):
        lifecycle.configure(state.CampaignState("bad-ref"), repo=repo,
                            target_id="qwen3-sm103", substrate_ref="main",
                            substrate_kind="existing_target")
