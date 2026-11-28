import datetime as dt
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

from orchestrate.campaign import manager_health as health


SESSION = "12345678-1234-4234-8234-123456789abc"


def transcript(tmp_path, models, *, age=0):
    now = dt.datetime.now(dt.timezone.utc)
    binding = {"backend": "claude", "session_id": SESSION, "config_dir": str(tmp_path / "config"),
               "cwd": str(tmp_path / "project with spaces"), "created_after_ms": 0, "processes": []}
    path = health.claude_transcript(Path(binding["config_dir"]), Path(binding["cwd"]), SESSION)
    path.parent.mkdir(parents=True)
    path.write_text("".join(json.dumps({"type": "assistant", "sessionId": SESSION,
                                     "timestamp": (now - dt.timedelta(seconds=age)).isoformat(),
                                     "message": {"model": model, "content": "private transcript text"}}) + "\n"
                            for model in models))
    directory = tmp_path / "campaign"
    directory.mkdir()
    health.write_json(directory / "campaign_state.json", {
        "name": "health-test", "status": "running", "tasks": {},
        "created_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "budget": {"max_wall_hours": 1}})
    health.write_json(directory / "manager-launch.json", binding)
    return directory, binding, path, now


@pytest.mark.parametrize("models,age,reason", [
    (["model-a"], 0, "manager_active"),
    (["model-a"], 601, "manager_activity_stale"),
    (["model-a", "<synthetic>", "<synthetic>", "<synthetic>"], 0, "agent_api_failing"),
    (["<synthetic>", "<synthetic>", "<synthetic>", "model-a"], 0, "manager_active"),
])
def test_claude_health_uses_exact_transcript_and_shared_decisions(tmp_path, models, age, reason):
    directory, binding, path, now = transcript(tmp_path, models, age=age)
    before = (directory / "campaign_state.json").read_bytes()
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}), \
         patch.object(health, "exact_goal", side_effect=AssertionError("Claude must not read Codex goals")):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now)
    assert report["reason"] == reason
    assert report["action"] == ("none" if reason == "manager_active" else "owner_required")
    assert "private transcript text" not in json.dumps(report)
    assert (directory / "campaign_state.json").read_bytes() == before


def test_partial_append_does_not_hide_prior_api_failure(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["<synthetic>"] * 3)
    with path.open("a") as handle:
        handle.write('{"type":')
    assert health.claude_activity(binding)["api_failing"] is True


def test_transcript_must_match_session_and_launch_time(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    binding["created_after_ms"] = int(now.timestamp() * 1000) + 1
    with pytest.raises(ValueError, match="not been observed"):
        health.claude_activity(binding)
    binding["created_after_ms"] = 0
    path.write_text(path.read_text().replace(SESSION, "another-session"))
    with pytest.raises(ValueError, match="session mismatch"):
        health.claude_activity(binding)


def test_missing_transcript_requires_owner_review(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    path.rename(path.with_suffix(".saved"))
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now)
    assert (report["action"], report["reason"]) == ("owner_required", "transcript_unreadable")


def test_api_failure_is_not_excused_by_active_workers():
    assert health.decision(status="running", window_open=True,
                           process={"session_present": True, "command": "claude"},
                           goal={"status": "active", "api_failing": True}, jobs=[],
                           active_tasks=["worker"], idle_seconds=0) == ("owner_required", "agent_api_failing")


def test_reusing_another_backend_session_does_not_certify_launch(tmp_path):
    directory, binding, path, now = transcript(tmp_path, ["model-a"])
    with patch.object(health, "manager_process", return_value={"session_present": True, "command": "claude"}):
        report = health.inspect(directory, tmp_path / "missing.sqlite", now, backend="codex")
    assert (report["action"], report["reason"]) == ("owner_required", "manager_backend_mismatch")


def test_bind_launch_records_exact_session_without_transcript_text(tmp_path, monkeypatch):
    config = tmp_path / "config"
    path = health.claude_transcript(config, tmp_path, SESSION)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"type": "assistant", "sessionId": SESSION,
                                "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
                                "message": {"model": "model-a", "content": "private transcript text"}}) + "\n")
    directory = tmp_path / "campaigns" / "health-test"
    directory.mkdir(parents=True)
    (directory / ".manager-goal.txt").write_text("Manage until terminal\n")
    monkeypatch.delenv("ENGINETAILOR_AGENT_PROFILE", raising=False)
    monkeypatch.setattr(health, "campaign_dir", lambda name: directory)
    monkeypatch.setattr(health, "manager_process", lambda session: {
        "session_present": True, "pane_pid": 123, "process_identity": "fixed-process", "descendants": []})
    monkeypatch.setattr(sys, "argv", ["manager_health", "bind-launch", "--name", "health-test",
                                    "--backend", "claude", "--session-id", SESSION,
                                    "--created-after-ms", "0", "--config-dir", str(config),
                                    "--model", "model-a", "--effort", "xhigh"])
    assert health.main() == 0
    binding = health.read_json(directory / "manager-launch.json")
    assert binding["backend"] == "claude"
    assert binding["session_id"] == SESSION
    assert binding["cwd"] == str(tmp_path.resolve())
    assert binding["agent"]["model"] == "model-a"
    assert "private transcript text" not in json.dumps(binding)
