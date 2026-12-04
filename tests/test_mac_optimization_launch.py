import json
from pathlib import Path
from unittest import mock

from orchestrate import reproduce_campaign as repro


CONFIG = Path(__file__).resolve().parents[1] / "targets/qwen3-06b-m4-bf16/optimization.json"


def test_wrapper_help_needs_no_python_environment(tmp_path, monkeypatch):
    import subprocess
    monkeypatch.setenv("ENGINETAILOR_PYTHON", str(tmp_path / "does-not-exist"))
    script = CONFIG.parents[2] / "scripts/optimize_mac.sh"
    result = subprocess.run(["/bin/bash", str(script), "--help"], cwd=tmp_path,
                            text=True, capture_output=True)
    assert result.returncode == 0
    assert "--check" in result.stdout
    assert "not the inference model" in result.stdout


def test_wrapper_check_cannot_dispatch_run_and_preserves_spaced_paths(tmp_path, monkeypatch):
    import subprocess
    import sys
    fake = tmp_path / "prepared environment" / "bin" / "python"
    fake.parent.mkdir(parents=True)
    fake.write_text(f"#!{sys.executable}\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n")
    fake.chmod(0o755)
    monkeypatch.setenv("ENGINETAILOR_PYTHON", str(fake))
    script = CONFIG.parents[2] / "scripts/optimize_mac.sh"
    result = subprocess.run(["/bin/bash", str(script), "--snapshot", "/weights/with spaces", "--check"],
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    argv = json.loads(result.stdout)
    assert argv[:4] == ["-m", "enginetailor", "reproduce", "check"]
    assert "run" not in argv
    assert "--check" not in argv
    assert argv[argv.index("--snapshot") + 1] == "/weights/with spaces"


def test_explicit_agent_and_budget_arguments_reach_campaign():
    with mock.patch.object(repro, "run_campaign", return_value=0) as run:
        assert repro.main(["run", str(CONFIG), "--offline", "--detach",
                           "--agent", "codex", "--model", "gpt-6.1-sol", "--effort", "xhigh",
                           "--name", "ablation-a", "--max-tasks", "4", "--max-hours", "2",
                           "--semantic-review"]) == 0
    target = run.call_args.args[0]
    assert target.name == "ablation-a"
    assert target.budget == {"max_tasks": 4, "max_wall_hours": 2, "max_parallel_workers": 1}
    assert run.call_args.kwargs["model"] == "gpt-6.1-sol"
    assert run.call_args.kwargs["effort"] == "xhigh"
    assert run.call_args.kwargs["semantic_review"] is True
    assert run.call_args.kwargs["offline"] is True
    assert target.lock == str(Path.home() / ".cache/enginetailor/metal-measure.lock")


def test_shell_injection_and_unbounded_budget_are_rejected_before_launch():
    with mock.patch.object(repro, "run_campaign") as run:
        for extra in (["--model", "bad;touch /tmp/no"], ["--name", "../escape"],
                      ["--max-hours", "nan"], ["--max-tasks", "0"]):
            assert repro.main(["run", str(CONFIG), *extra]) == 1
        run.assert_not_called()


def test_claude_model_identifier_and_backend_reach_campaign():
    with mock.patch.object(repro, "run_campaign", return_value=0) as run:
        assert repro.main(["run", str(CONFIG), "--agent", "claude", "--model", "model-a[1m]"]) == 0
    assert run.call_args.kwargs["agent"] == "claude"
    assert run.call_args.kwargs["model"] == "model-a[1m]"


def test_profile_argument_is_scoped_to_launch_instead_of_global_environment(tmp_path, monkeypatch):
    import os
    monkeypatch.delenv("ENGINETAILOR_AGENT_PROFILE", raising=False)
    profile = tmp_path / "agents.json"
    with mock.patch.object(repro, "run_campaign", return_value=0) as run:
        assert repro.main(["run", str(CONFIG), "--agent-profile", str(profile)]) == 0
    assert run.call_args.kwargs["agent_profile"] == profile.resolve()
    assert "ENGINETAILOR_AGENT_PROFILE" not in os.environ


def test_review_environment_is_pinned_for_supervisor_not_stale_ambient():
    from orchestrate.campaign import supervisor
    keys = {"ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED", "ENGINETAILOR_SEMANTIC_BASELINE",
            "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT", "ENGINETAILOR_SEMANTIC_REFERENCE",
            "SDKROOT", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"}
    assert keys <= supervisor._VERIFY_ENV_KEYS


def test_intake_exact_target_and_local_config_agree():
    from orchestrate.optimization_intake import load_intake
    target = repro.load_target(CONFIG)
    intake = load_intake(CONFIG.parent / "ecosystem/intake.json")
    from orchestrate.campaign.ecosystem import _require_nested_material_in_repo
    _require_nested_material_in_repo(intake, intake_path=CONFIG.parent / "ecosystem/intake.json",
                                     repo_root=CONFIG.parents[2])
    for item in intake.snapshots:
        assert not Path(item.artifact.path).is_absolute()
    for decision in intake.decisions:
        assert all(not Path(item.path).is_absolute() for item in decision.evidence)
    raw = intake.to_dict()["target"]
    assert raw["model"] == target.repo_id
    assert raw["model_revision"] == target.revision
    assert raw["accelerator"] == target.device_name
    assert raw["workload"] == "chat-p512-o128-b1"
    assert raw["accelerator_count"] == target.budget["max_parallel_workers"] == 1


def test_preflight_accepts_uv_indented_lock_comments():
    import subprocess
    target = repro.load_target(CONFIG)
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        if "print(json.dumps(mx.device_info()))" in argv[-1]:
            output = json.dumps({"device_name": target.device_name, "memory_size": target.memory_bytes})
        elif "from enginetailor.models.mlx import runner" in argv[-1]:
            output = json.dumps({"model": target.repo_id, "revision": target.revision,
                                 **{k: target.workload[k] for k in ("prompt_tokens", "steps", "max_context")}})
        else:
            output = ""
        return subprocess.CompletedProcess(argv, 0, output, "")
    with mock.patch.object(repro, "_venv_python", return_value=Path("/fake/bin/python")), \
         mock.patch.object(repro.shutil, "which", return_value="/fake/bin/tool"), \
         mock.patch.object(repro, "_run", side_effect=run):
        repro.preflight(target, require_main=False)
    lock_script = calls[-1][2]
    # Production runs this script as `python -c` at module scope. A bare exec()
    # from inside this function puts the imports in the function's locals, and
    # the list comprehension below cannot see `m` there on Python 3.11. Pass an
    # empty globals dict so the script sees the module-level namespace.
    with mock.patch("importlib.metadata.version", return_value="1.0"), \
         mock.patch.object(Path, "read_text", return_value="# generated\nexample==1.0\n    # via dependency\n"), \
         mock.patch("sys.argv", ["-c", "fake.lock"]):
        exec(lock_script, {})


def test_created_goal_without_inference_is_not_live(tmp_path):
    import sqlite3
    from orchestrate.codex_goal_state import goal_was_created
    database = tmp_path / "goals.sqlite"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE thread_goals (objective TEXT, created_at_ms INTEGER, status TEXT, tokens_used INTEGER)")
        connection.execute("INSERT INTO thread_goals VALUES ('target', 100, 'active', 0)")
    args = dict(database=database, objective="target", created_after_ms=100, require_activity=True)
    assert not goal_was_created(**args)
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE thread_goals SET tokens_used=200")
    assert goal_was_created(**args)
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE thread_goals SET status='paused'")
    assert not goal_was_created(**args)


def test_desktop_cli_selected_and_explicit_binary_respected(tmp_path, monkeypatch):
    desktop = tmp_path / "Desktop App" / "codex"
    desktop.parent.mkdir()
    desktop.write_text("#!/bin/sh\nexit 0\n")
    desktop.chmod(0o755)
    monkeypatch.delenv("ENGINETAILOR_CODEX_BIN", raising=False)
    monkeypatch.setattr(repro, "DESKTOP_CODEX", desktop)
    assert repro._codex_binary() == desktop
    explicit = tmp_path / "other-codex"
    explicit.write_bytes(desktop.read_bytes())
    explicit.chmod(0o755)
    monkeypatch.setenv("ENGINETAILOR_CODEX_BIN", str(explicit))
    assert repro._codex_binary() == explicit
