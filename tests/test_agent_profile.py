import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from orchestrate.campaign import agent_profile as profiles


def profile_file(tmp_path):
    private = tmp_path / "agent.env"
    private.write_text("ANTHROPIC_AUTH_TOKEN=sk-test\nANTHROPIC_BASE_URL=dummy-endpoint\n")
    private.chmod(0o600)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"schema_version": 1, "agents": {
        "planner": {"backend": "claude", "model": "model-a[1m]", "effort": "xhigh",
                    "env_file": str(private), "config_dir": str(tmp_path / "planner")},
        "builder": {"backend": "codex", "model": "model-b", "effort": "high"}},
        "roles": {"manager": "planner", "worker": "builder",
                  "first_chaser": "planner", "second_chaser": "builder"}}))
    return path


def test_metadata_and_shell_settings_never_expose_private_values(tmp_path):
    profile = profiles.load_profile(profile_file(tmp_path))
    for role in profile.roles:
        public = json.dumps(profile.agent(role).metadata()) + profiles.shell_settings(profile, role)
        assert "sk-test" not in public
        assert "dummy-endpoint" not in public
        assert "agent.env" not in public
    assert profile.agent("manager").metadata()["env_keys"] == ["ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL"]


@pytest.mark.parametrize("mode", [0o400, 0o640, 0o644])
def test_private_environment_requires_0600(tmp_path, mode):
    path = profile_file(tmp_path)
    (tmp_path / "agent.env").chmod(mode)
    with pytest.raises(ValueError, match="0600"):
        profiles.load_profile(path)


@pytest.mark.parametrize("text", ["UNLISTED=sk-test", "sk-test", "OPENAI_API_KEY=sk-test\nOPENAI_API_KEY=again"])
def test_invalid_environment_is_rejected_without_quoting_content(tmp_path, text):
    path = profile_file(tmp_path)
    (tmp_path / "agent.env").write_text(text)
    with pytest.raises(ValueError) as error:
        profiles.load_profile(path)
    assert "sk-test" not in str(error.value)


def test_worker_does_not_inherit_manager_credentials_or_config(tmp_path):
    profile = profiles.load_profile(profile_file(tmp_path))
    inherited = {"PATH": "/bin", "ANTHROPIC_AUTH_TOKEN": "sk-test", "CODEX_HOME": "/manager", "CLAUDE_CONFIG_DIR": "/manager"}
    assert profile.agent("worker").environment(inherited) == {"PATH": "/bin"}
    manager = profile.agent("manager").environment(inherited)
    assert manager["ANTHROPIC_AUTH_TOKEN"] == "sk-test"
    assert manager["CLAUDE_CONFIG_DIR"] == str(tmp_path / "planner")
    assert "CODEX_HOME" not in manager


@pytest.mark.parametrize("change", ["schema", "role", "backend", "model", "path"])
def test_profile_rejects_invalid_schema_and_role_inputs(tmp_path, change):
    path = profile_file(tmp_path)
    value = json.loads(path.read_text())
    if change == "schema":
        value["schema_version"] = True
    elif change == "role":
        value["roles"]["manager"] = "absent"
    else:
        key, invalid = {"backend": ("backend", "other"), "model": ("model", "bad;command"), "path": ("config_dir", "relative")}[change]
        value["agents"]["planner"][key] = invalid
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError):
        profiles.load_profile(path)


def test_exec_supplies_private_environment_only_to_selected_child(tmp_path):
    path = profile_file(tmp_path)
    command = [sys.executable, "-m", "orchestrate.campaign.agent_profile", "exec", "--role", "manager", "--",
               sys.executable, "-c", "import os; assert os.environ['ANTHROPIC_AUTH_TOKEN']=='sk-test'; print('child-ok')"]
    result = subprocess.run(command, env={**os.environ, "ENGINETAILOR_AGENT_PROFILE": str(path)}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "child-ok\n"
    assert "sk-test" not in result.stderr


def test_no_profile_preserves_existing_environment():
    assert profiles.load_profile(environ={}) is None


def test_dispatch_resolves_profile_before_pinning_worker_metadata(tmp_path):
    from orchestrate.campaign.dispatch import resolve_worker_model_effort
    path = profile_file(tmp_path)
    value = json.loads(path.read_text())
    value["roles"]["worker"] = "planner"
    path.write_text(json.dumps(value))
    env = {"ENGINETAILOR_AGENT_PROFILE": str(path), "ENGINETAILOR_CAMPAIGN_WORKER": "codex"}
    assert resolve_worker_model_effort(None, environ=env) == ("claude", "model-a[1m]", "xhigh")
    for overrides in ({"worker": "codex"}, {"model": "another-model"}, {"effort": "low"}):
        with pytest.raises(ValueError, match="overrides differ"):
            resolve_worker_model_effort(overrides.get("worker"), model=overrides.get("model"),
                                      effort=overrides.get("effort"), environ=env)


def pool_file(tmp_path, *, subagents=None, extra=None):
    private = tmp_path / "gateway.env"
    private.write_text("ANTHROPIC_AUTH_TOKEN=sk-test\nANTHROPIC_BASE_URL=dummy-endpoint\n")
    private.chmod(0o600)
    agents = {
        "opus": {"backend": "claude", "model": "gateway-a/claude-opus-5-5", "effort": "xhigh",
                 "env_file": str(private)},
        "kimi": {"backend": "claude", "model": "provider-a/model-a", "effort": "xhigh", "env_file": str(private)},
        "helper": {"backend": "claude", "model": "provider-b/helper-flash", "effort": "", "env_file": str(private)},
    }
    if subagents is not None:
        agents["kimi"]["subagents"] = subagents
    agents.update(extra or {})
    path = tmp_path / "pool.json"
    path.write_text(json.dumps({"schema_version": 1, "agents": agents,
                                "roles": {"manager": "opus", "worker": "kimi", "reviewer": "helper"}}))
    return path


def test_pool_accepts_gateway_namespaced_models_and_open_roles(tmp_path):
    profile = profiles.load_profile(pool_file(tmp_path))
    assert profile.agent("worker").spec() == "claude/provider-a/model-a:xhigh"
    assert profile.agent("reviewer").spec() == "claude/provider-b/helper-flash"
    assert profile.member("opus").model == "gateway-a/claude-opus-5-5"
    with pytest.raises(ValueError, match="no role"):
        profile.agent("first_chaser")
    with pytest.raises(ValueError, match="no member"):
        profile.member("absent")
    for model in ("a/b/c", "/kimi", "ns/", "ns/model;rm"):
        assert not profiles.MODEL_RE.fullmatch(model)


def test_agy_members_accept_two_hop_gateway_labels_only(tmp_path):
    path = tmp_path / "pool.json"
    entry = {"backend": "agy", "model": "gateway/gemini-2/gemini-4-neon", "effort": "high"}
    path.write_text(json.dumps({"schema_version": 1, "agents": {"neon": entry},
                                "roles": {"manager": "neon", "worker": "neon"}}))
    assert profiles.load_profile(path).agent("worker").spec() == "agy/gateway/gemini-2/gemini-4-neon:high"
    for model in ("a/b/c/d", "gateway//x", "gateway/x;rm"):
        path.write_text(json.dumps({"schema_version": 1, "agents": {"neon": dict(entry, model=model)},
                                    "roles": {"manager": "neon", "worker": "neon"}}))
        with pytest.raises(ValueError):
            profiles.load_profile(path)
    path.write_text(json.dumps({"schema_version": 1, "agents": {"c": {"backend": "claude", "model": "a/b/c", "effort": ""}},
                                "roles": {"manager": "c", "worker": "c"}}))
    with pytest.raises(ValueError):
        profiles.load_profile(path)


def test_pool_requires_manager_and_worker(tmp_path):
    path = pool_file(tmp_path)
    value = json.loads(path.read_text())
    del value["roles"]["worker"]
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="manager and worker"):
        profiles.load_profile(path)


def test_subagent_aliases_resolve_to_pool_models_without_leaking_values(tmp_path):
    profile = profiles.load_profile(pool_file(tmp_path, subagents={"sonnet": "helper", "opus": "opus"}))
    kimi = profile.member("kimi")
    assert kimi.metadata()["subagents"] == {"opus": "gateway-a/claude-opus-5-5", "sonnet": "provider-b/helper-flash"}
    environment = kimi.environment({"ANTHROPIC_DEFAULT_SONNET_MODEL": "stale"})
    assert environment["ANTHROPIC_DEFAULT_SONNET_MODEL"] == "provider-b/helper-flash"
    assert environment["ANTHROPIC_DEFAULT_OPUS_MODEL"] == "gateway-a/claude-opus-5-5"
    assert "sk-test" not in json.dumps(kimi.metadata())


@pytest.mark.parametrize("subagents, extra", [
    ({"sonnet": "absent"}, None),
    ({"turbo": "helper"}, None),
    ({"sonnet": "codex"}, {"codex": {"backend": "codex", "model": "model-b", "effort": "high"}}),
    ({"sonnet": "elsewhere"}, {"elsewhere": {"backend": "claude", "model": "other", "effort": "high"}}),
])
def test_subagents_stay_on_the_parents_claude_gateway(tmp_path, subagents, extra):
    with pytest.raises(ValueError, match="subagent"):
        profiles.load_profile(pool_file(tmp_path, subagents=subagents, extra=extra))


def test_agy_profile_and_shell_settings(tmp_path):
    private = tmp_path / "agy.env"
    private.write_text("GEMINI_API_KEY=sk-agy-test\nAGY_LLM_GATEWAY_URL=https://gw.example\n")
    private.chmod(0o600)
    path = tmp_path / "agy-profile.json"
    path.write_text(json.dumps({
        "schema_version": 1,
        "agents": {
            "neon": {"backend": "agy", "model": "gemini-4-neon-high", "effort": "", "env_file": str(private)},
            "opus": {"backend": "agy", "model": "claude-opus-5-5", "effort": "high"},
        },
        "roles": {"manager": "neon", "worker": "opus"},
    }))
    profile = profiles.load_profile(path)
    assert profile.agent("manager").spec() == "agy/gemini-4-neon-high"
    assert profile.agent("worker").spec() == "agy/claude-opus-5-5:high"
    env = profile.agent("manager").environment({"GEMINI_API_KEY": "stale", "PATH": "/usr/bin"})
    assert env == {"PATH": "/usr/bin", "GEMINI_API_KEY": "sk-agy-test", "AGY_LLM_GATEWAY_URL": "https://gw.example"}
    shell = profiles.shell_settings(profile, "worker")
    assert "ENGINETAILOR_WORKER=agy" in shell
    assert "ENGINETAILOR_MODEL=claude-opus-5-5" in shell
    assert "ENGINETAILOR_REASONING_EFFORT=high" in shell
    assert "sk-agy-test" not in shell + json.dumps(profile.agent("manager").metadata())


def test_named_member_binds_that_pool_entry_not_the_role_default(tmp_path):
    from orchestrate.campaign.dispatch import resolve_worker_model_effort
    path = profile_file(tmp_path)
    env = {"ENGINETAILOR_AGENT_PROFILE": str(path)}
    assert resolve_worker_model_effort(None, environ=env) == ("codex", "model-b", "high")
    assert resolve_worker_model_effort(None, member="planner", environ=env) == (
        "claude", "model-a[1m]", "xhigh")
    assert resolve_worker_model_effort(None, environ={**env, "ENGINETAILOR_AGENT_MEMBER": "planner"}) == (
        "claude", "model-a[1m]", "xhigh")
    with pytest.raises(ValueError, match="overrides differ"):
        resolve_worker_model_effort(None, model="model-b", member="planner", environ=env)
    with pytest.raises(ValueError, match="no member"):
        resolve_worker_model_effort(None, member="absent", environ=env)


def test_shell_settings_report_the_bound_member(tmp_path):
    profile = profiles.load_profile(profile_file(tmp_path))
    worker_shell = profiles.shell_settings(profile, "worker", "planner")
    assert "ENGINETAILOR_WORKER_MEMBER=planner" in worker_shell
    assert "ENGINETAILOR_MODEL='model-a[1m]'" in worker_shell
    manager_shell = profiles.shell_settings(profile, "manager", "builder")
    assert "ENGINETAILOR_MANAGER_MEMBER=builder" in manager_shell
    assert "ENGINETAILOR_MANAGER=codex" in manager_shell
    assert "ENGINETAILOR_WORKER_MEMBER" not in profiles.shell_settings(profile, "worker")


def test_pool_projection_names_members_without_secrets(tmp_path):
    profile = profiles.load_profile(profile_file(tmp_path))
    pool = profile.pool()
    assert sorted(pool["members"]) == ["builder", "planner"]
    assert "worker" in pool["members"]["builder"]["roles"]
    assert pool["members"]["planner"]["model"] == "model-a[1m]"
    assert "sk-test" not in json.dumps(pool)


def test_resolution_rejects_member_names_that_are_not_names(tmp_path):
    path = profile_file(tmp_path)
    env = {"ENGINETAILOR_AGENT_PROFILE": str(path), "ENGINETAILOR_AGENT_MEMBER": "planner;rm -rf"}
    with pytest.raises(ValueError, match="pool member name"):
        profiles.member_override("worker", environ=env)


def test_metadata_command_reports_the_named_member(tmp_path):
    path = profile_file(tmp_path)
    env = {**os.environ, "ENGINETAILOR_AGENT_PROFILE": str(path)}
    done = subprocess.run(
        [sys.executable, "-m", "orchestrate.campaign.agent_profile", "metadata",
         "--role", "worker", "--member", "planner"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert json.loads(done.stdout)["model"] == "model-a[1m]"
    listed = subprocess.run(
        [sys.executable, "-m", "orchestrate.campaign.agent_profile", "pool"],
        capture_output=True, text=True, env=env, check=True,
    )
    assert json.loads(listed.stdout)["roles"]["worker"] == "builder"
