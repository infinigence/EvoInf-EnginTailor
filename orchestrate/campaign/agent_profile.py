"""Load a private agent pool and its named roles without serializing credentials.

The profile's ``agents`` are a pool. ``roles`` names the two fixed launch roles,
``manager`` and ``worker``, and may name any other role a task's flow binds by
default. A task package can bind its own flow roles to any pool member.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
import re
import shlex
import stat
import sys


ENV_KEYS = frozenset({
    "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY",
    "ANTHROPIC_DEFAULT_OPUS_MODEL", "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL",
    "OPENAI_BASE_URL", "OPENAI_API_KEY",
    "GEMINI_API_KEY", "GOOGLE_API_KEY", "GOOGLE_GEMINI_BASE_URL", "CLOUD_CODE_URL",
    "AGY_LLM_GATEWAY_API_KEY", "AGY_LLM_GATEWAY_URL", "AGY_LLM_GATEWAY_MODELS",
    "AGY_LLM_GATEWAY_PROXY_URL",
})
REQUIRED_ROLES = frozenset({"manager", "worker"})
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")
# An optional gateway namespace, as in ``provider-a/model-x``, then an optional context tag.
MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*)?(?:\[[A-Za-z0-9._-]+\])?\Z")
# Multi-hop gateways route agy through ``gateway/<provider>/<model>`` labels, one namespace deeper.
AGY_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(?:/[A-Za-z0-9][A-Za-z0-9._-]*){0,2}\Z")
# The Claude CLI's model aliases, which its own subagents select by name.
SUBAGENT_KEYS = {"opus": "ANTHROPIC_DEFAULT_OPUS_MODEL", "sonnet": "ANTHROPIC_DEFAULT_SONNET_MODEL",
                 "haiku": "ANTHROPIC_DEFAULT_HAIKU_MODEL", "small_fast": "ANTHROPIC_SMALL_FAST_MODEL"}
EFFORTS = {"codex": {"low", "medium", "high", "xhigh", "max", "ultra"},
           "claude": {"", "low", "medium", "high", "xhigh", "max"},
           "agy": {"", "low", "medium", "high", "xhigh", "max"}}


def private_environment(path: Path | None) -> dict[str, str]:
    if path is None:
        return {}
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600:
            raise ValueError("agent env_file must be a regular file with mode 0600")
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError("cannot read agent env_file") from exc
    result = {}
    for number, line in enumerate(lines, 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or key not in ENV_KEYS or key in result or "\0" in value:
            raise ValueError(f"invalid agent environment entry at line {number}")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        result[key] = value
    return result


@dataclass(frozen=True)
class Agent:
    backend: str
    model: str
    effort: str
    env_file: Path | None = field(default=None, repr=False)
    config_dir: Path | None = None
    # (alias, model) pairs: which pool model each Claude subagent alias resolves to.
    subagents: tuple[tuple[str, str], ...] = ()

    def spec(self) -> str:
        return f"{self.backend}/{self.model}" + (f":{self.effort}" if self.effort else "")

    def metadata(self) -> dict:
        return {"backend": self.backend, "model": self.model, "effort": self.effort,
                "config_dir": str(self.config_dir) if self.config_dir else None,
                "env_keys": sorted(private_environment(self.env_file)),
                "subagents": dict(self.subagents)}

    def environment(self, inherited: dict[str, str]) -> dict[str, str]:
        # A worker must not inherit its manager's credentials or configuration.
        result = {key: value for key, value in inherited.items()
                  if key not in ENV_KEYS and key not in {"CODEX_HOME", "CLAUDE_CONFIG_DIR"}}
        result.update(private_environment(self.env_file))
        result.update({SUBAGENT_KEYS[alias]: model for alias, model in self.subagents})
        if self.config_dir is not None and self.backend in {"codex", "claude"}:
            result["CODEX_HOME" if self.backend == "codex" else "CLAUDE_CONFIG_DIR"] = str(self.config_dir)
        return result


@dataclass(frozen=True)
class Profile:
    agents: dict[str, Agent]
    roles: dict[str, str]

    def agent(self, role: str) -> Agent:
        if role not in self.roles:
            raise ValueError(f"agent profile names no role {role!r}")
        return self.agents[self.roles[role]]

    def member(self, identity: str) -> Agent:
        if not isinstance(identity, str) or identity not in self.agents:
            raise ValueError(f"agent pool has no member {identity!r}")
        return self.agents[identity]

    def bound(self, role: str, member: str | None = None) -> Agent:
        """The agent a launch binds: the role's default, or one named pool member.

        A named member lets a dispatcher pick per task without rewriting the
        profile; the role still supplies the default when nothing is named.
        """
        return self.agent(role) if not member else self.member(member)

    def pool(self) -> dict:
        """Manager-facing inventory: identities and launch knobs, never secrets."""
        return {
            "roles": dict(self.roles),
            "members": {
                identity: {
                    "backend": agent.backend,
                    "model": agent.model,
                    "effort": agent.effort,
                    "roles": sorted(role for role, bound in self.roles.items() if bound == identity),
                }
                for identity, agent in sorted(self.agents.items())
            },
        }


MEMBER_ENV = "ENGINETAILOR_AGENT_MEMBER"


def member_override(role: str | None = None, environ: dict[str, str] | None = None) -> str:
    """Read the per-launch member name, rejecting anything that is not a name.

    Precedence: the role-specific variable, then the launch-wide one. A role
    variable keeps a manager and the workers it dispatches on different members.
    """
    env = os.environ if environ is None else environ
    keys = ([f"ENGINETAILOR_{role.upper()}_MEMBER", MEMBER_ENV] if role
            else [MEMBER_ENV])
    raw = next(((env.get(key) or "").strip() for key in keys if (env.get(key) or "").strip()), "")
    if not raw:
        return ""
    if not NAME_RE.fullmatch(raw):
        raise ValueError(f"{MEMBER_ENV} must be a pool member name")
    return raw


def load_profile(path: Path | None = None, *, environ: dict[str, str] | None = None) -> Profile | None:
    env = os.environ if environ is None else environ
    raw_path = path or env.get("ENGINETAILOR_AGENT_PROFILE")
    if not raw_path:
        return None
    try:
        data = json.loads(Path(raw_path).expanduser().read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("cannot read valid agent profile JSON") from exc
    if (not isinstance(data, dict) or set(data) != {"schema_version", "agents", "roles"}
            or type(data["schema_version"]) is not int or data["schema_version"] != 1
            or not isinstance(data["agents"], dict) or not data["agents"]
            or not isinstance(data["roles"], dict) or not REQUIRED_ROLES <= set(data["roles"])
            or any(not isinstance(role, str) or not NAME_RE.fullmatch(role) for role in data["roles"])):
        raise ValueError("agent profile requires schema 1, an agent pool, and manager and worker roles")
    entries = data["agents"]
    agents = {}
    for identity, entry in entries.items():
        if (not isinstance(identity, str) or not NAME_RE.fullmatch(identity)
                or not isinstance(entry, dict)
                or not {"backend", "model", "effort"} <= set(entry)
                or set(entry) - {"backend", "model", "effort", "env_file", "config_dir", "subagents"}
                or not isinstance(entry["backend"], str) or entry["backend"] not in {"codex", "claude", "agy"}
                or not isinstance(entry["model"], str)
                or not (AGY_MODEL_RE if entry["backend"] == "agy" else MODEL_RE).fullmatch(entry["model"])
                or not isinstance(entry["effort"], str) or entry["effort"] not in EFFORTS[entry["backend"]]):
            raise ValueError("invalid agent profile entry")
        paths = {}
        for key in ("env_file", "config_dir"):
            raw = entry.get(key)
            if raw is not None:
                if not isinstance(raw, str) or not raw or not Path(raw).expanduser().is_absolute() or "\0" in raw or "\n" in raw:
                    raise ValueError("agent paths must be absolute")
                paths[key] = Path(raw).expanduser()
        agents[identity] = Agent(entry["backend"], entry["model"], entry["effort"], **paths)
        private_environment(agents[identity].env_file)
    for identity, entry in entries.items():
        aliases = entry.get("subagents", {})
        if not aliases:
            continue
        agent = agents[identity]
        if (agent.backend != "claude" or not isinstance(aliases, dict)
                or any(alias not in SUBAGENT_KEYS or target not in agents for alias, target in aliases.items())):
            raise ValueError("subagents map Claude model aliases to pool members")
        if any(agents[target].backend != "claude" or agents[target].env_file != agent.env_file
               for target in aliases.values()):
            # A subagent runs inside its parent's CLI, so it can only reach the same gateway.
            raise ValueError("a subagent must be a Claude pool member on its parent's gateway")
        if {SUBAGENT_KEYS[alias] for alias in aliases} & set(private_environment(agent.env_file)):
            raise ValueError("subagents and env_file both select a subagent model")
        agents[identity] = replace(agent, subagents=tuple(sorted(
            (alias, agents[target].model) for alias, target in aliases.items())))
    if any(not isinstance(value, str) or value not in agents for value in data["roles"].values()):
        raise ValueError("agent profile role references an unknown agent")
    return Profile(agents, data["roles"])


def shell_settings(profile: Profile, role: str, member: str | None = None) -> str:
    """Only non-secret launch knobs may enter a shell command or its history."""
    agent = profile.bound(role, member)
    if role == "manager":
        values = {"ENGINETAILOR_MANAGER": agent.backend,
                  "ENGINETAILOR_MANAGER_MODEL": agent.model,
                  "ENGINETAILOR_MANAGER_EFFORT": agent.effort}
        worker = profile.agent("worker")
        values.update(ENGINETAILOR_CAMPAIGN_WORKER=worker.backend,
                      ENGINETAILOR_CAMPAIGN_WORKER_MODEL=worker.model,
                      ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=worker.effort)
        if member:
            values["ENGINETAILOR_MANAGER_MEMBER"] = member
    else:
        values = {"ENGINETAILOR_WORKER": agent.backend, "ENGINETAILOR_MODEL": agent.model,
                  "ENGINETAILOR_REASONING_EFFORT": agent.effort}
        if member:
            values["ENGINETAILOR_WORKER_MEMBER"] = member
    if agent.backend in {"codex", "claude"}:
        config_key = "CODEX_HOME" if agent.backend == "codex" else "CLAUDE_CONFIG_DIR"
        values[config_key] = str(agent.config_dir or Path.home() / (".codex" if agent.backend == "codex" else ".claude"))
    return "unset CODEX_HOME CLAUDE_CONFIG_DIR\n" + "\n".join(
        f"export {key}={shlex.quote(value)}" for key, value in values.items())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("env", "exec", "metadata", "pool"))
    parser.add_argument("--role")
    parser.add_argument("--member", default=None,
                        help=f"pool member to bind instead of the role default (else ${MEMBER_ENV})")
    args, command = parser.parse_known_args(argv)
    try:
        profile = load_profile()
        member = args.member or (member_override(args.role) if args.role else "")
        if args.command == "pool":
            if command:
                raise ValueError("unexpected agent profile arguments")
            if profile is None:
                raise ValueError("agent pool requires a profile")
            print(json.dumps(profile.pool(), indent=2))
            return 0
        if not args.role:
            raise ValueError(f"agent {args.command} requires --role")
        if args.command == "exec":
            command = command[1:] if command[:1] == ["--"] else command
            if not command:
                raise ValueError("agent exec requires a command")
            env = (profile.bound(args.role, member).environment(dict(os.environ))
                   if profile else dict(os.environ))
            os.execvpe(command[0], command, env)
        elif command:
            raise ValueError("unexpected agent profile arguments")
        elif profile and args.command == "env":
            print(shell_settings(profile, args.role, member))
        elif args.command == "metadata":
            bound = profile.bound(args.role, member) if profile else None
            print(json.dumps(bound.metadata() if bound else None))
        return 0
    except (OSError, ValueError, TypeError) as exc:
        print(f"agent profile error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
