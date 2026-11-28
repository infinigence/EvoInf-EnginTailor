from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

from orchestrate.campaign import hmz_runtime as runtime


@pytest.fixture
def sdk(monkeypatch):
    monkeypatch.delenv('ENGINETAILOR_AGENT_PROFILE', raising=False)
    @dataclass(frozen=True)
    class Config:
        model: str
        effort: str
        permission: str = ''
        service_tier: str = 'default'
        provider: str = ''
        asks: object = None
        fence: object = None
    @dataclass(frozen=True)
    class CodexConfig(Config):
        approvals: str = ''
    class Agent:
        # As in hmz: codex and claude run PermissionRequest; agy never asks (its rungs are
        # --mode or --dangerously-skip-permissions) and raises Unhooked for a hook on it.
        moments = frozenset({'request'})
        def __init__(self, config, *, name=None):
            self.config = config
            self.handlers = []
            self.hooks = SimpleNamespace(on=lambda moment, callback: self.handlers.append(callback))
        def environment(self):
            return {}
        def hushed(self):
            return frozenset()
        def reconfigure(self, config):
            self.config = config
        def clone(self):
            return type(self)(self.config)
    class Driver:
        def __init__(self, parsed, kind, config, harness):
            self._kind, self._config = kind, config
            self.model, self.effort = parsed.model, parsed.effort
    agents = ModuleType('hmz.coganchor.agents')
    class AgyAgent(Agent):
        moments = frozenset()
        def __init__(self, config, *, name=None):
            super().__init__(config, name=name)
            def on(moment, callback):
                if moment not in self.moments:
                    raise ValueError(f'{type(self).__name__} does not run {moment}')
                self.handlers.append(callback)
            self.hooks = SimpleNamespace(on=on)
    agents.CodexAgent = agents.ClaudeCodeAgent = Agent
    agents.AntigravityCLIAgent = AgyAgent
    agents.CodexAgentConfig, agents.ClaudeCodeAgentConfig = CodexConfig, Config
    agents.AntigravityCLIAgentConfig = Config
    agents.Moment = SimpleNamespace(PERMISSION_REQUEST='request')
    agents.Verdict = lambda **kwargs: SimpleNamespace(**kwargs)
    backends = ModuleType('hmz.coganchor.backends')
    backends.named = lambda name: name
    harnesses = ModuleType('hmz.runtime.flowing.harnesses')
    harnesses.HarnessDriver = Driver
    specs = ModuleType('hmz.runtime.flowing.specs')
    def parse(values):
        backend, value = values[0].split('=', 1)[1].split('/', 1)
        model, _, effort = value.partition(':')
        return [SimpleNamespace(cli=backend, model=model, effort=effort)]
    specs.parse_agents = parse
    anchor = ModuleType('hmz.coganchor')
    anchor.backends = backends
    for name in ('hmz', 'hmz.runtime', 'hmz.runtime.flowing'):
        module = ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    for module in (agents, backends, harnesses, specs, anchor):
        monkeypatch.setitem(sys.modules, module.__name__, module)


def test_owner_opt_in_runs_claude_workers_at_bypass(sdk, monkeypatch):
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'bypass')
    driver = runtime.bounded_agent('claude/model-a:xhigh')
    agent = driver._kind(driver._config)
    assert (agent.config.permission, agent.config.asks) == ('bypass', False)
    agent.reconfigure(replace(agent.config, permission='workspace-write', asks=True))
    assert (agent.config.permission, agent.config.asks) == ('bypass', False)
    assert agent.clone().config.permission == 'bypass'


def test_bypass_opt_in_never_reaches_codex_or_an_unknown_mode(sdk, monkeypatch):
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'bypass')
    driver = runtime.bounded_agent('codex/model-a:xhigh')
    assert driver._kind(driver._config).config.permission == 'workspace-write'
    monkeypatch.setenv(runtime.CLAUDE_PERMISSION_ENV, 'auto')
    with pytest.raises(ValueError, match='workspace-write or bypass'):
        runtime.bounded_agent('claude/model-a:xhigh')


def test_agy_driver_defaults_to_bypass_and_honors_permission_override(sdk, monkeypatch):
    driver = runtime.bounded_agent('agy/gemini-4-neon-high')
    agent = driver._kind(driver._config)
    assert agent.backend == 'agy'
    assert agent.config.permission == 'bypass'
    assert agent.config.service_tier == 'default'
    assert agent.stands_in() is None
    # agy never reaches PermissionRequest, so no refusal hook is hung (hmz would raise).
    assert agent.handlers == []
    monkeypatch.setenv(runtime.AGY_PERMISSION_ENV, 'auto')
    assert runtime.bounded_agent('agy/claude-opus-5-5:high')._config.permission == 'auto'
    monkeypatch.setenv(runtime.AGY_PERMISSION_ENV, 'invalid')
    with pytest.raises(ValueError, match='workspace-write, auto, or bypass'):
        runtime.bounded_agent('agy/gemini-4-neon-high')


@pytest.mark.parametrize('backend', ['codex', 'claude'])
def test_both_drivers_keep_permissions_and_refuse_requests(sdk, backend):
    driver = runtime.bounded_agent(backend + '/model-a:xhigh')
    agent = driver._kind(driver._config)
    agent.reconfigure(replace(agent.config, permission='bypass', service_tier='fast'))
    assert agent.backend == backend
    assert agent.config.permission == 'workspace-write'
    assert agent.config.service_tier == 'default'
    assert agent.clone().config.permission == 'workspace-write'
    assert agent.stands_in() is None
    assert agent.handlers[0](None).refused
    if backend == 'codex':
        assert agent.config.approvals == 'never'


def test_pool_members_do_not_inherit_each_others_credentials(sdk, tmp_path, monkeypatch):
    agents = {}
    for name, backend, key in [('first', 'claude', 'ANTHROPIC_AUTH_TOKEN'), ('second', 'codex', 'OPENAI_API_KEY')]:
        private = tmp_path / (name + '.env')
        private.write_text(key + '=sk-test-' + name + '\n')
        private.chmod(0o600)
        agents[name] = {'backend': backend, 'model': 'model-' + name, 'effort': 'xhigh',
                        'env_file': str(private), 'config_dir': str(tmp_path / name)}
    profile = tmp_path / 'agents.json'
    profile.write_text(json.dumps({'schema_version': 1, 'agents': agents,
        'roles': {'manager': 'first', 'worker': 'first'}}))
    monkeypatch.setenv('ENGINETAILOR_AGENT_PROFILE', str(profile))
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-stale')
    monkeypatch.setenv('ANTHROPIC_AUTH_TOKEN', 'sk-stale')
    for backend, name, key, other in [
        ('claude', 'first', 'ANTHROPIC_AUTH_TOKEN', 'OPENAI_API_KEY'),
        ('codex', 'second', 'OPENAI_API_KEY', 'ANTHROPIC_AUTH_TOKEN')]:
        driver = runtime.bounded_agent(backend + '/model-' + name + ':xhigh', member=name)
        agent = driver._kind(driver._config)
        environment = {key: value for key, value in os.environ.items() if key not in agent.hushed()} | agent.environment()
        assert environment[key] == 'sk-test-' + name
        assert other not in environment
        assert 'sk-test' not in repr(driver._config)
    with pytest.raises(ValueError, match='differs'):
        runtime.bounded_agent('codex/another:xhigh', member='second')
    with pytest.raises(ValueError, match='no member'):
        runtime.bounded_agent('codex/model-second:xhigh', member='absent')
    # Explicit independent callers retain their own selection, rather than
    # silently becoming a pool member.
    assert runtime.bounded_agent('codex/reviewer:high').model == 'reviewer'


def test_named_routing_is_rejected_before_optional_sdk_import():
    with pytest.raises(ValueError, match='backend/model'):
        runtime.bounded_agent('claude@route/model:xhigh')


def test_member_without_a_profile_is_refused(sdk):
    with pytest.raises(ValueError, match='requires ENGINETAILOR_AGENT_PROFILE'):
        runtime.bounded_agent('claude/model-a:xhigh', member='kimi')


def _fenced_writes(fence, *argv):
    import subprocess
    return subprocess.run([sys.executable, '-Pm', 'hmz', 'internal', 'fence', f'--policy={fence.dumps()}', '--', *argv],
                          capture_output=True, text=True)


def test_fenced_task_worker_commits_on_its_branch_and_opens_the_shared_lock(tmp_path, monkeypatch):
    import subprocess
    fence_module = pytest.importorskip('hmz.coganchor.fence')
    harnessing = pytest.importorskip('hmz.runtime.flowing.harnessing')
    from hmz.flows.agents import Permission
    if not fence_module.enforceable(net=True):
        pytest.skip('this host cannot hold a Humanize fence')
    root = Path.home() / f'.cache/enginetailor-fence-test-{os.getpid()}'
    root.mkdir(parents=True)
    try:
        main, linked = root / 'EngineTailor', root / 'enginetailor-task'
        git = lambda *args, cwd=main: subprocess.run(['git', '-C', str(cwd), '-c', 'user.name=t', '-c', 'user.email=t@t', *args],
                                                     check=True, capture_output=True)
        subprocess.run(['git', 'init', '-q', '-b', 'main', str(main)], check=True)
        git('commit', '-q', '--allow-empty', '-m', 'base')
        git('worktree', 'add', '-q', '-b', 'task/probe', str(linked))
        lock = root / 'device.lock'
        lock.touch()
        monkeypatch.setenv('ENGINETAILOR_ACCELERATOR_LOCK', str(lock))
        drawn = harnessing.fenced(Permission(), workdir=str(linked), home=str(Path.home()), profile=None, environ=os.environ)
        fence = runtime.worker_fence(drawn, workspace=linked)
        (linked / 'f.txt').write_text('x\n')
        git('add', 'f.txt', cwd=linked)
        committed = _fenced_writes(fence, 'git', '-C', str(linked), '-c', 'user.name=t', '-c', 'user.email=t@t',
                                   'commit', '-q', '-m', 'candidate')
        assert committed.returncode == 0, committed.stderr
        opened = _fenced_writes(fence, sys.executable, '-c',
                                f'import fcntl, os; fd = os.open({str(lock)!r}, os.O_RDWR | os.O_CREAT); fcntl.flock(fd, fcntl.LOCK_EX)')
        assert opened.returncode == 0, opened.stderr
        for refused in (main / '.git/config', main / '.git/refs/heads/main', main / '.git/hooks/pre-commit', root / 'beside.lock'):
            wrote = _fenced_writes(fence, sys.executable, '-c', f'open({str(refused)!r}, "a").close()')
            assert wrote.returncode != 0, refused
    finally:
        subprocess.run(['rm', '-rf', str(root)])


def test_worker_fence_grants_nothing_outside_a_linked_worktree(tmp_path, monkeypatch):
    import subprocess
    @dataclass(frozen=True)
    class Fence:
        write: tuple = ()
        def granting(self, *, write):
            return replace(self, write=tuple(dict.fromkeys((*self.write, *write))))
    monkeypatch.delenv('ENGINETAILOR_ACCELERATOR_LOCK', raising=False)
    subprocess.run(['git', 'init', '-q', str(tmp_path / 'main')], check=True)
    assert runtime.worker_fence(Fence(), workspace=tmp_path / 'main').write == ()
    assert runtime.worker_fence(None, workspace=tmp_path / 'main') is None
    for invalid in (tmp_path, tmp_path / 'missing'):
        monkeypatch.setenv('ENGINETAILOR_ACCELERATOR_LOCK', str(invalid))
        with pytest.raises(ValueError, match='regular file'):
            runtime.worker_fence(Fence(), workspace=tmp_path / 'main')
