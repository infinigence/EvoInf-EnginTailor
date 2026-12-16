"""Campaign wall budgets terminate work rather than abandoning running agents."""
import datetime as dt
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from orchestrate.campaign import iteration, state, supervisor


def expired_campaign(status="running"):
    st = state.CampaignState("deadline-test")
    st.created_utc = "2026-01-01T00:00:00Z"
    st.budget["max_wall_hours"] = 18
    st.status = status
    st.direction_policy_version = 1
    st.counters["consecutive_stops"] = 3
    st.tasks["working"] = {"status": "running", "session": "worker-test",
        "gpu": 0, "gpus": [0], "worktree": "/preserve/worker"}
    return st


def fixture_state(monkeypatch, st):
    monkeypatch.setattr(supervisor._state, "load", lambda _: st)
    monkeypatch.setattr(supervisor._state, "save", lambda _: None)
    monkeypatch.setattr(supervisor.coverage, "summarize", lambda _: {
        "directions_unresolved": [], "memory_unresolved": []})
    monkeypatch.setattr(supervisor.events, "append", lambda *args: None)
    monkeypatch.setattr(supervisor.notify, "notify_event", lambda *args: None)


def test_wall_deadline_wins_over_stop_streak_with_a_live_worker():
    st = expired_campaign()
    assert iteration.campaign_stop_condition(st,
        now_utc=dt.datetime(2026, 1, 1, 18, tzinfo=dt.timezone.utc)) == {
        "kind": "budget", "reason": "max_wall_hours=18 exceeded"}


@pytest.mark.parametrize("status", ["running", "replan_required"])
def test_deadline_stops_worker_and_manager_before_terminal(monkeypatch, status):
    st = expired_campaign(status)
    fixture_state(monkeypatch, st)
    stopped, released = [], []
    def stop(task):
        assert st.status == status
        stopped.append(task["session"])
        task["worker_stopped_utc"] = state.utcnow()
        return True, "stopped"
    monkeypatch.setattr(supervisor, "_stop_finished_worker_session", stop)
    monkeypatch.setattr(supervisor.gpu, "release_many", lambda *args, **kwargs: released.append(args))
    emitted = []
    supervisor._check_stop_rules(st.name, emitted)
    assert stopped == ["worker-test", "enginetailor-mgr-deadline-test"]
    assert len(released) == 1
    assert st.status == "stopped_incomplete"
    assert st.tasks["working"]["status"] == "stopped"
    assert st.tasks["working"]["worktree"] == "/preserve/worker"
    assert emitted[0]["type"] == "budget_hit"


def test_unconfirmed_worker_shutdown_keeps_lease_and_escalates(monkeypatch):
    st = expired_campaign()
    fixture_state(monkeypatch, st)
    monkeypatch.setattr(supervisor, "_stop_finished_worker_session",
        lambda task: (False, "session still running") if task["session"] == "worker-test" else (True, "gone"))
    monkeypatch.setattr(supervisor.gpu, "release_many",
        lambda *args, **kwargs: pytest.fail("cannot release an unconfirmed worker's lease"))
    emitted = []
    supervisor._check_stop_rules(st.name, emitted)
    assert st.status == "escalated"
    assert st.tasks["working"]["gpus"] == [0]
    assert "shutdown unconfirmed" in emitted[0]["summary"]


def test_expired_tick_does_not_start_verification(monkeypatch):
    st = expired_campaign()
    fixture_state(monkeypatch, st)
    calls = []
    monkeypatch.setattr(supervisor, "_check_stop_rules", lambda name, emitted: calls.append(name))
    monkeypatch.setattr(supervisor, "run_verify", lambda *args: pytest.fail("deadline already elapsed"))
    assert supervisor._tick_locked(st.name) == []
    assert calls == [st.name]


def test_verification_process_group_timeout_releases_child_lock(tmp_path):
    # The child ignores TERM and keeps a lock: merely killing/waiting for its
    # parent shell would leave a resident model and block all later admission.
    lock = tmp_path / "device.lock"
    ready = tmp_path / "ready"
    child = (
        "import fcntl,pathlib,signal,sys,time; "
        "signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "f=open(sys.argv[1],'w'); fcntl.flock(f,fcntl.LOCK_EX); "
        "pathlib.Path(sys.argv[2]).write_text('ready'); time.sleep(60)"
    )
    parent = (
        "import subprocess,sys,time; "
        f"subprocess.Popen([sys.executable,'-c',{child!r},sys.argv[1],sys.argv[2]]); "
        "time.sleep(60)"
    )
    began = time.monotonic()
    with pytest.raises(TimeoutError, match="terminated verification process group"):
        supervisor._run_before_deadline([sys.executable, "-c", parent, str(lock), str(ready)],
            env=dict(os.environ), deadline=time.time() + 0.5)
    assert ready.exists()
    assert time.monotonic() - began < 5
    with lock.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_expired_verifier_never_spawns(monkeypatch):
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *args, **kwargs: pytest.fail("spawned after deadline"))
    with pytest.raises(TimeoutError, match="before verification"):
        supervisor._run_before_deadline(["unused"], env={}, deadline=time.time() - 1)


@pytest.mark.parametrize("streams_open", [True, False])
def test_expired_verifier_only_signals_group_once_per_stage(monkeypatch, streams_open):
    # A child may ignore TERM even after its parent exits and closes its pipes.
    from unittest.mock import Mock, call
    import signal

    process = Mock(pid=123)
    timeout = subprocess.TimeoutExpired("check", 1)
    process.communicate.side_effect = [timeout] + ([timeout] if streams_open else []) + [("partial", "")]
    monkeypatch.setattr(supervisor.subprocess, "Popen", lambda *a, **kw: process)
    send = Mock()
    monkeypatch.setattr(os, "killpg", send)
    with pytest.raises(TimeoutError, match="partial"):
        supervisor._run_before_deadline(["check"], env={}, deadline=time.time() + 10)
    assert send.call_args_list == [call(process.pid, signal.SIGTERM), call(process.pid, signal.SIGKILL)]
