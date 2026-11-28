import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
from orchestrate.acceptance_runner import _run_captured

FIXTURE = Path(__file__).parent / "fixtures/capture_process_tree.py"

def alive(pid):
    row = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True).stdout.strip()
    return bool(row) and not row.startswith("Z")

def wait_for(path):
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert path.exists(), str(path)

@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_nested_outer_signal_kills_ignoring_leaf_and_streams_partial(tmp_path, signum):
    child = subprocess.Popen([sys.executable, str(FIXTURE), "outer", str(tmp_path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        wait_for(tmp_path / "leaf.pid")
        time.sleep(.05)
        os.killpg(child.pid, signum)
        # Mirrors supervisor's real two-second TERM grace.
        output, errors = child.communicate(timeout=2)
        assert child.returncode == 128 + signum, errors
        assert "retained-partial-中文" in output
        assert not alive(int((tmp_path / "leaf.pid").read_text()))
        assert not alive(int((tmp_path / "inner.pid").read_text()))
    finally:
        for path in tmp_path.glob("*.pid"):
            pid = int(path.read_text())
            if alive(pid):
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        child.wait(timeout=3)

@pytest.mark.parametrize("mode,expected", [("leader_wrapper", 1), ("timeout", 124)])
def test_leader_exit_and_inner_timeout_leave_no_owned_leaf(tmp_path, mode, expected):
    result = subprocess.run([sys.executable, str(FIXTURE), mode, str(tmp_path)],
        capture_output=True, text=True, timeout=5)
    assert result.returncode == expected, result.stderr
    assert "retained-partial-中文" in result.stdout
    assert not alive(int((tmp_path / "leaf.pid").read_text()))

def test_expired_inherited_deadline_does_not_spawn(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() - 1))
    code, output = _run_captured([sys.executable, str(FIXTURE), "leaf", str(tmp_path)],
        cwd=tmp_path, environment=os.environ, timeout_seconds=30)
    assert (code, output) == (124, "")
    assert not (tmp_path / "leaf.pid").exists()

def test_live_inherited_deadline_shortens_inner_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + .15))
    before = time.monotonic()
    code, output = _run_captured([sys.executable, str(FIXTURE), "leaf", str(tmp_path)],
        cwd=tmp_path, environment=os.environ, timeout_seconds=30)
    assert code == 124 and "retained-partial-中文" in output
    assert time.monotonic() - before < 2
    assert not alive(int((tmp_path / "leaf.pid").read_text()))
