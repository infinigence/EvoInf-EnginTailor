"""Exercise real portable lock ownership without launching an agent or GPU."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest


REPO = Path(__file__).resolve().parents[1]
RUNNER = REPO / "orchestrate" / "lock_run.py"


def start_locked(lock: Path, program: str, *args: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(RUNNER), "--lock", str(lock), "--",
         sys.executable, "-c", program, *map(str, args)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_file(path: Path, process: subprocess.Popen) -> None:
    deadline = time.monotonic() + 5
    while not path.exists() and time.monotonic() < deadline:
        if process.poll() is not None:
            _, error = process.communicate()
            pytest.fail(f"locked child exited before readiness: {error}")
        time.sleep(0.01)
    assert path.exists(), "child did not become ready"


def assert_locked(path: Path) -> None:
    with path.open("a+") as stream:
        with pytest.raises(BlockingIOError):
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


def assert_unlocked(path: Path) -> None:
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)


HOLD_PROGRAM = """
import os, signal, sys, time
from pathlib import Path
signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(sys.argv[1]).write_text(str(os.getpid()))
while not Path(sys.argv[2]).exists():
    time.sleep(0.01)
"""


def test_lock_serializes_commands_and_propagates_exit_status(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("slot.lock", "ready", "finish"))
    first = start_locked(lock, HOLD_PROGRAM, ready, finish)
    second = None
    try:
        wait_file(ready, first)
        assert_locked(lock)
        second_ready = tmp_path / "second"
        second = start_locked(lock,
            "from pathlib import Path; import sys; Path(sys.argv[1]).write_text('entered'); sys.exit(7)",
            second_ready)
        time.sleep(0.15)
        assert not second_ready.exists()
        finish.touch()
        assert first.wait(timeout=5) == 0
        assert second.wait(timeout=5) == 7
        assert second_ready.exists()
        assert_unlocked(lock)
    finally:
        finish.touch()
        first.wait(timeout=5)
        if second is not None:
            second.wait(timeout=5)


def test_termination_waits_for_child_before_releasing_lock(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("device.lock", "ready", "finish"))
    process = start_locked(lock, HOLD_PROGRAM, ready, finish)
    try:
        wait_file(ready, process)
        process.send_signal(signal.SIGTERM)
        time.sleep(0.15)
        assert process.poll() is None
        assert_locked(lock)
        finish.touch()
        assert process.wait(timeout=5) == 0
        assert_unlocked(lock)
    finally:
        finish.touch()
        process.wait(timeout=5)


def test_signal_is_forwarded_and_exit_status_matches(tmp_path):
    lock, ready = tmp_path / "device.lock", tmp_path / "ready"
    process = start_locked(lock,
        "from pathlib import Path; import sys,time; Path(sys.argv[1]).touch(); time.sleep(30)", ready)
    try:
        wait_file(ready, process)
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=5) == 128 + signal.SIGTERM
        assert_unlocked(lock)
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            process.wait(timeout=5)


def test_child_retains_lock_if_only_wrapper_is_killed(tmp_path):
    lock, ready, finish = (tmp_path / name for name in ("device.lock", "ready", "finish"))
    process = start_locked(lock, HOLD_PROGRAM, ready, finish)
    try:
        wait_file(ready, process)
        process.kill()
        process.wait(timeout=5)
        assert_locked(lock)
    finally:
        finish.touch()
        process.wait(timeout=5)
        # The orphan still inherits stdout; communicate waits for its exit.
        process.communicate(timeout=5)
    assert_unlocked(lock)


def test_multi_device_set_remains_locked_for_entire_child(tmp_path):
    first, second = tmp_path / "a.lock", tmp_path / "b.lock"
    ready, finish = tmp_path / "ready", tmp_path / "finish"
    process = subprocess.Popen(
        [sys.executable, str(RUNNER), "--lock", str(second), "--lock", str(first),
         "--", sys.executable, "-c", HOLD_PROGRAM, str(ready), str(finish)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        wait_file(ready, process)
        assert_locked(first)
        assert_locked(second)
        finish.touch()
        assert process.wait(timeout=5) == 0
        assert_unlocked(first)
        assert_unlocked(second)
    finally:
        finish.touch()
        process.wait(timeout=5)


def test_exec_failure_releases_locks(tmp_path):
    first, second = tmp_path / "a.lock", tmp_path / "b.lock"
    result = subprocess.run(
        [sys.executable, str(RUNNER), "--lock", str(second), "--lock", str(first),
         "--", str(tmp_path / "missing-command")],
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert result.returncode == 127
    assert_unlocked(first)
    assert_unlocked(second)


def test_worker_and_verifier_shell_scripts_parse():
    for relative in ("orchestrate/spawn.sh", "orchestrate/verify.sh"):
        subprocess.run(["/bin/bash", "-n", str(REPO / relative)], check=True)


@pytest.mark.parametrize("failed_stage", ["smoke", "semantic", None])
def test_verify_requires_semantic_review_and_smoke_before_gate(tmp_path, failed_stage):
    trusted = tmp_path / "trusted"
    tools = trusted / "orchestrate"
    tools.mkdir(parents=True)
    verify = tools / "verify.sh"
    verify.write_text((REPO / "orchestrate" / "verify.sh").read_text())
    worker = tmp_path / "enginetailor-test"
    worker.mkdir()
    (worker / ".task-base").write_text("a" * 40)
    log = tmp_path / "calls.jsonl"
    interpreter = tmp_path / "test-python"
    interpreter.write_text(f"#!{sys.executable}\n" + """
import json, os, sys
args = sys.argv[1:]
with open(os.environ['CALL_LOG'], 'a') as stream:
    stream.write(json.dumps(args) + '\\n')
if args and args[0] == '-c':
    if 'semantic_module' in args[1]:
        print(os.path.join(args[3], 'orchestrate', 'semantic_compare.py'))
    else:
        print('enginetailor.smoke')
if args[:2] == ['-m', 'enginetailor.smoke'] and os.environ['FAILED_STAGE'] == 'smoke':
    sys.exit(3)
if '--check-review' in args and os.environ['FAILED_STAGE'] == 'semantic':
    sys.exit(4)
""")
    interpreter.chmod(0o755)
    env = {
        **os.environ,
        "CALL_LOG": str(log),
        "FAILED_STAGE": failed_stage or "",
        "ENGINETAILOR_PYTHON": str(interpreter),
        "ENGINETAILOR_ACCELERATOR_LOCK": "",
        "ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED": "1",
        "ENGINETAILOR_SEMANTIC_BASELINE": "b" * 40,
        "ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT": "fusion",
        "ENGINETAILOR_MODEL_DIR": str(tmp_path / "snapshot"),
    }
    result = subprocess.run(["/bin/bash", str(verify), "test"], env=env,
                            capture_output=True, text=True, timeout=5)
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    semantic = [args for args in calls if "--check-review" in args]
    gates = [args for args in calls if args and args[0].endswith("acceptance_runner.py")]
    assert result.returncode == {"smoke": 3, "semantic": 4, None: 0}[failed_stage]
    if failed_stage == "smoke":
        assert not semantic
    else:
        args = semantic[0]
        assert args[0] == str(tools / "semantic_compare.py")
        assert args[args.index("--baseline") + 1] == "b" * 40
        assert args[args.index("--candidate-variant") + 1] == "fusion"
        assert args[args.index("--snapshot") + 1] == env["ENGINETAILOR_MODEL_DIR"]
    assert len(gates) == (2 if failed_stage is None else 0)
