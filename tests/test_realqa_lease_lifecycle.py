"""CPU-only private-lease and realQA server lifecycle regression fixtures."""
import contextlib
import inspect
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from enginetailor.models.mlx import bench_realqa as bench
from enginetailor.models.mlx import snapshot

ROOT = Path(__file__).resolve().parents[1]
SHUTDOWN_FIXTURE = ROOT / "tests/fixtures/realqa_server_shutdown.py"


def wait_for(path, timeout=5):
    until = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < until:
        time.sleep(.01)
    assert path.exists(), str(path)


def use_cpu_server(tmp_path, monkeypatch, phase):
    """Replace only the executable; preserve the real ownership/serve chain."""
    real_popen = subprocess.Popen
    def launch(argv, **kwargs):
        # run_arm chooses its own private port path.
        if "--port-file" in argv:
            port = Path(argv[argv.index("--port-file") + 1])
            if port != tmp_path / "port":
                (tmp_path / "port").symlink_to(port)
        return real_popen([sys.executable, str(SHUTDOWN_FIXTURE), str(ROOT),
                          str(tmp_path), phase], **kwargs)
    monkeypatch.setattr(bench.subprocess, "Popen", launch)


@pytest.mark.parametrize("phase", ["runner", "validation", "interpreter"])
def test_actual_server_gets_bounded_grace_through_all_exit_phases(tmp_path, monkeypatch, phase):
    use_cpu_server(tmp_path, monkeypatch, phase)
    deadline = time.monotonic() + 8
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(deadline))
    with (tmp_path / "server.log").open("w+") as log:
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", log) as server:
            wait_for(tmp_path / "port")
            bench.json_request("http://127.0.0.1:" + (tmp_path / "port").read_text())
            started = time.monotonic()
        elapsed = time.monotonic() - started
    events = [json.loads(line)["phase"] for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert server.returncode == 0, (server.returncode, events, elapsed)
    assert events[-1] == "interpreter_exit_done"
    assert .45 <= elapsed < 3
    assert float(json.loads((tmp_path / "child.json").read_text())["deadline"]) == deadline
    assert not bench._group_alive(server.pid)


@pytest.mark.parametrize("budget", [1.3, 8])
def test_hung_normal_close_is_clipped_to_grace_and_inherited_deadline(tmp_path, monkeypatch, budget):
    use_cpu_server(tmp_path, monkeypatch, "hang")
    deadline = time.monotonic() + budget
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(deadline))
    with (tmp_path / "server.log").open("w+") as log:
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", log) as server:
            wait_for(tmp_path / "port")
            bench.json_request("http://127.0.0.1:" + (tmp_path / "port").read_text())
            started = time.monotonic()
        assert time.monotonic() < deadline
        assert time.monotonic() - started < 5.3
    assert server.returncode == -signal.SIGKILL
    assert not bench._group_alive(server.pid)


@pytest.mark.parametrize("termination", ["error", "signal", "signal_during_cleanup"])
def test_error_or_signal_never_waits_normal_grace(tmp_path, monkeypatch, termination):
    use_cpu_server(tmp_path, monkeypatch, "hang")
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 8))
    thread = None
    original = signal.getsignal(signal.SIGTERM)
    def cancel_during_close():
        until = time.monotonic() + 2
        while time.monotonic() < until:
            path = tmp_path / "events.jsonl"
            if path.exists() and "runner_close_start" in path.read_text():
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(.05)
                os.kill(os.getpid(), signal.SIGTERM)
                return
            time.sleep(.005)
    with (tmp_path / "server.log").open("w+") as log:
        with pytest.raises(RuntimeError if termination == "error" else bench._ServerTermination):
            with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", log) as server:
                wait_for(tmp_path / "port")
                bench.json_request("http://127.0.0.1:" + (tmp_path / "port").read_text())
                started = time.monotonic()
                if termination == "error":
                    raise RuntimeError("client failed")
                if termination == "signal":
                    os.kill(os.getpid(), signal.SIGTERM)
                thread = threading.Thread(target=cancel_during_close)
                thread.start()
    if thread is not None:
        thread.join(timeout=2)
        assert not thread.is_alive()
    assert time.monotonic() - started < .8
    assert not bench._group_alive(server.pid)
    assert signal.getsignal(signal.SIGTERM) is original


def test_inherited_private_lease_covers_slow_close_and_descendants(tmp_path, monkeypatch):
    import fcntl
    use_cpu_server(tmp_path, monkeypatch, "descendant")
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 8))
    lease = bench._standalone_metal_lock(tmp_path / "private.lock")
    lease.__enter__()
    try:
        with (tmp_path / "server.log").open("w+") as log, (tmp_path / "private.lock").open("r+") as contender:
            with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", log) as server:
                wait_for(tmp_path / "port")
                bench.json_request("http://127.0.0.1:" + (tmp_path / "port").read_text())
                lease.__exit__(None, None, None)
                with pytest.raises(BlockingIOError):
                    fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        lease.__exit__(None, None, None)
    assert server.returncode == 0
    assert not bench._group_alive(server.pid)
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "descendant.pid").read_text()), 0)


@pytest.mark.parametrize("phase,code", [("nonzero", 7), ("source_changed", 1)])
def test_actual_nonzero_server_exit_still_rejects_arm(tmp_path, monkeypatch, phase, code):
    from orchestrate import semantic_compare
    use_cpu_server(tmp_path, monkeypatch, phase)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 8))
    monkeypatch.setattr(bench, "clean_commit", lambda *_: "same")
    monkeypatch.setattr(bench, "runtime_bindings", lambda *_: {})
    monkeypatch.setattr(bench, "trusted_inputs", lambda *_: {"eos_token_ids": [2], "cases": []})
    monkeypatch.setattr(bench, "snapshot_identity", lambda *_: {})
    monkeypatch.setattr(bench, "swap_state", lambda: {"swapins": 0, "swapouts": 0})
    monkeypatch.setattr(semantic_compare, "evidence_tokenizer", lambda *_: object())
    output = tmp_path / "arm.json"
    with pytest.raises(ValueError, match="owned bridge failed cleanup"):
        bench.run_arm(tmp_path, tmp_path, "same", 0, 0, "base", output=output)
    partial = json.loads(Path(str(output) + ".partial.json").read_text())
    assert partial["status"] == "failed" and partial["server_returncode"] == code
    assert ("source_validation_done" if code == 7 else "server source changed") in partial["server_log"]
    assert "reaped" in partial["server_log"]
    assert not output.exists()


def test_cancellation_between_grace_selection_and_cutoff_initialization(tmp_path, monkeypatch):
    clock, fired, killed = [1000.], [False], [False]
    class Process:
        pid = 12345
        def poll(self): return -9 if killed[0] else None
        def wait(self, timeout):
            if killed[0]: return -9
            clock[0] += timeout
            raise subprocess.TimeoutExpired("fixture", timeout)
    def monotonic():
        frame = inspect.currentframe().f_back
        if (frame.f_code.co_name == "_owned_server"
                and frame.f_locals.get("grace") == bench.SERVER_EXIT_GRACE
                and frame.f_locals.get("cleanup_until") is None and not fired[0]):
            fired[0] = True
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        return clock[0]
    def killpg(pid, signum):
        if signum == signal.SIGKILL:
            killed[0] = True
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.time, "monotonic", monotonic)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(bench.os, "killpg", killpg)
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with pytest.raises(bench._ServerTermination):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", io.StringIO()):
            pass
    assert fired[0] and killed[0]
    assert clock[0] - 1000 <= bench.SERVER_CANCEL_GRACE + 1e-6


class BrokenLog:
    def __init__(self, stream, operation):
        self.stream, self.operation = stream, operation
    def fileno(self): return self.stream.fileno()
    def write(self, value):
        if self.operation == "write": raise OSError("log storage unavailable")
        return self.stream.write(value)
    def flush(self):
        if self.operation == "flush": raise OSError("log storage unavailable")
        return self.stream.flush()


@pytest.mark.parametrize("operation", ["write", "flush"])
def test_log_io_failure_cannot_bypass_owned_process_cleanup(tmp_path, monkeypatch, operation):
    use_cpu_server(tmp_path, monkeypatch, "runner")
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 8))
    with (tmp_path / "server.log").open("w+") as log:
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port",
                                 BrokenLog(log, operation)) as server:
            wait_for(tmp_path / "port")
            bench.json_request("http://127.0.0.1:" + (tmp_path / "port").read_text())
    assert server.returncode == 0
    assert not bench._group_alive(server.pid)


@pytest.mark.parametrize("killed_role", ["outer", "gate", "arm"])
@pytest.mark.parametrize("lease_owner", ["canonical", "standalone"])
def test_private_lease_survives_every_forced_intermediate_death(tmp_path, killed_role, lease_owner):
    """Actual capture/capture/server hops; no shared lock, model or GPU."""
    script = tmp_path / "chain.py"
    script.write_text('''import contextlib,json,os,sys,time,subprocess
from pathlib import Path
root,folder,role=sys.argv[1:]; base=Path(folder); sys.path.insert(0,root)
Path(base/(role+'.pid')).write_text(str(os.getpid()))
if role in ('outer','gate'):
    from orchestrate.acceptance_runner import _run_captured
    next_role='gate' if role=='outer' else 'arm'
    from enginetailor.models.mlx import bench_realqa as b
    ownership=b._standalone_metal_lock(base/'private.lock') if role=='outer' and os.environ.get('CPU_STANDALONE_FIXTURE')=='1' else contextlib.nullcontext()
    with ownership:
        code,_=_run_captured([sys.executable,__file__,root,folder,next_role],cwd=Path(root),environment=dict(os.environ),timeout_seconds=8)
    raise SystemExit(code)
if role=='arm':
    from enginetailor.models.mlx import bench_realqa as b
    real=subprocess.Popen
    b.subprocess.Popen=lambda argv,**kw: real([sys.executable,__file__,root,folder,'server'],**kw)
    with open(os.devnull,'w') as log:
        with b._owned_server(folder,root,'same',base/'port',log):
            while not (base/'stop').exists(): time.sleep(.01)
else:
    lock=os.stat(base/'private.lock'); lease=[]
    for fd in range(3,64):
        try:
            st=os.fstat(fd)
            if (st.st_dev,st.st_ino)==(lock.st_dev,lock.st_ino): lease.append(fd)
        except OSError: pass
    (base/'ready').write_text(json.dumps({'pid':os.getpid(),'lease_fds':lease}))
    until=float(os.environ['ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC'])
    while not (base/'stop').exists() and time.monotonic()<until: time.sleep(.01)
''')
    contender_script = tmp_path / "contender.py"
    contender_script.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text('acquired')\n")
    acquired, ready, stop = [tmp_path / name for name in ("acquired", "ready", "stop")]
    processes = []
    identities = {}
    with (tmp_path / "log").open("w") as log:
        try:
            command = [sys.executable, str(script), str(ROOT), str(tmp_path), "outer"]
            environment = dict(os.environ)
            if lease_owner == "canonical":
                command = [sys.executable, "-m", "orchestrate.lock_run", "--lock", str(tmp_path / "private.lock"), "--", *command]
            else:
                environment["CPU_STANDALONE_FIXTURE"] = "1"
            holder = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=log, start_new_session=True)
            processes.append(holder)
            wait_for(ready)
            record = json.loads(ready.read_text())
            assert record["lease_fds"], "lease descriptor was dropped at a real child hop"
            identities = {role: int((tmp_path / (role + ".pid")).read_text()) for role in ("outer", "gate", "arm", "server")}
            os.kill(identities[killed_role], signal.SIGKILL)
            holder.wait(timeout=4)
            contender = subprocess.Popen([sys.executable, "-m", "orchestrate.lock_run", "--lock",
                str(tmp_path / "private.lock"), "--", sys.executable, str(contender_script), str(acquired)],
                cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
            processes.append(contender)
            time.sleep(.15)
            os.kill(record["pid"], 0)
            assert contender.poll() is None and not acquired.exists()
            stop.write_text("normal fixture exit")
            assert contender.wait(timeout=4) == 0
            assert acquired.exists()
        finally:
            stop.write_text("normal fixture exit")
            for process in processes:
                if process.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=4)
            for role, pid in identities.items():
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(pid, signal.SIGKILL)


def fake_server_dependencies(tmp_path, monkeypatch):
    closed = []
    runner = SimpleNamespace(variant="fusion", weight_dtypes={"bfloat16": 310}, model=object(),
        mx=SimpleNamespace(device_info=lambda: {"device_name": "Apple M4", "memory_size": bench.LIMIT}),
        memory_stats=lambda: {"peak_bytes": 1024}, reset_peak_memory=lambda: None,
        close=lambda: closed.append(True))
    monkeypatch.setattr(bench, "clean_commit", lambda *_: "same")
    monkeypatch.setattr(bench, "runtime_bindings", lambda *_: {})
    monkeypatch.setattr(bench, "snapshot_identity", lambda *_: {})
    monkeypatch.setattr(bench, "runtime_module", lambda *_: SimpleNamespace(MlxRunner=lambda *a, **k: runner,
        mlx_parameter_dtype_summary=lambda *_: {"bfloat16": 310}))
    monkeypatch.setattr(snapshot, "resolve_snapshot", lambda *_: object())
    monkeypatch.setattr(snapshot, "load_tokenizer", lambda *_: object())
    monkeypatch.setattr(bench, "trusted_inputs", lambda *_: {"eos_token_ids": [2], "cases": []})
    monkeypatch.setattr(bench, "environment_manifest", lambda *a, **k: {"packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}})
    args = SimpleNamespace(runtime_worktree=tmp_path, expected_commit="same", snapshot=tmp_path,
        port_file=tmp_path / "port")
    return args, closed


@pytest.mark.parametrize("operation", ["write", "flush"])
def test_log_io_failure_cannot_bypass_runner_cleanup(tmp_path, monkeypatch, operation):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 2))
    class Server:
        server_port = 12345
        def __init__(self, *args): pass
        def handle_request(self): raise KeyboardInterrupt()
        def server_close(self): pass
    monkeypatch.setattr(bench, "HTTPServer", Server)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "stdout", BrokenLog(io.StringIO(), operation))
        bench.serve(args)
    assert closed == [True]


def test_actual_idle_http_server_expires_and_closes_runner(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + .38))
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="server deadline expired"):
        bench.serve(args)
    assert args.port_file.exists() and closed == [True]
    assert time.monotonic() - started < .8


def test_preparation_failure_after_runner_load_still_closes(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 2))
    def fail(*args): raise RuntimeError("tokenizer failed")
    monkeypatch.setattr(snapshot, "load_tokenizer", fail)
    with pytest.raises(RuntimeError, match="tokenizer failed"):
        bench.serve(args)
    assert closed == [True]


def test_http_close_failure_still_closes_runner(tmp_path, monkeypatch):
    args, closed = fake_server_dependencies(tmp_path, monkeypatch)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", str(time.monotonic() + 2))
    class Server:
        server_port = 12345
        def __init__(self, *args): pass
        def handle_request(self): raise TimeoutError()
        def server_close(self): raise RuntimeError("HTTP close failed")
    monkeypatch.setattr(bench, "HTTPServer", Server)
    with pytest.raises(RuntimeError, match="HTTP close failed"):
        bench.serve(args)
    assert closed == [True]


def test_arm_failure_retains_server_log_and_partial_observations(tmp_path, monkeypatch):
    from orchestrate import semantic_compare
    monkeypatch.setattr(bench, "clean_commit", lambda *_: "same")
    monkeypatch.setattr(bench, "runtime_bindings", lambda *_: {})
    monkeypatch.setattr(bench, "trusted_inputs", lambda *_: {"cases": []})
    monkeypatch.setattr(bench, "snapshot_identity", lambda *_: {})
    monkeypatch.setattr(bench, "swap_state", lambda: {"swapins": 0, "swapouts": 0})
    monkeypatch.setattr(semantic_compare, "evidence_tokenizer", lambda *_: object())
    @contextlib.contextmanager
    def owned(snapshot, root, expected, port_file, log):
        log.write("preserved server failure context\n")
        port_file.write_text("1")
        yield SimpleNamespace(poll=lambda: None, returncode=7)
    monkeypatch.setattr(bench, "_owned_server", owned)
    def fail(*args, **kwargs): raise RuntimeError("request failed")
    monkeypatch.setattr(bench, "json_request", fail)
    output = tmp_path / "arm00.json"
    with pytest.raises(RuntimeError, match="request failed"):
        bench.run_arm(tmp_path, tmp_path, "same", 0, 0, "base", output=output)
    retained = json.loads(Path(str(output) + ".partial.json").read_text())
    assert retained["status"] == "failed" and retained["server_returncode"] == 7
    assert retained["server_log"] == "preserved server failure context\n"
    assert not output.exists()


@pytest.mark.parametrize("deadline", ["nan", "inf", "-inf", "0"])
def test_invalid_or_expired_deadline_prevents_server_start(tmp_path, monkeypatch, deadline):
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", deadline)
    launches = []
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: launches.append(k))
    with pytest.raises((ValueError, TimeoutError)):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None):
            pytest.fail("server launch was permitted")
    assert launches == []


def test_server_preserves_earliest_absolute_deadline_and_inheritable_descriptors(tmp_path, monkeypatch):
    options = []
    process = SimpleNamespace(pid=12345, poll=lambda: None, wait=lambda **k: 0)
    monkeypatch.setenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", "1500")
    monkeypatch.setattr(bench.time, "monotonic", lambda: 1000.)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: options.append(k) or process)
    monkeypatch.setattr(bench.os, "killpg", lambda *a: None)
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
    assert options[0]["close_fds"] is False and options[0]["start_new_session"] is True
    assert float(options[0]["env"]["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"]) == 1500.


def test_repeated_termination_during_cleanup_does_not_interrupt_reap(tmp_path, monkeypatch):
    signals, waits = [], []
    original = signal.getsignal(signal.SIGTERM)
    class Process:
        pid = 12345
        def poll(self): return None
        def wait(self, **kwargs):
            waits.append(kwargs)
            if len(waits) == 1:
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                raise subprocess.TimeoutExpired("fixture", .2)
            return 0
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: Process())
    monkeypatch.setattr(bench.os, "killpg", lambda pid, signum: signals.append(signum))
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with pytest.raises(bench._ServerTermination):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
    assert signals == [signal.SIGTERM, signal.SIGTERM, signal.SIGKILL]
    assert waits == [{"timeout": .05}, {"timeout": .05}, {"timeout": .2}]
    assert signal.getsignal(signal.SIGTERM) is original


def test_first_termination_enters_cleanup_and_restores_handlers(tmp_path, monkeypatch):
    calls = []
    original = signal.getsignal(signal.SIGTERM)
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=12345,
        poll=lambda: None, wait=lambda **k: calls.append(("wait", k))))
    monkeypatch.setattr(bench.os, "killpg", lambda pid, signum: calls.append(("signal", signum)))
    monkeypatch.setattr(bench, "_group_alive", lambda *_: False)
    with pytest.raises(bench._ServerTermination):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None):
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
    assert calls == [("signal", signal.SIGTERM), ("signal", signal.SIGTERM),
        ("wait", {"timeout": .05}), ("signal", signal.SIGKILL), ("wait", {"timeout": .2})]
    assert signal.getsignal(signal.SIGTERM) is original


def test_surviving_server_group_fails_closed(tmp_path, monkeypatch):
    monkeypatch.delenv("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", raising=False)
    monkeypatch.setattr(bench.subprocess, "Popen", lambda *a, **k: SimpleNamespace(pid=12345, poll=lambda: None, wait=lambda **k: 0))
    monkeypatch.setattr(bench.os, "killpg", lambda *a: None)
    monkeypatch.setattr(bench, "_group_alive", lambda *_: True)
    with pytest.raises(ValueError, match="did not finish cleanup"):
        with bench._owned_server(tmp_path, tmp_path, "same", tmp_path / "port", None): pass
