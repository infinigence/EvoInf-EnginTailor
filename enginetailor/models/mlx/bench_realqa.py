"""Trusted complete-answer HTTP source pairs; the caller owns the Metal lock.

The loopback bridge and client retain the 2026-10-07 framework comparison's
Session API, HTTP/1.0, token-per-SSE-event and arrival timing boundaries.
Each fresh-process arm warms all sixteen requests before measuring all sixteen.
No arm, case, anomaly or quartet may be trimmed or redrawn.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.mlx import gate_m4 as quality
from enginetailor.models.mlx.contracts import DEFAULT_MODEL, DEFAULT_REVISION
from enginetailor.models.mlx.m4.support import environment_manifest
from orchestrate.acceptance_runner import _run_captured
from orchestrate.semantic_compare import (
    baseline_worktree, clean_commit, commit_pin, configure_target,
    fixed_inputs, git, sha256, snapshot_identity)

QUARTETS = tuple("ABBA" if i % 2 == 0 else "BAAB" for i in range(10))
ORDER = tuple("base" if letter == "A" else "candidate"
              for quartet in QUARTETS for letter in quartet)
T95_DF9 = 1.8331129326536335
LIMIT = 17179869184
ARM_PREFIX = "REALQA_ARM_JSON "
ROW_PREFIX = "REALQA_ROW_JSON "
# A normal arm must close the runner, validate source and exit Python. This
# prospective allowance is outside request timing, inside the inherited budget.
SERVER_EXIT_GRACE = 5.0
SERVER_CANCEL_GRACE = 0.2
SERVER_CLEANUP_RESERVE = 0.3
PROTOCOL = {
    "schema": "enginetailor.realqa_pair.v2", "quartets": list(QUARTETS),
    "resource_policy": "host-swap-telemetry-v1; valid nonnegative nondecreasing counters; allocator peak<=16GiB",
    "arm": "fresh process; complete ordered16 warmup then measured16; native16 diagnostic afterward",
    "primary": "HTTP client request start through terminal SSE/[DONE]/response closure",
    "ttft_tpot": "complete-event client arrival before JSON parsing; terminal EOS excluded",
    "generation": "greedy/no_think; fresh KV; checkpoint EOS or160tokens; context2048; BF16/fusion",
    "selected_api": "closeable MlxRunner.stream_tokens if present, otherwise Session.prefill_top1/decode_top1; native and semantic collection consume the same selected stream",
    "aggregate": "equal category geometric mean of case latencies; four categories",
    "acceptance": "mean quartet log(candidate/base)<0 and one-sided95% Student-t upper<0 df9; each case median ratio<=1.03; aggregate TTFT/TPOT<=1.03 when defined",
    "case_guard_estimator": "median of ten quartet case ratios, each ratio=geomean(two B case times)/geomean(two A case times)",
    "calibration": "A/A lower and upper one-sided95% Student-t bounds contain1; all case/TTFT/TPOT guards; no gain requirement",
    "independent": "supervisor repeats all40arms against same immutable source pair",
    "no_redraw": True, "effect_size_floor": None,
}


def canonical_hash(value):
    return __import__("hashlib").sha256(json.dumps(value, ensure_ascii=False,
        sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def runtime_bindings(root):
    """Bind every importable repository runtime blob, including transitive code."""
    root = Path(root).resolve(strict=True)
    result = {}
    for entry in git(root, "ls-files", "--stage", "--", "enginetailor").splitlines():
        attributes, name = entry.split("\t", 1)
        _mode, blob, stage = attributes.split()
        if stage != "0":
            raise ValueError("runtime has unresolved index entries")
        if Path(name).suffix not in {".py", ".so", ".dylib"}:
            continue
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ValueError("runtime source symlink escaped immutable worktree")
        result[name] = {"sha256": sha256(path), "git_blob": blob}
    if "enginetailor/models/mlx/m4/engine.py" not in result:
        raise ValueError("selected standalone runtime is missing")
    return result


def runtime_module(root):
    """Keep cached trusted judges; import selected runtime from exactly one tree."""
    root = Path(root).resolve(strict=True)
    for name in ("enginetailor", "enginetailor.models", "enginetailor.models.mlx",
                 "enginetailor.models.mlx.m4"):
        package = importlib.import_module(name)
        package.__path__ = [str(root.joinpath(*name.split(".")))]
    runtime = importlib.import_module("enginetailor.models.mlx.m4.engine")
    if not Path(runtime.__file__).resolve().is_relative_to(root):
        raise ValueError("runtime import escaped pinned source")
    return runtime


def source_pair(root, mode):
    root = Path(root).resolve(strict=True)
    candidate = clean_commit(root)
    if mode in {"calibrate", "qualify"}:
        # A/A and exact-tip qualification are not gain claims.
        base = candidate
    else:
        base = commit_pin(root, (root / ".task-base").read_text().strip())
        if base == candidate or git(root, "merge-base", base, candidate) != base:
            raise ValueError("gain needs a distinct committed descendant of exact task-base")
    return root, base, candidate


def trusted_inputs(snapshot):
    quality.load_suite()  # Frozen16/bilingual/hash check is the unchanged gate's.
    configure_target("mlx-m4", quality.SUITE_PATH)
    suite = json.loads(quality.SUITE_PATH.read_bytes())
    inputs = fixed_inputs(suite, Path(snapshot))
    inputs["cases"] = [{**row, "category": case["category"], "language": case["language"]}
                       for row, case in zip(inputs["cases"], suite["cases"])]
    if {c["category"] for c in inputs["cases"]} != {
            "closed_book", "false_premise", "grounded", "unanswerable"}:
        raise ValueError("frozen suite must retain its four categories")
    return inputs


def child_environment(snapshot):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENGINETAILOR_", "MLX_", "PYTORCH_"))
           and k not in {"PYTHONHOME", "PYTHONPATH"}}
    env.update(ENGINETAILOR_MODEL_DIR=str(snapshot), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONSAFEPATH="1", PYTHONUNBUFFERED="1")
    for key in ("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC", "ENGINETAILOR_CAPTURE_DEPTH"):
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def swap_state():
    raw = subprocess.check_output(["vm_stat"], text=True)
    counts = {}
    for label in ("Swapins", "Swapouts"):
        match = re.search(r"^" + label + r":\s+(\d+)\.", raw, re.M)
        if match is None:
            raise ValueError("missing system swap counters")
        counts[label.lower()] = int(match[1])
    counts["usage"] = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True).strip()
    return counts


def remaining(default=1200, *, reserve=0):
    """Respect the earliest inherited acceptance deadline, including cleanup."""
    raw = os.environ.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC")
    if raw is None:
        return default
    bound = float(raw)
    if not math.isfinite(bound):
        raise ValueError("invalid realqa child deadline")
    seconds = min(default, bound - time.monotonic() - reserve)
    if seconds <= 0:
        raise TimeoutError("realqa child deadline expired")
    return seconds


def _group_alive(pid):
    try:
        os.killpg(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@contextlib.contextmanager
def _standalone_metal_lock(path=None):
    """Same common lease, retained by inheriting live benchmark descendants."""
    import fcntl
    path = Path(path) if path is not None else Path.home() / ".cache/enginetailor/metal-measure.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another EngineTailor local experiment holds the Metal lock") from exc
        os.set_inheritable(descriptor, True)
        yield
    finally:
        # An explicit LOCK_UN would also unlock inherited copies in live
        # descendants. Closing releases only this owner's descriptor.
        os.close(descriptor)


class _ServerTermination(BaseException):
    pass


def _server_lifecycle(phase, *, log=None, **details):
    message = "REALQA_SERVER_LIFECYCLE " + json.dumps({"phase": phase,
        "monotonic": time.monotonic(), "pid": os.getpid(), **details})
    # Diagnostics must never bypass process or runner cleanup if the log
    # device fails (including a closed text stream).
    with contextlib.suppress(OSError, ValueError):
        print(message, file=log, flush=True)


@contextlib.contextmanager
def _owned_server(snapshot, root, expected, port_file, log):
    """Bound this arm's server group while preserving its inherited lease."""
    server = None
    pending = False
    completed = False
    cleanup_until = None
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    def forward(signum, unused):
        nonlocal pending
        first = not pending
        pending = True
        if server is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(server.pid, signum)
        if first:
            raise _ServerTermination(signum)
    def cleanup_signal(signum, unused):
        nonlocal pending, cleanup_until
        pending = True
        if cleanup_until is not None:
            cleanup_until = min(cleanup_until, time.monotonic() + SERVER_CANCEL_GRACE)
        if server is not None:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(server.pid, signum)
    leak = False
    try:
        for signum in handlers:
            signal.signal(signum, forward)
        environment = child_environment(snapshot)
        bound = time.monotonic() + 1200
        inherited = environment.get("ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC")
        if inherited is not None:
            inherited = float(inherited)
            if not math.isfinite(inherited):
                raise ValueError("invalid realqa child deadline")
            bound = min(bound, inherited)
        if bound - time.monotonic() <= 0.3:
            raise TimeoutError("realqa server lacks cleanup time")
        environment["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(bound)
        server = subprocess.Popen([sys.executable, "-P", str(Path(__file__).resolve()),
            "--server", "--runtime-worktree", str(root), "--expected-commit", expected,
            "--snapshot", str(snapshot), "--port-file", str(port_file)],
            cwd=CONTROL_ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True, close_fds=False)
        if pending:
            raise _ServerTermination()
        yield server
        completed = True
        if server.poll() is not None:
            leak = _group_alive(server.pid)
    finally:
        try:
            for signum in handlers:
                signal.signal(signum, cleanup_signal)
            if server is not None:
                # Error/cancellation cleanup must still finish inside the
                # enclosing capture wrapper's short escalation window.
                grace = SERVER_EXIT_GRACE if completed and not pending else SERVER_CANCEL_GRACE
                cleanup_until = min(time.monotonic() + grace, bound - SERVER_CLEANUP_RESERVE)
                # A signal can arrive after choosing the normal grace but
                # before initializing its cutoff; the handler then has no
                # cutoff to shorten. Once initialized, both paths only lower it.
                if pending:
                    cleanup_until = min(cleanup_until, time.monotonic() + SERVER_CANCEL_GRACE)
                _server_lifecycle("term", log=log, server_pid=server.pid,
                    completed=completed, deadline=bound, graceful_until=cleanup_until)
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(server.pid, signal.SIGTERM)
                while time.monotonic() < cleanup_until:
                    try:
                        server.wait(timeout=min(0.05, max(0, cleanup_until - time.monotonic())))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                _server_lifecycle("group_kill", log=log, server_pid=server.pid,
                    leader_returncode=server.poll(), cancelled=pending, graceful_until=cleanup_until)
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(server.pid, signal.SIGKILL)
                try:
                    server.wait(timeout=max(0, min(0.2, bound - time.monotonic())))
                except subprocess.TimeoutExpired as exc:
                    raise ValueError("realqa server did not reap within cleanup deadline") from exc
                _server_lifecycle("reaped", log=log, server_pid=server.pid,
                    returncode=server.poll())
                until = min(time.monotonic() + 0.08, bound)
                while _group_alive(server.pid) and time.monotonic() < until:
                    time.sleep(0.01)
                if _group_alive(server.pid):
                    raise ValueError("realqa server group did not finish cleanup")
        finally:
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    if leak:
        raise ValueError("realqa server descendants survived leader exit")
    if pending and completed:
        raise _ServerTermination()


def _check_tokens(tokens, eos):
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= 160
            or any(type(t) is not int or not 0 <= t < 151936 for t in tokens)
            or any(t in eos for t in tokens[:-1])):
        raise ValueError("invalid complete answer or suffix after EOS")
    reason = "stop" if tokens[-1] in eos else "length"
    if reason == "length" and len(tokens) != 160:
        raise ValueError("answer stopped before checkpoint EOS/budget")
    return reason


def selected_api(runner):
    return ("MlxRunner.stream_tokens" if callable(getattr(runner, "stream_tokens", None))
            else "Session.prefill_top1/decode_top1")


def selected_stream(runner, ids, eos, *, teacher_tokens=None):
    """Candidate may own generation scheduling; trusted code owns output bounds.

    stream_tokens must run fresh-state inference on the runner's selected
    forward, yield individual raw IDs, and be closeable. The optional
    teacher_tokens keyword drives the same computation by previous reference
    IDs and yields exactly one prediction per reference step, ignoring predicted
    EOS. Source review must reject different arithmetic or returned references.
    Source review must confirm inference and absence of stored-answer shortcuts.
    Neither this Interface nor Session may own metric or acceptance policy.
    close() must drain the generator's owned execution stream before releasing
    fresh KV; the final default-stream synchronize is an additional boundary.
    """
    stream = None
    session = None
    try:
        if selected_api(runner) == "MlxRunner.stream_tokens":
            stream = runner.stream_tokens(ids, max_new_tokens=160, eos_token_ids=tuple(eos),
                                          teacher_tokens=teacher_tokens)
            if not callable(getattr(stream, "close", None)):
                raise ValueError("selected generation stream must be explicitly closeable")
        else:
            session = runner.new_session()
            def session_steps():
                token = int(session.prefill_top1(ids))
                count = len(teacher_tokens) if teacher_tokens is not None else 160
                for index in range(count):
                    yield token
                    if index + 1 < count:
                        previous = teacher_tokens[index] if teacher_tokens is not None else token
                        token = int(session.decode_top1(previous))
            stream = session_steps()
        tokens = []
        for token in stream:
            count = len(teacher_tokens) if teacher_tokens is not None else 160
            if type(token) is not int or not 0 <= token < 151936 or len(tokens) >= count:
                raise ValueError("selected generation emitted invalid IDs or exceeded budget")
            tokens.append(token)
            yield token
            if teacher_tokens is None and token in eos:
                break
        if teacher_tokens is None:
            _check_tokens(tokens, eos)
        elif len(tokens) != len(teacher_tokens):
            raise ValueError("selected stream omitted teacher-forced predictions")
    finally:
        try:
            if stream is not None and callable(getattr(stream, "close", None)):
                stream.close()
        finally:
            session = None
            runner.mx.synchronize()


def serve(args):
    """One owned model lifetime, no lock nesting; same transport as report bridge."""
    from enginetailor.models.mlx.snapshot import load_tokenizer, resolve_snapshot
    if "ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC" not in os.environ:
        os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"] = str(time.monotonic() + 1200)
    remaining(reserve=0.3)
    root = Path(args.runtime_worktree).resolve(strict=True)
    if clean_commit(root) != args.expected_commit:
        raise ValueError("server source moved")
    bindings = runtime_bindings(root)
    snapshot_record = snapshot_identity(Path(args.snapshot))
    runtime = runtime_module(root)
    snap = resolve_snapshot(DEFAULT_MODEL, DEFAULT_REVISION)
    # The absolute deadline survives intermediary death; an orphan cannot sit
    # idle indefinitely with either a model or its inherited lease resident.
    runner = runtime.MlxRunner(snap, variant="fusion")
    server = None
    expired = False
    previous = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        tokenizer = load_tokenizer(snap)
        inputs = trusted_inputs(args.snapshot)
        eos = inputs["eos_token_ids"]
        hardware = dict(runner.mx.device_info())
        if (hardware.get("device_name") != "Apple M4"
                or hardware.get("memory_size") != LIMIT
                or set(runner.weight_dtypes) != {"bfloat16"}
                or set(runtime.mlx_parameter_dtype_summary(runner.model)) != {"bfloat16"}
                or runner.variant != "fusion"):
            raise ValueError("actual selected execution must be M4/16GiB BF16 fusion")
        environment = environment_manifest(snap, mlx_variant=runner.variant,
                                            runtime_weight_dtypes=runner.weight_dtypes)
        if (environment["packages"].get("mlx") != "0.31.2"
                or environment["packages"].get("mlx-lm") != "0.31.3"):
            raise ValueError("pinned MLX environment mismatch")
        prepared_peak = runner.memory_stats()["peak_bytes"]
        runner.reset_peak_memory()

        info = {"source_commit": args.expected_commit, "runtime_bindings": bindings,
                "snapshot": snapshot_record, "inputs_sha256": canonical_hash(inputs),
                "suite_sha256": quality.SUITE_SHA256, "environment": environment,
                "selected_api": selected_api(runner), "variant": "fusion",
                "preparation_peak_memory_bytes": prepared_peak}

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *unused):
                pass

            def send_json(self, value):
                data = json.dumps(value, ensure_ascii=False).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self.send_json({**info, "peak_memory_bytes": runner.memory_stats()["peak_bytes"]})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                ids = request["prompt"]
                if (request.get("n_predict") != 160 or request.get("ignore_eos") is not False
                        or not any(c["prompt_token_ids"] == ids for c in inputs["cases"])):
                    self.send_error(400, "Outside immutable real-question protocol")
                    return
                runner.mx.synchronize()
                if self.path == "/native":
                    started = time.perf_counter_ns()
                    tokens = []
                    steps = selected_stream(runner, ids, eos)
                    try:
                        for token in steps:
                            tokens.append(token)
                            if token in eos:
                                break
                    finally:
                        steps.close()
                        runner.mx.synchronize()
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    self.send_json({"output_token_ids": tokens,
                        "finish_reason": _check_tokens(tokens, eos), "native_e2e_ms": elapsed,
                        "raw_text": tokenizer.decode(tokens, skip_special_tokens=False)})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()

                def send(value):
                    self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")
                    self.wfile.flush()

                reason = "length"
                steps = selected_stream(runner, ids, eos)
                try:
                    for token in steps:
                        send({"tokens": [token], "cached_tokens": 0})
                        if token in eos:
                            reason = "stop"
                            break
                finally:
                    steps.close()
                    runner.mx.synchronize()
                send({"tokens": [], "finish_reason": reason, "cached_tokens": 0})
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = HTTPServer(("127.0.0.1", 0), Handler)
        Path(args.port_file).write_text(str(server.server_port))
        def terminate(*unused):
            _server_lifecycle("term_received")
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, terminate)
        try:
            while True:
                server.timeout = min(0.1, remaining(reserve=0.3))
                server.handle_request()
        except KeyboardInterrupt:
            pass
        except TimeoutError:
            expired = True
    finally:
        try:
            for signum in previous:
                signal.signal(signum, lambda *_: None)
            try:
                if server is not None:
                    _server_lifecycle("http_close_start")
                    server.server_close()
                    _server_lifecycle("http_close_done")
            finally:
                _server_lifecycle("runner_close_start")
                runner.close()
                _server_lifecycle("runner_close_done")
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
    if expired:
        raise TimeoutError("realqa server deadline expired; arm must fail")
    _server_lifecycle("source_validation_start")
    if clean_commit(root) != args.expected_commit or runtime_bindings(root) != bindings:
        raise ValueError("server source changed during owned lifetime")
    _server_lifecycle("source_validation_done")


def json_request(url, payload=None):
    body = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())


def stream_measure(url, payload, eos):
    # Same request serialization, complete-event timestamp and response-close
    # interval as reports/.../program/common.py; model is in a separate process.
    body = json.dumps(payload).encode()
    request = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    tokens, arrivals, data = [], [], []
    final, done = None, False
    started = time.perf_counter_ns()
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if line.strip() == b"":
                if not data:
                    continue
                arrived = (time.perf_counter_ns() - started) / 1e6
                event = b"\n".join(data)
                data = []
                if event == b"[DONE]":
                    done = True
                    break
                obj = json.loads(event)
                if final is not None or obj.get("cached_tokens") != 0:
                    raise ValueError("stream continued after finish or reused KV")
                incoming = obj.get("tokens")
                if not isinstance(incoming, list) or len(incoming) > 1:
                    raise ValueError("bridge must preserve token-per-event delivery")
                tokens.extend(incoming)
                arrivals.extend([arrived] * len(incoming))
                if obj.get("finish_reason"):
                    final = obj["finish_reason"]
            elif line.startswith(b"data:"):
                data.append(line[5:].lstrip(b" ").rstrip(b"\r\n"))
    e2e = (time.perf_counter_ns() - started) / 1e6
    if data or not done or final != _check_tokens(tokens, eos):
        raise ValueError("truncated stream or incorrect EOS/budget finish")
    visible = tokens[:-1] if tokens[-1] in eos else tokens[:]
    times = arrivals[:len(visible)]
    if not visible:
        raise ValueError("no visible output token for client TTFT")
    return {"output_token_ids": tokens, "visible_token_ids": visible,
            "finish_reason": final, "e2e_ms": e2e, "ttft_ms": times[0],
            "tpot_ms": (times[-1] - times[0]) / (len(times) - 1) if len(times) > 1 else None,
            "token_arrivals_ms": arrivals, "cached_tokens": 0, "done_received": done}


def _persist_partial(output, state):
    if output is not None:
        partial = Path(str(output) + ".partial.json")
        temporary = Path(str(partial) + ".tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False) + "\n")
        temporary.replace(partial)


def run_arm(snapshot, root, expected, quartet, position, role, *, output=None):
    state = {"status": "running", "source_commit": expected, "quartet": quartet,
             "position": position, "role": role, "rows": [], "native_diagnostic": []}
    _persist_partial(output, state)
    try:
        result = _run_arm(snapshot, root, expected, quartet, position, role, output=output, state=state)
    except BaseException as exc:
        state.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        _persist_partial(output, state)
        raise
    if output is not None:
        Path(str(output) + ".partial.json").unlink()
    return result


def _run_arm(snapshot, root, expected, quartet, position, role, *, output=None, state):
    root = Path(root).resolve(strict=True)
    if clean_commit(root) != expected:
        raise ValueError("arm source mismatch")
    bindings = runtime_bindings(root)
    inputs = trusted_inputs(snapshot)
    identity = snapshot_identity(Path(snapshot))
    from orchestrate.semantic_compare import evidence_tokenizer
    tokenizer = evidence_tokenizer(Path(snapshot))
    before_swap = swap_state()
    rows, native = state["rows"], state["native_diagnostic"]
    state.update(runtime_bindings=bindings, inputs=inputs, snapshot=identity, swap_before=before_swap)
    _persist_partial(output, state)
    with tempfile.TemporaryDirectory(prefix="enginetailor-realqa-arm-") as tmp:
        port_file = Path(tmp) / "port"
        with tempfile.TemporaryFile(mode="w+") as log:
            server = None
            try:
                with _owned_server(snapshot, root, expected, port_file, log) as server:
                    deadline = time.monotonic() + remaining(180, reserve=0.3)
                    while not port_file.is_file():
                        if server.poll() is not None or time.monotonic() > deadline:
                            raise ValueError("owned realqa bridge failed readiness")
                        time.sleep(0.05)
                    url = "http://127.0.0.1:" + port_file.read_text()
                    info = json_request(url)
                    state["server_info"] = info
                    _persist_partial(output, state)
                    if (info["source_commit"] != expected or info["runtime_bindings"] != bindings
                            or info["snapshot"] != identity
                            or info["inputs_sha256"] != canonical_hash(inputs)
                            or info["suite_sha256"] != quality.SUITE_SHA256):
                        raise ValueError("server/client source, checkpoint or inputs mismatch")
                    for warmup in (True, False):
                        for case in inputs["cases"]:
                            measured = stream_measure(url, {"prompt": case["prompt_token_ids"],
                                "n_predict": 160, "ignore_eos": False}, inputs["eos_token_ids"])
                            row = {**case, **measured, "warmup": warmup, "quartet": quartet,
                                "position": position, "role": role, "source_commit": expected,
                                "raw_text": tokenizer.decode(measured["output_token_ids"], skip_special_tokens=False),
                                "text": tokenizer.decode(measured["output_token_ids"], skip_special_tokens=True)}
                            row["output_sha256"] = canonical_hash({k: row[k] for k in
                                ("output_token_ids", "raw_text", "text", "finish_reason")})
                            rows.append(row)
                            _persist_partial(output, state)
                            print("REALQA_PROGRESS " + json.dumps({"quartet": quartet, "position": position,
                                "role": role, "id": row["id"], "warmup": warmup,
                                "e2e_ms": row["e2e_ms"]}), flush=True)
                    for case in inputs["cases"]:
                        native.append({**case, **json_request(url + "/native", {
                            "prompt": case["prompt_token_ids"], "n_predict": 160, "ignore_eos": False})})
                        _persist_partial(output, state)
                    final_info = json_request(url)
            finally:
                log.seek(0)
                server_log = log.read()
                state.update(server_returncode=None if server is None else server.returncode, server_log=server_log)
                _persist_partial(output, state)
                if server_log:
                    print("REALQA_SERVER_LOG " + json.dumps(server_log), flush=True)
    after_swap = swap_state()
    if (server.returncode != 0 or clean_commit(root) != expected
            or runtime_bindings(root) != bindings or snapshot_identity(Path(snapshot)) != identity):
        raise ValueError("owned bridge failed cleanup or source/checkpoint changed")
    arm = {"schema": PROTOCOL["schema"], "quartet": quartet, "position": position,
        "role": role, "source_commit": expected, "runtime_bindings": bindings,
        "snapshot": identity, "suite_sha256": quality.SUITE_SHA256,
        "inputs_sha256": canonical_hash(inputs), "protocol_sha256": canonical_hash(PROTOCOL),
        "bridge_sha256": sha256(Path(__file__)), "environment": info["environment"],
        "variant": info["variant"], "selected_api": info["selected_api"], "rows": rows,
        "native_diagnostic": native, "swap_before": before_swap, "swap_after": after_swap,
        "preparation_peak_memory_bytes": info["preparation_peak_memory_bytes"],
        "peak_memory_bytes": final_info["peak_memory_bytes"]}
    if output is not None:
        output = Path(output)
        with output.open("x") as stream:
            json.dump(arm, stream, ensure_ascii=False)
            stream.write("\n")
        print(ARM_PREFIX + json.dumps({"path": str(output.resolve()), "sha256": sha256(output)}), flush=True)
    else:
        print(ARM_PREFIX + json.dumps(arm, ensure_ascii=False), flush=True)
    return arm


def positive(value):
    return type(value) in {float, int} and math.isfinite(value) and value > 0


def category_score(rows, field):
    by_category = {}
    for row in rows:
        value = row[field]
        if value is not None:
            if not positive(value):
                raise ValueError("invalid finite positive latency")
            by_category.setdefault(row["category"], []).append(math.log(value))
    return math.exp(statistics.mean(statistics.mean(v) for v in by_category.values())) if by_category else None


def summarize(arms):
    rows = [r for arm in arms for r in arm["rows"] if not r["warmup"]]
    cases = {}
    for row in rows:
        cases.setdefault(row["id"], []).append(row)
    for values in cases.values():
        if any(r["tpot_ms"] is None for r in values) and any(r["tpot_ms"] is not None for r in values):
            raise ValueError("single-token TPOT availability changed within the same source")
    medians = [{"id": key, "category": values[0]["category"],
        **{field: statistics.median(r[field] for r in values) if all(r[field] is not None for r in values)
           else None for field in ("e2e_ms", "ttft_ms", "tpot_ms")}}
        for key, values in cases.items()]
    return {"case_medians": {r["id"]: r for r in medians},
            **{field: category_score(medians, field) for field in ("e2e_ms", "ttft_ms", "tpot_ms")}}


def validate_arms(arms, base, candidate, inputs, bindings, identity):
    if len(arms) != 40 or len(inputs["cases"]) != 16:
        raise ValueError("all ten full counterbalanced quartets are required")
    eos = inputs["eos_token_ids"]
    execution = {}
    for index, arm in enumerate(arms):
        role = ORDER[index]
        expected = base if role == "base" else candidate
        if (arm["quartet"], arm["position"], arm["role"], arm["source_commit"]) != (
                index // 4, index % 4, role, expected):
            raise ValueError("arm order/source identity mismatch")
        if (arm["runtime_bindings"] != bindings[role] or arm["snapshot"] != identity
                or arm["inputs_sha256"] != canonical_hash(inputs)
                or arm["suite_sha256"] != quality.SUITE_SHA256
                or arm["protocol_sha256"] != canonical_hash(PROTOCOL)
                or arm["bridge_sha256"] != sha256(Path(__file__))
                or arm["variant"] != "fusion"
                or arm["selected_api"] not in {"Session.prefill_top1/decode_top1", "MlxRunner.stream_tokens"}):
            raise ValueError("arm source/evidence/protocol binding mismatch")
        current = {k: arm[k] for k in ("environment", "variant", "selected_api")}
        if role in execution and execution[role] != current:
            raise ValueError("source arm environment or selected execution changed")
        execution[role] = current
        device = arm["environment"].get("mlx_device", {})
        packages = arm["environment"].get("packages", {})
        if (device.get("device_name") != "Apple M4" or device.get("memory_size") != LIMIT
                or packages.get("mlx") != "0.31.2" or packages.get("mlx-lm") != "0.31.3"):
            raise ValueError("arm hardware or pinned environment mismatch")
        for key in ("preparation_peak_memory_bytes", "peak_memory_bytes"):
            if type(arm[key]) is not int or not 0 <= arm[key] <= LIMIT:
                raise ValueError("arm exceeds16GiB or lacks lifecycle memory evidence")
        for key in ("swapins", "swapouts"):
            before, after = (arm.get(side, {}).get(key) for side in ("swap_before", "swap_after"))
            if type(before) is not int or before < 0 or type(after) is not int or after < before:
                raise ValueError("measured arm lacks valid nondecreasing host swap counters")
        if len(arm["rows"]) != 32 or len(arm["native_diagnostic"]) != 16:
            raise ValueError("arm lacks complete warmup/measured/native suites")
        for row_index, row in enumerate(arm["rows"]):
            case = inputs["cases"][row_index % 16]
            if (any(row[k] != case[k] for k in case)
                    or row["warmup"] is not (row_index < 16)
                    or (row["quartet"], row["position"], row["role"], row["source_commit"]) != (
                        index // 4, index % 4, role, expected)):
                raise ValueError("missing/reordered/duplicate observation")
            tokens = row["output_token_ids"]
            if (row["finish_reason"] != _check_tokens(tokens, eos)
                    or row["cached_tokens"] != 0 or row["done_received"] is not True
                    or row["output_sha256"] != canonical_hash({k: row[k] for k in
                        ("output_token_ids", "raw_text", "text", "finish_reason")})):
                raise ValueError("complete output payload or stop binding mismatch")
            times = row["token_arrivals_ms"]
            visible = tokens[:-1] if tokens[-1] in eos else tokens[:]
            if (row["visible_token_ids"] != visible or not visible or len(times) != len(tokens)
                    or any(not positive(t) for t in times) or times != sorted(times)
                    or not positive(row["e2e_ms"]) or row["e2e_ms"] < times[-1]
                    or row["ttft_ms"] != times[0]):
                raise ValueError("client event arrival timing binding mismatch")
            tpot = (times[len(visible)-1] - times[0]) / (len(visible)-1) if len(visible) > 1 else None
            if row["tpot_ms"] != tpot or (tpot is not None and not positive(tpot)):
                raise ValueError("visible-token TPOT binding mismatch")
        for case, native in zip(inputs["cases"], arm["native_diagnostic"]):
            if (any(native[k] != case[k] for k in case)
                    or native["finish_reason"] != _check_tokens(native["output_token_ids"], eos)
                    or not positive(native["native_e2e_ms"]) or not isinstance(native["raw_text"], str)):
                raise ValueError("missing complete native answer diagnostic")


def decide(arms, base, candidate, inputs, bindings, identity):
    validate_arms(arms, base, candidate, inputs, bindings, identity)
    logs, quartets = [], []
    for index in range(10):
        group = arms[index*4:index*4+4]
        scores = {role: [category_score([r for r in arm["rows"] if not r["warmup"]], "e2e_ms")
                        for arm in group if arm["role"] == role] for role in ("base", "candidate")}
        log_ratio = statistics.mean(map(math.log, scores["candidate"])) - statistics.mean(map(math.log, scores["base"]))
        logs.append(log_ratio)
        quartets.append({"quartet": index, "order": QUARTETS[index], "scores_ms": scores,
                         "log_ratio": log_ratio, "ratio": math.exp(log_ratio)})
    mean = statistics.mean(logs)
    interval = T95_DF9 * statistics.stdev(logs) / math.sqrt(10)
    lower, upper = mean - interval, mean + interval
    summaries = {role: summarize([a for a in arms if a["role"] == role])
                 for role in ("base", "candidate")}
    case_quartets = {c["id"]: [] for c in inputs["cases"]}
    for index in range(10):
        group = arms[index*4:index*4+4]
        for case in inputs["cases"]:
            values = {role: [next(r["e2e_ms"] for r in arm["rows"] if not r["warmup"] and r["id"] == case["id"])
                            for arm in group if arm["role"] == role] for role in ("base", "candidate")}
            case_quartets[case["id"]].append(math.exp(statistics.mean(map(math.log, values["candidate"]))
                - statistics.mean(map(math.log, values["base"]))))
    cases = {key: statistics.median(values) for key, values in case_quartets.items()}
    guards = {}
    for field in ("ttft_ms", "tpot_ms"):
        availability = all((summaries["base"]["case_medians"][c["id"]][field] is None) ==
                           (summaries["candidate"]["case_medians"][c["id"]][field] is None)
                           for c in inputs["cases"])
        before, after = summaries["base"][field], summaries["candidate"][field]
        ratio = after / before if before is not None and after is not None else None
        guards[field] = {"ratio": ratio, "availability_matches": availability,
                         "passed": availability and (ratio is None or ratio <= 1.03)}
    stability = mean < 0 and upper < 0
    case_guard = all(r <= 1.03 for r in cases.values())
    return {"protocol": PROTOCOL, "protocol_sha256": canonical_hash(PROTOCOL),
        "base_commit": base, "candidate_commit": candidate, "quartets": quartets,
        "mean_log_ratio": mean, "candidate_base_ratio": math.exp(mean),
        "one_sided95_upper_ratio": math.exp(upper), "student_t_df": 9,
        "one_sided95_lower_ratio": math.exp(lower),
        "student_t_critical": T95_DF9, "stable_positive_gain": stability,
        "case_median_ratios": cases, "case_guard_passed": case_guard,
        "case_quartet_ratios": case_quartets,
        "aggregate_guards": guards, "summaries": summaries,
        "primary_values_ms": {role: math.exp(statistics.mean(math.log(category_score(
            [r for r in arm["rows"] if not r["warmup"]], "e2e_ms"))
            for arm in arms if arm["role"] == role)) for role in ("base", "candidate")},
        "gain_passed": stability and case_guard and all(g["passed"] for g in guards.values()),
        "calibration_passed": lower <= 0 <= upper and case_guard and all(g["passed"] for g in guards.values()),
        "execution_identity": {role: {k: next(a for a in arms if a["role"] == role)[k]
                                      for k in ("environment", "variant", "selected_api")}
                               for role in ("base", "candidate")},
        "independent_repeat_required": True, "arms_sha256": canonical_hash(arms)}


def worker_output(root):
    branch = git(Path(root), "branch", "--show-current")
    if not re.fullmatch(r"task/[a-z0-9][a-z0-9-]*", branch):
        raise ValueError("gain receipt belongs to one isolated task/<slug> worktree")
    return Path(root).resolve() / "runs" / branch[5:] / "realqa" / "worker"


def save_json_exclusive(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def validate_worker_receipt(snapshot, root):
    root, base, candidate = source_pair(root, "gain")
    output = worker_output(root)
    receipt = json.loads((output / "receipt.json").read_text())
    names = {"arm%02d.json" % index for index in range(40)} | {"inputs.json", "request.json", "summary.json"}
    if receipt.get("status") != "completed" or set(receipt.get("artifacts", {})) != names:
        raise ValueError("worker requires exactly one completed full40 raw receipt")
    for name, digest in receipt["artifacts"].items():
        if sha256(output / name) != digest:
            raise ValueError("worker full40 artifact changed: " + name)
    request = json.loads((output / "request.json").read_text())
    inputs, identity = trusted_inputs(snapshot), snapshot_identity(Path(snapshot))
    candidate_bindings = runtime_bindings(root)
    with baseline_worktree(root, base) as baseline:
        base_bindings = runtime_bindings(baseline)
    bindings = {"base": base_bindings, "candidate": candidate_bindings}
    expected = {"mode": "gain", "base_commit": base, "candidate_commit": candidate,
        "bindings": bindings, "snapshot": identity, "suite_sha256": quality.SUITE_SHA256,
        "inputs_sha256": canonical_hash(inputs), "protocol_sha256": canonical_hash(PROTOCOL),
        "benchmark_sha256": sha256(Path(__file__))}
    if request != expected or json.loads((output / "inputs.json").read_text()) != inputs:
        raise ValueError("worker receipt source/tool/checkpoint/input/protocol mismatch")
    arms = [json.loads((output / ("arm%02d.json" % i)).read_text()) for i in range(40)]
    summary = decide(arms, base, candidate, inputs, bindings, identity)
    if summary != json.loads((output / "summary.json").read_text()) or not summary["gain_passed"]:
        raise ValueError("worker full40 did not independently satisfy prospective gain rule")
    return {"path": str(output), "receipt_sha256": sha256(output / "receipt.json"),
            "summary": summary, "request_sha256": sha256(output / "request.json")}


def run_pair(snapshot, root, mode="gain", *, arm_executor=None, output=None):
    root, base, candidate = source_pair(root, mode)
    inputs, identity = trusted_inputs(snapshot), snapshot_identity(Path(snapshot))
    candidate_bindings = runtime_bindings(root)
    output = Path(output) if output is not None else Path(tempfile.mkdtemp(prefix="enginetailor-realqa-evidence-")).joinpath("draw")
    output.mkdir(parents=True, exist_ok=False)
    save_json_exclusive(output / "attempt.json", {"base_commit": base, "candidate_commit": candidate,
        "mode": mode, "protocol_sha256": canonical_hash(PROTOCOL), "started_at_ns": time.time_ns()})
    arms = []
    with baseline_worktree(root, base) as baseline:
        base_bindings = runtime_bindings(baseline)
        request = {"mode": mode, "base_commit": base, "candidate_commit": candidate,
            "bindings": {"base": base_bindings, "candidate": candidate_bindings},
            "snapshot": identity, "suite_sha256": quality.SUITE_SHA256,
            "inputs_sha256": canonical_hash(inputs), "protocol_sha256": canonical_hash(PROTOCOL),
            "benchmark_sha256": sha256(Path(__file__))}
        save_json_exclusive(output / "request.json", request)
        save_json_exclusive(output / "inputs.json", inputs)
        print("REALQA_PROTOCOL_JSON " + json.dumps({"protocol": PROTOCOL, "mode": mode,
            "base_commit": base, "candidate_commit": candidate,
            "base_runtime_bindings_sha256": canonical_hash(base_bindings),
            "candidate_runtime_bindings_sha256": canonical_hash(candidate_bindings),
            "snapshot_manifest_sha256": identity["manifest_sha256"],
            "inputs_sha256": canonical_hash(inputs), "suite_sha256": quality.SUITE_SHA256,
            "evidence_directory": str(output.resolve())}), flush=True)
        for index, role in enumerate(ORDER):
            tree, commit = (baseline, base) if role == "base" else (root, candidate)
            if arm_executor is None:
                argv = [sys.executable, "-P", str(Path(__file__).resolve()), "--arm",
                    "--runtime-worktree", str(tree), "--expected-commit", commit,
                    "--quartet", str(index//4), "--position", str(index%4), "--role", role,
                    "--snapshot", str(snapshot), "--arm-output", str(output / ("arm%02d.json" % index))]
                code, captured_output = _run_captured(argv, cwd=CONTROL_ROOT,
                    environment=child_environment(snapshot), timeout_seconds=1200)
                entries = [json.loads(line[len(ARM_PREFIX):]) for line in captured_output.splitlines()
                           if line.startswith(ARM_PREFIX)]
                if code or len(entries) != 1:
                    raise ValueError("source arm failed or lacks complete bound evidence; no redraw")
                expected_path = (output / ("arm%02d.json" % index)).resolve()
                if entries[0] != {"path": str(expected_path), "sha256": sha256(expected_path)}:
                    raise ValueError("arm artifact binding mismatch")
                arm = json.loads(expected_path.read_text())
            else:
                arm = arm_executor(snapshot, tree, commit, index//4, index%4, role)
                save_json_exclusive(output / ("arm%02d.json" % index), arm)
            arms.append(arm)
        result = decide(arms, base, candidate, inputs,
            {"base": base_bindings, "candidate": candidate_bindings}, identity)
        if clean_commit(baseline) != base or runtime_bindings(baseline) != base_bindings:
            raise ValueError("baseline moved during full paired set")
    if clean_commit(root) != candidate or runtime_bindings(root) != candidate_bindings:
        raise ValueError("candidate moved during full paired set")
    save_json_exclusive(output / "summary.json", result)
    names = ["arm%02d.json" % index for index in range(40)] + ["inputs.json", "request.json", "summary.json"]
    receipt = {"status": "completed", "artifacts": {name: sha256(output / name) for name in names}}
    save_json_exclusive(output / "receipt.json", receipt)
    result = {**result, "mode": mode, "evidence_directory": str(output.resolve()),
        "receipt_sha256": sha256(output / "receipt.json"), "benchmark_sha256": sha256(Path(__file__)),
        "snapshot_manifest_sha256": identity["manifest_sha256"],
        "inputs_sha256": canonical_hash(inputs), "suite_sha256": quality.SUITE_SHA256}
    print("REALQA_PAIR_JSON " + json.dumps(result, ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, required=True)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--mode", choices=("gain", "calibrate", "qualify"), default="gain")
    parser.add_argument("--server", action="store_true")
    parser.add_argument("--arm", action="store_true")
    parser.add_argument("--expected-commit")
    parser.add_argument("--port-file")
    parser.add_argument("--quartet", type=int, choices=range(10))
    parser.add_argument("--position", type=int, choices=range(4))
    parser.add_argument("--role", choices=("base", "candidate"))
    parser.add_argument("--arm-output", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not args.snapshot:
        parser.error("an existing pinned local snapshot is required")
    if args.server:
        if not args.expected_commit or not args.port_file:
            parser.error("internal server requires source commit and port file")
        serve(args)
    elif args.arm:
        if not args.expected_commit or args.quartet is None or args.position is None or not args.role:
            parser.error("internal arm needs complete source/quartet/position/role")
        run_arm(args.snapshot, args.runtime_worktree, args.expected_commit, args.quartet, args.position, args.role,
                output=args.arm_output)
    else:
        # Standalone benchmark is also a complete owned Metal job.
        with _standalone_metal_lock():
            result = run_pair(args.snapshot, args.runtime_worktree, args.mode,
                output=args.output or (worker_output(args.runtime_worktree) if args.mode == "gain" else None))
            if (args.mode == "gain" and not result["gain_passed"]
                    or args.mode == "calibrate" and not result["calibration_passed"]):
                raise SystemExit(1)


if __name__ == "__main__":
    main()
