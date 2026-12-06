"""In-process driver for `headroom report --driver`: per-cycle stamps, primitive rates and a self-attached trace.

    rec = CycleRecorder(commit=sha, mode="prod")
    rec.roofline.update(achievable_rates())
    with rec.phase("decode_untraced"):
        run_cycles(rec)
    tr = self_trace(os.getpid(), "/abs/new/capture-dir", time_limit=60)
    with rec.phase("decode_TRACED") as ph:
        run_cycles(rec)
    ph["trace"] = tr.stop()      # or `with self_trace(...) as tr:`, which stops it if the phase raises
    rec.save("driver.json")

where each cycle of run_cycles calls rec.cycle(k=depth), then rec.mark("build"), rec.mark("encode"),
rec.mark("wait") and rec.mark("host", a=accepted) at the end of each host phase. The report pairs a phase
named X_TRACED with X_untraced to remove the trace overhead. Stdlib only, except achievable_rates (MLX).
"""
from __future__ import annotations

import contextlib
import json
import os
import signal
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

from .trace import PHASE_KEYS

SCHEMA = "enginetailor.headroom.driver.v1"
BOUNDARIES = tuple(k[:-len("_ms")] for k in PHASE_KEYS)   # build, encode, wait, host
ENV_KEYS = ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")
RECORDING_MARKERS = ("Ctrl-C", "to stop")   # what xctrace record prints once it is recording


class CycleRecorder:
    """Builds the driver JSON: {schema, commit, mode, env, phases: {name: {starts, cycle_log, cycles, ...}}, roofline}.

    starts[i] is the epoch time at which cycle i began, and cycle_log[i] holds how long each host phase took.
    Durations come from `clock`; `wall` anchors each phase to epoch time, the clock the trace's time-info uses.
    """

    def __init__(self, commit=None, mode=None, env=None, clock=time.perf_counter, wall=time.time):
        self.commit, self.mode = commit, mode
        self.env = {k: os.environ.get(k) for k in ENV_KEYS} if env is None else env
        self.phases, self.roofline = {}, {}
        self._clock, self._wall = clock, wall
        self._ph = None

    @contextlib.contextmanager
    def phase(self, name, **fields):
        """Collect the cycles run inside the block as phase `name`. Yields the phase dict for extra fields."""
        if self._ph is not None:
            raise RuntimeError("phase %r opened inside another phase" % name)
        if name in self.phases:
            raise ValueError("phase %r already recorded" % name)
        ph = self.phases[name] = dict(fields, starts=[], cycle_log=[])
        self._ph, self._anchor = ph, (self._wall(), self._clock())
        try:
            yield ph
        finally:
            ph["cycles"] = len(ph["cycle_log"])
            self._ph = None

    def cycle(self, **fields):
        """Start a cycle. `fields` (e.g. k = draft depth) go into its cycle_log entry."""
        if self._ph is None:
            raise RuntimeError("cycle() outside a phase")
        now = self._clock()
        wall0, clock0 = self._anchor
        self._ph["starts"].append(wall0 + (now - clock0))
        self._ph["cycle_log"].append(dict({k: 0.0 for k in PHASE_KEYS}, **fields))
        self._last, self._next = now, 0

    def mark(self, boundary, **fields):
        """End host phase `boundary` (build, encode, wait, host, in that order) of the current cycle."""
        i = BOUNDARIES.index(boundary)
        if self._ph is None or not self._ph["cycle_log"]:
            raise RuntimeError("mark(%r) before cycle()" % boundary)
        if i < self._next:
            raise ValueError("mark(%r) after mark(%r)" % (boundary, BOUNDARIES[self._next - 1]))
        now = self._clock()
        entry = self._ph["cycle_log"][-1]
        entry[PHASE_KEYS[i]] = 1e3 * (now - self._last)
        entry.update(fields)
        self._last, self._next = now, i + 1

    def save(self, path):
        doc = {"schema": SCHEMA, "commit": self.commit, "mode": self.mode, "env": self.env, "phases": self.phases,
               "roofline": self.roofline}
        Path(path).write_text(json.dumps(doc, indent=1) + "\n")


def best_of(fn, n=5, inner=1, sync=None):
    """(best, median) seconds per call of fn over n rounds of `inner` calls, after one warm-up call.

    Without `sync` the calls themselves are timed. With it (a lazy framework such as MLX) the calls only build
    the work, untimed, and sync(outputs) runs it: only that is timed.
    """
    warm = fn()
    if sync is not None:
        sync([warm])
    ts = []
    for _ in range(n):
        if sync is None:
            t0 = time.perf_counter()
            for _ in range(inner):
                fn()
        else:
            outs = [fn() for _ in range(inner)]
            t0 = time.perf_counter()
            sync(outs)
        ts.append((time.perf_counter() - t0) / inner)
    return min(ts), st.median(ts)


def rate(best_s, median_s, bytes_moved=None, flops=None):
    """One roofline entry, as driver_primitives and achievable_from read it."""
    if bytes_moved is not None:
        return {"bytes_moved": bytes_moved, "best_s": best_s, "median_s": median_s,
                "GBps_best": bytes_moved / best_s / 1e9}
    return {"flops": flops, "best_s": best_s, "median_s": median_s, "TFLOPs_best": flops / best_s / 1e12}


def achievable_rates(gib=4.0, matmul=(8192, 8192, 8192), n=5):
    """Measured bf16 copy, sum, row-sum and matmul rates on the default MLX device (not data-sheet peaks)."""
    import mlx.core as mx

    def sync(outs):
        mx.eval(outs)
        mx.synchronize()

    cols = 32768   # 2-D, because a 1-D length of 2^31 elements overflows int32
    x = mx.ones((max(1, int(gib * 2 ** 30 / 2 / cols)), cols), mx.bfloat16)
    mx.eval(x)
    tag = "bf16_%gGiB" % gib
    r = {"copy_neg_" + tag: rate(*best_of(lambda: -x, n, sync=sync), bytes_moved=2 * x.nbytes),
         "sum_" + tag: rate(*best_of(lambda: mx.sum(x), n, sync=sync), bytes_moved=x.nbytes),
         "rowsum_" + tag: rate(*best_of(lambda: mx.sum(x, axis=-1), n, sync=sync), bytes_moved=x.nbytes)}
    del x
    m, k, nn = matmul
    a = mx.random.normal((m, k)).astype(mx.bfloat16)
    b = mx.random.normal((k, nn)).astype(mx.bfloat16)
    mx.eval(a, b)
    r["matmul_bf16_%dx%dx%d" % matmul] = rate(*best_of(lambda: a @ b, n, inner=10, sync=sync), flops=2 * m * k * nn)
    mx.clear_cache()
    return r


def _reap(proc, timeout_s):
    """Wait for the capture; past timeout_s kill its process group and raise."""
    try:
        return proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        raise RuntimeError("capture did not finish within %.0f s; killed" % timeout_s) from None


class SelfTrace:
    """A running `headroom capture --attach` of this process. As a context manager it stops on exit."""

    def __init__(self, proc, out, deadline):
        self.proc, self.out, self._deadline = proc, out, deadline
        self.receipt = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.receipt is None:
            self.receipt = self.stop()
        return False

    def stop(self, timeout_s=900):
        """End the recording and wait for xctrace to save and the tables to export. Returns capture.json.

        Past the time limit xctrace has stopped by itself and the capture may be exporting, so no signal is sent.
        """
        if self.proc.poll() is None and time.monotonic() < self._deadline:
            os.killpg(self.proc.pid, signal.SIGINT)
        _, err = _reap(self.proc, timeout_s)
        receipt = self.out / "capture.json"
        self.receipt = (json.loads(receipt.read_text()) if receipt.exists() else
                        {"status": "failed", "returncode": self.proc.returncode, "stderr": err[-2000:]})
        return self.receipt


def self_trace(pid, out_dir, time_limit, shader_timeline=True, start_timeout_s=25.0, settle_s=2.0):
    """Start `headroom capture --attach pid` and return a SelfTrace once xctrace reports that it is recording.

    The capture runs in its own session, so SIGINT from stop() reaches it and xctrace and nothing else.
    """
    out = Path(out_dir).resolve()
    cmd = [sys.executable, "-m", "enginetailor.headroom", "capture", "--attach", str(pid),
           "--time-limit", "%g" % time_limit, "--out", str(out)]
    if not shader_timeline:
        cmd.append("--no-shader-timeline")
    env = dict(os.environ)
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join([root] + [p for p in [env.get("PYTHONPATH")] if p])
    t0 = time.monotonic()
    # stdout is not read until stop(); a pipe there could fill during a long recording and stall capture.
    proc = subprocess.Popen(cmd, env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                            text=True)
    log = out / "record.stdout"
    while time.monotonic() - t0 < start_timeout_s and proc.poll() is None:
        if log.exists() and any(m in log.read_text() for m in RECORDING_MARKERS):
            time.sleep(settle_s)
            return SelfTrace(proc, out, t0 + time_limit - 1.0)
        time.sleep(0.1)
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGINT)
    _, err = _reap(proc, max(start_timeout_s, 300.0))
    raise RuntimeError("capture did not start recording within %.0f s: %s" % (start_timeout_s, err[-1000:]))
