"""Trusted judge and trial ledger for the Inkling-2-Mini / oMLX lane.

Testing is separate from optimization. A worker or manager only *submits* a
committed candidate; this judge, running from the controller checkout, does
everything that produces a number:

1. freezes the candidate commit into its own detached worktree under the
   evidence root (the worker cannot edit what is measured);
2. under the shared accelerator lock, refuses to start unless no
   ``omlx-server`` runs and port 8123 is free, then launches exactly one
   server from the frozen overlay with a controller-held key, its own
   ``--base-path``, ``--no-cache --headless``, a physical-footprint ceiling
   on that process and machine-wide swap/free-memory guards;
3. proves the listener is that process and reads its settings back;
4. runs the lane's unchanged evaluators against that server -- the E2E bench
   on the chosen tier (compared with the stored baseline), and on ``full`` the
   gate, its negative control and the semantic check;
5. stops the server and re-checks both guards;
6. appends exactly one row to the append-only trial ledger -- whatever the
   outcome, including crashes, timeouts, memory aborts and guard refusals.

Two tiers:

* ``fast`` -- screening: E2E quick tier (3 cells x 1024 out) x 2 repeats,
  against the stored quick baseline; no gate. Never admission.
* ``full`` -- admission: E2E full tier (6 cells) x 3 repeats against the
  stored full baseline, plus gate, ``--negative-control`` and semantic.

Ledger (``<evidence-root>/ledger/``), writable only by this process:

* ``trials.jsonl`` -- one complete JSON record per trial (append-only, flock);
* ``trials.csv`` -- the same trial flattened to one row, same lock;
* ``progress.csv`` -- regenerated from ``trials.jsonl``: best admitted suite
  latency so far, in trial order.

A candidate submits by commit, never by numbers:

    python orchestrate/inkling2_judge.py --config <judge.json> submit \
        --candidate <commit> --tier fast|full --round <id> [--arm <name>]

``best`` prints the current best admitted trial; ``ledger`` prints the CSV.
The judge never edits the gate, the oracle, the reference pin, the prompts,
the thresholds or the stored baselines; it runs them as they are.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.util
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate.lock_run import acquired_locks  # noqa: E402

SCHEMA = "enginetailor.inkling2-trial.v1"
ROUND_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,79}\Z")
COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
OMLX_CLI = "/Applications/oMLX.app/Contents/MacOS/omlx-cli"
APP_RESOURCES = "/Applications/oMLX.app/Contents/Resources"
PORT = 8123
TIERS = {
    "fast": {"e2e_tier": "quick", "repeats": 2, "baseline": "quick_baseline", "gate": False},
    "full": {"e2e_tier": "full", "repeats": 3, "baseline": "full_baseline", "gate": True},
}
CELLS = ("e1k/o1024", "e10k/o1024", "e100k/o1024", "e1k/o8192", "e10k/o8192", "e100k/o8192")
CSV_FIELDS = (
    ["trial", "utc", "round", "tier", "arm", "candidate_commit", "overlay_sha256", "status",
     "verdict", "reason", "suite_request_latency_s", "baseline_suite_s", "suite_change",
     "gate", "control", "semantic", "garbled", "max_rss_gb", "min_free_gb", "max_swap_gb", "free_gb_before",
     "omlx_servers_before", "baseline_sha256", "evaluators_sha256", "wall_s"]
    + [f"{c}:{m}" for c in CELLS for m in ("ttft_s", "tpot_ms", "step_ms", "step_change", "prefill_tok_s",
                                           "mtp_accept", "mtp_tok_per_cycle", "request_latency_s")]
)


class Refused(RuntimeError):
    """A precondition failed before any model ran; still recorded as a trial."""


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_digest(root: Path) -> str:
    """Content address of a directory: sorted relative paths and bytes."""
    h = hashlib.sha256()
    for path in sorted(p for p in Path(root).rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        h.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def git(repo, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --------------------------------------------------------------------------- config

def load_config(path: Path) -> dict:
    """The judge config is controller-owned; every input it names is hash-pinned."""
    config = json.loads(Path(path).read_text())
    required = {"schema", "repository", "lane_branch", "evidence_root", "overlay_path",
                "quick_baseline", "full_baseline", "pins", "lane_python", "key_env_file",
                "memory_ceiling_gb", "evaluator_paths"}
    missing = required - set(config)
    if missing or config["schema"] != "enginetailor.inkling2-judge-config.v1":
        raise ValueError(f"judge config invalid or missing {sorted(missing)}")
    for name, expected in config["pins"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"pinned judge input changed: {name}")
    return config


# --------------------------------------------------------------------------- ledger

def _ledger_dir(config: dict) -> Path:
    path = Path(config["evidence_root"]) / "ledger"
    path.mkdir(parents=True, exist_ok=True)
    return path


def append_trial(config: dict, record: dict) -> int:
    """Append one trial to the JSONL and CSV ledgers under one lock; returns its number."""
    ledger = _ledger_dir(config)
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        jsonl = ledger / "trials.jsonl"
        number = sum(1 for _ in jsonl.open()) + 1 if jsonl.exists() else 1
        record = {"trial": number, **record}
        with jsonl.open("a") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        table = ledger / "trials.csv"
        new = not table.exists()
        with table.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if new:
                writer.writeheader()
            writer.writerow(flatten(record))
        write_progress(ledger)
    return number


def flatten(record: dict) -> dict:
    row = {k: record.get(k) for k in CSV_FIELDS if ":" not in k}
    for cell, values in (record.get("cells") or {}).items():
        for metric in ("ttft_s", "tpot_ms", "step_ms", "step_change", "prefill_tok_s", "mtp_accept",
                       "mtp_tok_per_cycle", "request_latency_s"):
            row[f"{cell}:{metric}"] = values.get(metric)
    return row


def read_trials(ledger: Path) -> list[dict]:
    path = ledger / "trials.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def write_progress(ledger: Path) -> None:
    """Best admitted full-tier suite latency so far, derived only from the ledger."""
    best = None
    rows = []
    for trial in read_trials(ledger):
        admitted = trial.get("tier") == "full" and trial.get("verdict") == "ADMITTED"
        if admitted and (best is None or trial["suite_request_latency_s"] < best["suite_request_latency_s"]):
            best = trial
        rows.append({"trial": trial["trial"], "utc": trial["utc"], "round": trial["round"],
                     "tier": trial["tier"], "status": trial["status"], "verdict": trial.get("verdict"),
                     "suite_request_latency_s": trial.get("suite_request_latency_s"),
                     "best_admitted_suite_s": best["suite_request_latency_s"] if best else None,
                     "best_trial": best["trial"] if best else None})
    temporary = ledger / "progress.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["trial"])
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(ledger / "progress.csv")


# --------------------------------------------------------------------------- server

def omlx_servers() -> list[int]:
    out = subprocess.run(["pgrep", "-x", "omlx-server"], capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def port_listeners() -> list[int]:
    out = subprocess.run(["lsof", "-t", "-nP", f"-iTCP:{PORT}", "-sTCP:LISTEN"],
                         capture_output=True, text=True).stdout
    return [int(x) for x in out.split()]


def free_gb() -> float:
    """Free memory in GB: vm_stat on macOS, /proc/meminfo on Linux."""
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", text).group(1))
        free = int(re.search(r"Pages free:\s+(\d+)", text).group(1))
        return round(free * page / 2**30, 2)
    except (OSError, AttributeError, ValueError):
        pass                                     # no vm_stat here: try /proc
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return round(int(line.split()[1]) / 2**20, 2)
    return 0.0


class _RUsageV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(name, ctypes.c_uint64) for name in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
        "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime",
        "child_user_time", "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
        "child_pageins", "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten")]


_LIBPROC = None


def _libproc():
    """Load libproc on first use, not at import time.

    This judge is macOS-only (it drives oMLX and reads vm_stat/sysctl), but
    importing it must stay safe on Linux: CI and CPU-only hosts collect the
    module's test suite there, and /usr/lib/libproc.dylib does not exist.
    """
    global _LIBPROC
    if _LIBPROC is None:
        if sys.platform != "darwin":
            raise OSError(f"libproc is unavailable on this host ({sys.platform}); "
                          "inkling2_judge memory guards only run on macOS")
        try:
            _LIBPROC = ctypes.CDLL(ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib")
        except OSError as error:
            raise OSError(f"libproc could not be loaded on this host ({sys.platform}); "
                          "inkling2_judge memory guards only run on macOS") from error
    return _LIBPROC


def footprint_gb(pid: int) -> float:
    """Physical footprint, the kernel's own accounting (what `footprint` and jetsam use).

    Not RSS: Metal buffers -- the KV cache and prefill reservations -- are not
    in RSS. Measured 2026-11-23 on the reference server during a 100k request:
    RSS 18 GB while phys_footprint was 39 GB, peak 76 GB.
    """
    info = _RUsageV2()
    if _libproc().proc_pid_rusage(int(pid), 2, ctypes.byref(info)) != 0:
        return 0.0
    return round(info.phys_footprint / 2**30, 2)


def swap_used_gb() -> float:
    """Swap in use in GB: sysctl on macOS, /proc/meminfo on Linux."""
    try:
        text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
        match = re.search(r"used = ([0-9.]+)M", text)
        if match:
            return round(float(match.group(1)) / 1024, 2)
        raise ValueError("no 'used =' field in vm.swapusage")
    except (OSError, ValueError):
        pass                                     # no sysctl here: try /proc
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("SwapTotal:", "SwapFree:")):
            key, value, *_ = line.split()
            values[key] = int(value)
    return round((values.get("SwapTotal", 0) - values.get("SwapFree", 0)) / 2**20, 2)


def read_key(env_file: Path) -> str:
    for line in Path(env_file).read_text().splitlines():
        if line.startswith("ENGINETAILOR_INKLING2_API_KEY="):
            return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise ValueError("controller key file has no ENGINETAILOR_INKLING2_API_KEY")


class Server:
    """Exactly one omlx-server, launched from the frozen overlay, watched for RSS."""

    def __init__(self, checkout: Path, config: dict, directory: Path, arm: str | None, key: str):
        self.directory = directory
        self.base = directory / "omlx-base"
        self.base.mkdir(parents=True, exist_ok=True)
        overlay = checkout / config["overlay_path"]
        self.launcher = overlay / "serve_candidate.sh"
        self.log = directory / "server.stdout.log"
        self.max_rss = 0.0
        # Swap already resident before this trial is history, not pressure:
        # macOS does not page it back in eagerly (owner note 2026-11-23T11:42+08).
        # The guard therefore watches swap growth since the trial started.
        self.guard = dict(config.get("memory_guard") or {})
        self.swap_start = swap_used_gb()
        self.stopped = False
        env = dict(os.environ, ENGINETAILOR_INKLING2_API_KEY=key, NO_PROXY="127.0.0.1,localhost",
                   no_proxy="127.0.0.1,localhost")
        env.pop("PYTHONPATH", None)
        if self.launcher.is_file():
            argv = ["bash", str(self.launcher), arm or "ref", str(self.base)]
        else:
            # A candidate without its own launcher runs the stock app with the
            # overlay first on the path (a shadowed module or nothing).
            env["PYTHONPATH"] = f"{overlay}:{APP_RESOURCES}" if overlay.is_dir() else APP_RESOURCES
            argv = [OMLX_CLI, "serve", "--model-dir", config.get("model_dir", str(Path.home() / "ApxInf-Model")),
                    "--host", "127.0.0.1", "--port", str(PORT), "--headless", "--no-cache",
                    "--base-path", str(self.base), "--api-key", key]
        self.argv_redacted = [("<redacted>" if a == key else a) for a in argv]
        self.process = subprocess.Popen(argv, cwd=checkout, env=env, stdout=self.log.open("w"),
                                        stderr=subprocess.STDOUT, start_new_session=True)

    def server_pid(self) -> int | None:
        """The omlx-server under our process group (the launcher may exec or fork)."""
        for pid in omlx_servers():
            try:
                if os.getpgid(pid) == self.process.pid:
                    return pid
            except ProcessLookupError:
                continue
        return None

    def wait_ready(self, key: str, timeout: float = 300.0) -> int:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"server exited during start with {self.process.returncode}")
            try:
                request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/models",
                                                 headers={"Authorization": f"Bearer {key}"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(request, timeout=3):
                    pid = self.server_pid()
                    if pid is None or port_listeners() != [pid]:
                        raise Refused(f"port {PORT} answered by {port_listeners()}, not our server {pid}")
                    return pid
            except Refused:
                raise
            except OSError:
                time.sleep(1)
        raise RuntimeError("server did not answer /v1/models in time")

    def readback(self, key: str) -> dict:
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}/admin/api/models",
                                         headers={"Authorization": f"Bearer {key}"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=10) as response:
                return json.loads(response.read())
        except OSError as exc:
            return {"error": type(exc).__name__}

    def check_memory(self, ceiling_gb: float) -> None:
        """Abort before the box does: per-process footprint, plus machine-wide free memory and swap.

        Swapping means swap *growth during this trial* (default > 0.5 GB), not swap
        occupancy left over from earlier work. The absolute swap ceiling still applies.
        """
        min_free_gb = float(self.guard.get("min_free_gb", 3.0))
        max_swap_gb = float(self.guard.get("max_swap_gb", 4.0))
        max_growth_gb = float(self.guard.get("max_swap_growth_gb", 0.5))
        pid = self.server_pid()
        if pid is not None:
            used = footprint_gb(pid)
            self.max_rss = max(self.max_rss, used)
            if used > ceiling_gb:
                raise MemoryError(f"omlx-server footprint {used} GB exceeded the {ceiling_gb} GB ceiling")
        free, swap = free_gb(), swap_used_gb()
        growth = round(swap - self.swap_start, 2)
        self.min_free = min(getattr(self, "min_free", free), free)
        self.max_swap = max(getattr(self, "max_swap", 0.0), swap)
        self.max_swap_growth = max(getattr(self, "max_swap_growth", 0.0), growth)
        if swap > max_swap_gb:
            raise MemoryError(f"machine swap {swap} GB exceeded {max_swap_gb} GB")
        if free < min_free_gb and growth > max_growth_gb:
            raise MemoryError(f"machine free memory {free} GB below {min_free_gb} GB while swapping "
                              f"(swap +{growth} GB since trial start)")

    def stop(self) -> None:
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            for _ in range(60):
                if self.process.poll() is not None and self.server_pid() is None:
                    break
                time.sleep(0.5)
            else:
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                self.process.wait(timeout=10)


def _scorer_running(group: int) -> bool:
    """True once the gate's teacher-forced reference scorer runs in the evaluator's process group."""
    out = subprocess.run(["ps", "-axo", "pgid=,command="], capture_output=True, text=True).stdout
    for line in out.splitlines():
        fields = line.split(None, 1)
        if len(fields) == 2 and fields[0] == str(group) and "reference_scorer.py" in fields[1]:
            return True
    return False


def run_evaluator(argv: list[str], *, cwd: Path, env: dict, log: Path, server: Server,
                  ceiling_gb: float, timeout_s: float, stop_server_for_scorer: bool = False) -> int:
    """Run one unchanged lane evaluator, watching the server's RSS while it runs.

    With ``stop_server_for_scorer`` the server is stopped as soon as the gate starts
    ``reference_scorer.py``. gate.py makes no server call after ``teacher_forced`` begins
    (``execute``: ``run_suite`` then ``teacher_forced`` then prints only). The 49 GB BF16 reference
    then has the machine to itself instead of swapping beside the oMLX server (trials 2, 4, 6).
    """
    with log.open("w") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        deadline = time.time() + timeout_s
        try:
            while process.poll() is None:
                if stop_server_for_scorer and not server.stopped and _scorer_running(process.pid):
                    server.stop()
                    server.stopped = True
                server.check_memory(ceiling_gb)
                if time.time() > deadline:
                    raise TimeoutError(f"{argv[2]} exceeded {timeout_s:.0f} s")
                time.sleep(2)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
    return process.returncode


def verdict_line(log: Path, pattern: str) -> str | None:
    for line in reversed(log.read_text(errors="replace").splitlines()):
        if re.match(pattern, line):
            return line.strip()
    return None


# --------------------------------------------------------------------------- trial

def freeze(config: dict, candidate: str, round_id: str) -> tuple[Path, Path]:
    if not ROUND_RE.fullmatch(round_id):
        raise ValueError("invalid round identifier")
    resolved = git(config["repository"], "rev-parse", "--verify", candidate + "^{commit}")
    if not COMMIT_RE.fullmatch(resolved):
        raise ValueError("candidate must resolve to one commit")
    # The candidate must share history with the lane (a task branch forks from
    # some lane commit). It need not contain the newest lane commit: tasks are
    # dispatched while the lane advances. What makes the measurement trusted is
    # that the evaluators it runs are byte-identical to the lane's (checked in
    # submit), not which lane commit it forked from.
    lane = git(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
    if subprocess.run(["git", "-C", config["repository"], "merge-base", lane, resolved],
                      capture_output=True).returncode:
        raise ValueError("candidate shares no history with the lane")
    directory = Path(config["evidence_root"]).resolve() / "trials" / round_id
    directory.mkdir(parents=True, exist_ok=False)
    checkout = directory / "checkout"
    subprocess.run(["git", "-C", config["repository"], "worktree", "add", "--detach", str(checkout), resolved],
                   check=True, capture_output=True)
    return directory, checkout


def step_ms(record: dict) -> float | None:
    """Wall time of one model forward during decode: the quantity a code change moves.

    oMLX's greedy MTP decode is not run-to-run deterministic (repeats of one
    prompt diverge after a few hundred characters), so repeats generate
    different text with different draft acceptance. TPOT mixes that content
    effect with forward cost; this divides generation time by the forwards
    actually run: MTP cycles plus standard steps taken while MTP was parked.
    """
    m, usage = record.get("mtp"), record.get("usage") or {}
    generation = usage.get("generation_duration")
    if not m or not generation:
        return None
    forwards = m["cycles"] + (record["out_tokens"] - m["mtp_tokens"])
    return generation * 1e3 / forwards if forwards > 0 else None


def _median(values):
    values = sorted(v for v in values if v is not None)
    return values[len(values) // 2] if values else None


def summarize_e2e(path: Path, baseline_path: Path | None = None) -> dict:
    data = json.loads(path.read_text())
    steps = {}
    for record in data.get("records", []):
        steps.setdefault(f"{record['prompt']}/o{record['out_tokens']}", []).append(step_ms(record))
    base_steps = {}
    if baseline_path is not None:
        for record in json.loads(Path(baseline_path).read_text()).get("records", []):
            base_steps.setdefault(f"{record['prompt']}/o{record['out_tokens']}", []).append(step_ms(record))
    cells = {}
    for cell, values in data.get("summary", {}).items():
        cells[cell] = {"ttft_s": values.get("ttft_s"), "tpot_ms": values.get("tpot_ms"),
                       "prefill_tok_s": values.get("prefill_tok_s"),
                       "mtp_accept": values.get("mtp_accept_rate"),
                       "request_latency_s": values.get("request_latency_s"),
                       "mtp_tok_per_cycle": values.get("mtp_tok_per_cycle"),
                       "step_ms": _median(steps.get(cell, [])),
                       "step_ms_samples": [round(v, 3) for v in steps.get(cell, []) if v is not None],
                       "garbled": values.get("garbled"),
                       "tpot_ms_samples": values.get("tpot_ms_samples")}
        base = _median(base_steps.get(cell, []))
        cells[cell]["baseline_step_ms"] = base
        cells[cell]["step_change"] = (cells[cell]["step_ms"] / base - 1.0
                                      if cells[cell]["step_ms"] and base else None)
    comparison = data.get("comparison") or {}
    suite = comparison.get("suite_request_latency_s") or {}
    return {"cells": cells, "suite_request_latency_s": suite.get("candidate", data.get("suite_request_latency_s")),
            "baseline_suite_s": suite.get("baseline"), "suite_change": suite.get("change"),
            "cell_changes": comparison.get("cells"),
            "garbled": sum(v.get("garbled") or 0 for v in cells.values())}


def decide(tier: str, record: dict, noise: dict) -> tuple[str, str]:
    """Admission rule.

    Owner decision 2026-11-23 (chat): acceptance is semantic correctness. The prompts are real,
    logically structured text; an output that is logical and completes normally is acceptable.
    Gating: 0 garbled (e2e garble check), SEMANTIC PASS (needle retrieval at 1k/10k/100k with
    no-needle and local-only controls), the suite gate and the per-cell TTFT guard. The
    teacher-forced gate and its negative control still run when memory allows and are recorded
    in the ledger (``gate``/``control``), but they no longer decide admission.
    """
    if record["status"] != "measured":
        return "NO_RESULT", record.get("reason") or record["status"]
    if record["garbled"]:
        return "REJECTED", f"{record['garbled']} garbled requests"
    if tier == "fast":
        return "SCREENED", "fast tier is screening evidence only"
    if record["semantic"] != "PASS":
        return "REJECTED", f"semantic={record['semantic']} (gate={record['gate']} control={record['control']}, recorded)"
    # Per-cell guard on TTFT only (prefill is deterministic, ~1% A/A); decode is content-noisy.
    for cell, changes in (record.get("cell_changes") or {}).items():
        ttft = changes.get("ttft_s")
        if ttft is not None and ttft > noise["ttft"]:
            return "REJECTED", f"{cell} TTFT regressed {ttft:+.1%} > {noise['ttft']:.0%}"
    change = record.get("suite_change")
    if change is None or change > -noise["suite"]:
        return "NOT_SIGNIFICANT", f"suite change {change if change is None else f'{change:+.2%}'} within noise"
    return "ADMITTED", f"suite {change:+.2%}; semantic PASS (gate={record['gate']} control={record['control']}, recorded)"

def _server_stats(record: dict, server: "Server", prefix: str) -> None:
    """Memory covariates of one server lifetime; the e2e server keeps the unprefixed keys."""
    record[prefix + "max_rss_gb"] = server.max_rss  # phys_footprint, see footprint_gb
    record[prefix + "min_free_gb"] = getattr(server, "min_free", None)
    record[prefix + "max_swap_gb"] = getattr(server, "max_swap", None)
    record[prefix + "swap_start_gb"] = getattr(server, "swap_start", None)
    record[prefix + "max_swap_growth_gb"] = getattr(server, "max_swap_growth", None)


def submit(config: dict, candidate: str, tier: str, round_id: str, arm: str | None) -> dict:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    spec = TIERS[tier]
    started = time.time()
    record = {"schema": SCHEMA, "utc": now(), "round": round_id, "tier": tier, "arm": arm,
              "candidate_commit": None, "overlay_sha256": None, "status": "refused", "verdict": None,
              "reason": None, "baseline_sha256": digest(Path(config[spec["baseline"]])),
              "evaluators_sha256": None, "cells": {}, "gate": None, "control": None,
              "semantic": None, "garbled": None, "max_rss_gb": None,
              "free_gb_before": free_gb(), "omlx_servers_before": len(omlx_servers())}
    server = None
    correctness = False
    directory = None
    try:
        directory, checkout = freeze(config, candidate, round_id)
        record["candidate_commit"] = git(checkout, "rev-parse", "HEAD")
        overlay = checkout / config["overlay_path"]
        record["overlay_sha256"] = tree_digest(overlay) if overlay.is_dir() else None
        evaluators = {p: digest(checkout / p) for p in config["evaluator_paths"]}
        lane = git(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
        for path, value in evaluators.items():
            if value != hashlib.sha256(subprocess.check_output(
                    ["git", "-C", config["repository"], "show", f"{lane}:{path}"])).hexdigest():
                raise Refused(f"candidate changed a trusted evaluator: {path}")
        record["evaluators_sha256"] = hashlib.sha256(json.dumps(evaluators, sort_keys=True).encode()).hexdigest()

        lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
        with acquired_locks([lock]):
            if omlx_servers() or port_listeners():
                raise Refused(f"device not clean: omlx-server {omlx_servers()}, port {PORT} {port_listeners()}")
            record["free_gb_before"] = free_gb()
            key = read_key(Path(config["key_env_file"]))
            server = Server(checkout, config, directory, arm, key)
            pid = server.wait_ready(key)
            record["server_pid"] = pid
            record["server_argv"] = server.argv_redacted
            (directory / "settings-readback.json").write_text(json.dumps(server.readback(key), indent=1))
            record["status"] = "running"
            env = dict(os.environ, ENGINETAILOR_INKLING2_API_KEY=key, ENGINETAILOR_INKLING2_PORT=str(PORT),
                       NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
            env.pop("PYTHONPATH", None)
            python = config["lane_python"]
            ceiling = float(config["memory_ceiling_gb"])
            e2e_out = directory / "e2e.json"
            e2e_argv = [python, "-m", "enginetailor.models.inkling2.e2e", "--tier", spec["e2e_tier"],
                        "--repeats", str(spec["repeats"]), "--label", f"{round_id}:{arm or 'ref'}",
                        "--server-log", str(server.base / "logs" / "server.log"),
                        "--baseline", config[spec["baseline"]], "--out", str(e2e_out)]
            code = run_evaluator(e2e_argv, cwd=checkout, env=env, log=directory / "e2e.log", server=server,
                                 ceiling_gb=ceiling, timeout_s=3 * 3600)
            if code != 0 or not e2e_out.is_file():
                raise RuntimeError(f"e2e exited {code}")
            record.update(summarize_e2e(e2e_out, Path(config[spec["baseline"]])))
            if spec["gate"]:
                # Correctness runs on a fresh server of the same commit and arm. After the
                # e100k cells the e2e server can hold 40-70 GB of pooled Metal buffers, and the
                # gate's teacher-forced scorer loads the 49 GB BF16 reference beside it; on a
                # 96 GB box that pair swaps (ledger trials 2 and 4 aborted exactly there).
                # Latency is final at this point, so the swap-growth validity term does not
                # apply; the footprint ceiling and an absolute swap ceiling still protect the box.
                server.stop()
                _server_stats(record, server, "")
                server = None
                guard = dict(config.get("memory_guard") or {})
                correctness = True
                for name, argv, pattern in (
                        ("semantic", [python, "-m", "enginetailor.models.inkling2.semantic",
                                      "--out", str(directory / "semantic.json")], r"^SEMANTIC (PASS|FAIL)"),
                        ("gate", [python, "-m", "enginetailor.models.inkling2.gate"], r"^GATE (PASS|FAIL)"),
                        ("control", [python, "-m", "enginetailor.models.inkling2.gate", "--negative-control"],
                         r"^CONTROL (PASS|FAIL)")):
                    # A fresh server of the same commit and arm for each evaluator: gate and control
                    # stop theirs while the reference scorer runs. Latency is final here, so the
                    # swap-growth validity term does not apply; footprint and absolute swap still do.
                    server = Server(checkout, config, directory / "correctness" / name, arm, key)
                    server.guard = {"max_swap_gb": float(guard.get("correctness_max_swap_gb", 12.0)),
                                    "max_swap_growth_gb": float("inf"),
                                    "min_free_gb": float(guard.get("min_free_gb", 3.0))}
                    record[f"{name}_server_pid"] = server.wait_ready(key)
                    log = directory / f"{name}.log"
                    try:
                        run_evaluator(argv, cwd=checkout, env=env, log=log, server=server, ceiling_gb=ceiling,
                                      timeout_s=3600, stop_server_for_scorer=(name != "semantic"))
                        line = verdict_line(log, pattern)
                        record[name] = line.split()[1].rstrip(":") if line else "NO_VERDICT"
                        record[f"{name}_line"] = line
                    except (MemoryError, TimeoutError) as exc:
                        if name == "semantic":
                            raise
                        # Recorded-only evaluators (owner 2026-11-23): their abort does not void the trial.
                        record[name] = "ABORTED"
                        record[f"{name}_line"] = f"{type(exc).__name__}: {exc}"
                    server.stop()
                    _server_stats(record, server, f"{name}_")
                    server = None
            record["status"] = "measured"
    except Refused as exc:
        record["status"], record["reason"] = "refused", str(exc)
    except MemoryError as exc:
        record["status"], record["reason"] = "memory_abort", str(exc)
    except TimeoutError as exc:
        record["status"], record["reason"] = "timeout", str(exc)
    except BaseException as exc:  # noqa: BLE001 -- every outcome is a ledger row
        record["status"], record["reason"] = "error", f"{type(exc).__name__}: {exc}"[:500]
    finally:
        if server is not None:
            server.stop()
            _server_stats(record, server, "correctness_" if correctness else "")  # aborted mid-phase
            record["servers_after_stop"] = len(omlx_servers())
            record["port_after_stop"] = port_listeners()
        record["wall_s"] = round(time.time() - started, 1)
        noise = config.get("noise", {"ttft": 0.02, "suite": 0.03})
        record["verdict"], decision = decide(tier, record, noise)
        record["reason"] = record["reason"] or decision
        record["evidence"] = str(directory) if directory else None
        record["trial"] = append_trial(config, record)
        if directory is not None:
            (directory / "receipt.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def best(config: dict) -> dict | None:
    admitted = [t for t in read_trials(_ledger_dir(config))
                if t.get("tier") == "full" and t.get("verdict") == "ADMITTED"]
    return min(admitted, key=lambda t: t["suite_request_latency_s"]) if admitted else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--candidate", required=True)
    s.add_argument("--tier", choices=sorted(TIERS), required=True)
    s.add_argument("--round", required=True)
    s.add_argument("--arm", help="settings arm for an overlay launcher (default ref)")
    sub.add_parser("best")
    sub.add_parser("ledger")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.action == "submit":
        record = submit(config, args.candidate, args.tier, args.round, args.arm)
        summary = {k: record.get(k) for k in ("trial", "round", "tier", "arm", "status", "verdict", "reason",
                                              "suite_request_latency_s", "suite_change", "gate", "control",
                                              "semantic", "garbled", "evidence")}
        print(json.dumps(summary, indent=1))
        return 0 if record["status"] == "measured" else 1
    if args.action == "best":
        print(json.dumps(best(config), indent=1))
        return 0
    path = _ledger_dir(config) / "trials.csv"
    print(path.read_text() if path.exists() else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
