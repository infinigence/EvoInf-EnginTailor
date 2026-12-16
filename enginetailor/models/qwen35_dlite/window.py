"""Host-window guard for the Qwen3.5-4B + DLite driver: preflight, heartbeat, hard abort.

This is campaign tooling, not an admission authority. It never acquires a Metal
lock: the window script holds both locks in one outer
``orchestrate/lock_run.py`` and every child inherits them. The guard only
observes the child and the host and stops a run that crosses a declared limit.

A run is void when the child's resident set exceeds the phase cap, swap used or
swap growth passes the runaway bound, free disk falls below the hard floor, the
OS reports thermal pressure, or the child makes no CPU progress for three
heartbeats (90 s at the default 30 s cadence). The timeout path samples the
child stack (macOS ``sample``), sends SIGTERM to the whole process group, then
SIGKILL after a 10 s grace, and records whether the group is gone. On TERM/INT
the guard forwards SIGTERM to the child group before it exits.

Run one measured command per guard process so ``ru_maxrss`` names that child
exactly:

    python -m enginetailor.models.qwen35_dlite.window --preflight
    python -m enginetailor.models.qwen35_dlite.window --run --label visit --timeout 900 -- <cmd>

The module is stdlib-only and imports no MLX, so it can be unit-tested and can
run from any interpreter.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import resource
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

# Owner rule 2026-11-08 (issue #326 §2.1): a window starts with less than 3 GB
# of swap used. The per-block contamination rule is separate (rank_stats).
PREFLIGHT_SWAP_USED_MB = 3000.0
PREFLIGHT_DISK_GB = 15.0
HARD_DISK_MIN_GB = 8.0
MAX_LOAD_1M = 4.0
THERMAL_ABORT = 2

DEFAULT_RSS_CAP_MB = 10 * 1024.0
DEFAULT_SWAP_USED_CAP_MB = 4096.0
DEFAULT_SWAP_GROWTH_CAP_MB = 512.0
DEFAULT_HEARTBEAT_S = 30.0
DEFAULT_STALL_HEARTBEATS = 3
TERMINATE_GRACE_S = 10.0

HEARTBEAT_FIELDS = ("ts", "stage", "label", "phase", "block", "visit", "arm", "parent_pid",
                    "child_pid", "child_cputime_s", "child_cpu_delta_s", "rss_mb", "swap_used_mb",
                    "swapouts", "disk_free_gb", "elapsed_s")

_ACTIVE = {"pgid": None, "interrupted": None}


def _iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _run(argv, timeout=15):
    """Return stdout when the command succeeds, otherwise None. Never raises."""
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _sysctl_tool():
    return "/usr/sbin/sysctl" if Path("/usr/sbin/sysctl").exists() else "sysctl"


def swap_used_mb(run=_run):
    """vm.swapusage 'used' in MB, or None when the host does not report it."""
    out = run([_sysctl_tool(), "-n", "vm.swapusage"])
    if not out:
        return None
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
    if not match:
        return None
    return float(match.group(1)) * (1024.0 if match.group(2) == "G" else 1.0)


def swapouts(run=_run):
    """Cumulative vm_stat Swapouts pages, or None."""
    out = run(["/usr/bin/vm_stat"])
    if not out:
        return None
    match = re.search(r"Swapouts:\s+(\d+)", out)
    return int(match.group(1)) if match else None


def disk_free_gb(path, run=_run):
    """Free space in GiB on the filesystem holding ``path``, or None."""
    out = run(["df", "-k", str(path)])
    if not out:
        return None
    lines = [line for line in out.splitlines() if line.strip()]
    if len(lines) < 2:
        return None
    try:
        return int(lines[-1].split()[3]) / (1024.0 * 1024.0)
    except (ValueError, IndexError):
        return None


def thermal_pressure(run=_run):
    """notifyutil thermal pressure level (0 nominal); None off macOS."""
    out = run(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"])
    if not out:
        return None
    match = re.search(r"(\d+)\s*$", out)
    return int(match.group(1)) if match else None


def load1():
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        return None


def physical_mb(run=_run):
    out = run([_sysctl_tool(), "-n", "hw.memsize"])
    if out and out.strip().isdigit():
        return int(out.strip()) / (1024.0 * 1024.0)
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (ValueError, OSError, AttributeError):
        return None


def host_facts(run=_run):
    """One JSON-able host snapshot. Missing probes stay None, never invented."""
    return {"checked_at": _iso(), "physical_mb": physical_mb(run), "swap_used_mb": swap_used_mb(run),
            "swapouts": swapouts(run), "thermal": thermal_pressure(run), "load1": load1(),
            "python": sys.version.split()[0], "platform": sys.platform}


def preflight(disk_path=".", *, disk_gb=PREFLIGHT_DISK_GB, swap_mb=PREFLIGHT_SWAP_USED_MB,
              max_load=MAX_LOAD_1M, run=_run, load=None):
    """Fail-closed host checks before a window starts. Never loads a model."""
    facts = host_facts(run)
    if load is not None:
        facts["load1"] = load
    disk = disk_free_gb(disk_path, run)
    failures = []
    if facts["swap_used_mb"] is not None and facts["swap_used_mb"] > swap_mb:
        failures.append(f"swap used {facts['swap_used_mb']:.0f} MB > {swap_mb:.0f} MB")
    if disk is not None and disk < disk_gb:
        failures.append(f"free disk {disk:.1f} GiB < {disk_gb:.1f} GiB")
    if facts["thermal"] is not None and facts["thermal"] > 0:
        failures.append(f"thermal pressure {facts['thermal']} > 0")
    if facts["load1"] is not None and facts["load1"] >= max_load:
        failures.append(f"1-min load {facts['load1']:.2f} >= {max_load:.1f}")
    return {"ok": not failures, "failures": failures, "facts": facts, "disk_free_gb": disk,
            "thresholds": {"swap_used_mb": swap_mb, "disk_gb": disk_gb, "max_load": max_load,
                           "thermal": 0}}


@dataclass(frozen=True)
class Limits:
    """Runaway bounds. Block-level contamination stays in rank_stats."""
    timeout_s: float
    rss_cap_mb: float | None = DEFAULT_RSS_CAP_MB
    swap_used_cap_mb: float | None = DEFAULT_SWAP_USED_CAP_MB
    swap_growth_cap_mb: float | None = DEFAULT_SWAP_GROWTH_CAP_MB
    disk_min_gb: float | None = HARD_DISK_MIN_GB
    thermal_abort: int | None = THERMAL_ABORT
    heartbeat_s: float = DEFAULT_HEARTBEAT_S
    stall_heartbeats: int = DEFAULT_STALL_HEARTBEATS


def check_limits(sample, limits, start_swap_used_mb=None):
    """Breaches for one heartbeat sample. Pure; returns [{'code', 'message'}]."""
    breaches = []

    def over(key, cap, code):
        value = sample.get(key)
        if cap is not None and value is not None and value > cap:
            breaches.append({"code": code, "message": f"{key} {value:.1f} > {cap:.1f}"})

    over("rss_mb", limits.rss_cap_mb, "rss")
    over("swap_used_mb", limits.swap_used_cap_mb, "swap_used")
    if (limits.swap_growth_cap_mb is not None and start_swap_used_mb is not None
            and sample.get("swap_used_mb") is not None):
        growth = sample["swap_used_mb"] - start_swap_used_mb
        if growth > limits.swap_growth_cap_mb:
            breaches.append({"code": "swap_growth",
                             "message": f"swap growth {growth:.1f} MB > {limits.swap_growth_cap_mb:.1f} MB"})
    if (limits.disk_min_gb is not None and sample.get("disk_free_gb") is not None
            and sample["disk_free_gb"] < limits.disk_min_gb):
        breaches.append({"code": "disk",
                         "message": f"free disk {sample['disk_free_gb']:.1f} GiB < {limits.disk_min_gb:.1f} GiB"})
    if (limits.thermal_abort is not None and sample.get("thermal") is not None
            and sample["thermal"] >= limits.thermal_abort):
        breaches.append({"code": "thermal",
                         "message": f"thermal pressure {sample['thermal']} >= {limits.thermal_abort}"})
    return breaches


def parse_cputime(text):
    """macOS/Linux ps cputime ('0:01.23', '01:02.34', '1:02:03', '2-01:02:03') -> seconds."""
    if not text:
        return None
    text = text.strip()
    days = 0
    if "-" in text:
        day, text = text.split("-", 1)
        days = int(day)
    parts = text.split(":")
    try:
        numbers = [float(part) for part in parts]
    except ValueError:
        return None
    seconds = 0.0
    for number in numbers:
        seconds = seconds * 60.0 + number
    return days * 86400.0 + seconds


def _ps_field(pid, field, run=_run):
    out = run(["ps", "-o", f"{field}=", "-p", str(pid)])
    return out.strip() if out and out.strip() else None


def sample_child(pid, disk_path, run=_run):
    """One heartbeat sample of a live child. Missing probes stay None."""
    rss_kb = _ps_field(pid, "rss", run)
    cputime = _ps_field(pid, "cputime", run)
    return {"child_cputime_s": parse_cputime(cputime),
            "rss_mb": int(rss_kb) / 1024.0 if rss_kb and rss_kb.isdigit() else None,
            "swap_used_mb": swap_used_mb(run), "swapouts": swapouts(run),
            "disk_free_gb": disk_free_gb(disk_path, run), "thermal": thermal_pressure(run)}


def _group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _terminate_group(pgid, proc, grace_s=TERMINATE_GRACE_S):
    """SIGTERM the group, wait, then SIGKILL. Reaps the direct child."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + grace_s
        while time.monotonic() < deadline:
            if proc.poll() is not None and not _group_alive(pgid):
                break
            time.sleep(0.05)
        if not _group_alive(pgid):
            break
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def _sample_stack(pid, path):
    """Best-effort macOS stack sample before a kill; returns the path when written."""
    if sys.platform != "darwin" or not Path("/usr/bin/sample").exists():
        return None
    if not _group_alive(pid):
        return None
    try:
        subprocess.run(["/usr/bin/sample", str(pid), "3", "-file", str(path)],
                       capture_output=True, text=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return str(path) if Path(path).exists() else None


def _handle_stop(signum, _frame):
    """Forward TERM/INT to the measured group; the main loop records the abort."""
    _ACTIVE["interrupted"] = signum
    pgid = _ACTIVE["pgid"]
    if pgid:
        try:
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            pass


def run_guarded(command, *, cwd, env, label, log_dir, limits, phase="run", extra=None, run=_run):
    """Run one child in a fresh process group with a heartbeat and hard limits.

    Returns a receipt. The caller holds the Metal locks; this function does not.
    """
    command = [str(part) for part in command]
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = log_dir / f"{label}.stdout.log"
    stderr_path = log_dir / f"{label}.stderr.log"
    heartbeat_path = log_dir / f"{label}.heartbeat.jsonl"
    stack_path = log_dir / f"{label}.stack.txt"
    extra = dict(extra or {})
    _ACTIVE["interrupted"] = None
    start_swap = swap_used_mb(run)
    started = time.monotonic()
    samples = []
    aborted = None
    timed_out = False
    with stdout_path.open("w") as stdout, stderr_path.open("w") as stderr:
        proc = subprocess.Popen(command, cwd=str(cwd), env=env, stdout=stdout, stderr=stderr,
                                start_new_session=True)
        pgid = proc.pid
        _ACTIVE["pgid"] = pgid
        last_cpu = None
        zero_streak = 0
        while True:
            try:
                proc.wait(timeout=limits.heartbeat_s)
                break
            except subprocess.TimeoutExpired:
                pass
            elapsed = time.monotonic() - started
            sample = sample_child(pgid, cwd, run)
            delta = None
            if sample["child_cputime_s"] is not None:
                if last_cpu is not None:
                    delta = max(0.0, sample["child_cputime_s"] - last_cpu)
                last_cpu = sample["child_cputime_s"]
            if delta is not None:
                zero_streak = zero_streak + 1 if delta <= 0.0 else 0
            entry = {"ts": _iso(), "label": label, "phase": phase, "parent_pid": os.getpid(),
                     "child_pid": pgid, "child_cpu_delta_s": delta, "elapsed_s": round(elapsed, 3),
                     **sample, **extra}
            samples.append(entry)
            with heartbeat_path.open("a") as journal:
                journal.write(json.dumps(entry) + "\n")
            if _ACTIVE["interrupted"] is not None:
                aborted = f"guard interrupted by signal {_ACTIVE['interrupted']}"
                break
            if elapsed > limits.timeout_s:
                timed_out = True
                aborted = f"timeout after {limits.timeout_s:g} s"
                break
            breaches = check_limits(sample, limits, start_swap)
            if (phase not in ("load", "compile") and limits.stall_heartbeats > 0
                    and zero_streak >= limits.stall_heartbeats):
                breaches.append({"code": "stalled",
                                 "message": f"child CPU delta 0 for {zero_streak} heartbeats"})
            if breaches:
                aborted = "; ".join(item["message"] for item in breaches)
                break
        if aborted is None and _ACTIVE["interrupted"] is not None:
            aborted = f"guard interrupted by signal {_ACTIVE['interrupted']}"
        stack = None
        if aborted is not None:
            stack = _sample_stack(pgid, stack_path)
            _terminate_group(pgid, proc, grace_s=TERMINATE_GRACE_S)
        else:
            proc.wait()
            if _group_alive(pgid):
                _terminate_group(pgid, proc, grace_s=TERMINATE_GRACE_S)
        returncode = proc.returncode
        _ACTIVE["pgid"] = None
    stderr_text = stderr_path.read_text(errors="replace")
    elapsed = time.monotonic() - started
    usage = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    ru_maxrss_bytes = usage if sys.platform == "darwin" else usage * 1024
    rss_values = [sample["rss_mb"] for sample in samples if sample["rss_mb"] is not None]
    swap_values = [sample["swap_used_mb"] for sample in samples if sample["swap_used_mb"] is not None]
    disk_values = [sample["disk_free_gb"] for sample in samples if sample["disk_free_gb"] is not None]
    thermal_values = [sample["thermal"] for sample in samples if sample["thermal"] is not None]
    receipt = {"schema": "enginetailor.qwen35_dlite.window.v1", "label": label, "phase": phase,
               "argv": command, "cwd": str(cwd), "parent_pid": os.getpid(), "child_pid": pgid,
               "returncode": returncode, "timed_out": timed_out, "aborted_reason": aborted,
               "started_at": _iso(), "elapsed_s": round(elapsed, 3), "heartbeats": len(samples),
               "max_sample_rss_mb": max(rss_values) if rss_values else None,
               "ru_maxrss_bytes": ru_maxrss_bytes,
               "ru_maxrss_mb": ru_maxrss_bytes / (1024.0 * 1024.0),
               "max_swap_used_mb": max(swap_values) if swap_values else None,
               "swap_growth_mb": (max(swap_values) - start_swap) if (swap_values and start_swap is not None) else None,
               "min_disk_free_gb": min(disk_values) if disk_values else None,
               "thermal_max": max(thermal_values) if thermal_values else None,
               "start_swap_used_mb": start_swap, "group_gone": not _group_alive(pgid),
               "interrupted": _ACTIVE["interrupted"],
               "stdout": str(stdout_path), "stderr": str(stderr_path),
               "heartbeat_log": str(heartbeat_path), "stack": stack, "limits": asdict(limits)}
    if stderr_text and returncode not in (0, None) and not aborted:
        receipt["stderr_tail"] = stderr_text[-800:]
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--preflight", action="store_true", help="print host facts and pass/fail; no child")
    parser.add_argument("--run", action="store_true", help="run the command after '--' under the guard")
    parser.add_argument("--disk-path", default=".")
    parser.add_argument("--label", default="run")
    parser.add_argument("--phase", default="run")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--heartbeat", type=float, default=DEFAULT_HEARTBEAT_S)
    parser.add_argument("--rss-cap-mb", type=float, default=DEFAULT_RSS_CAP_MB)
    parser.add_argument("--swap-used-cap-mb", type=float, default=DEFAULT_SWAP_USED_CAP_MB)
    parser.add_argument("--swap-growth-cap-mb", type=float, default=DEFAULT_SWAP_GROWTH_CAP_MB)
    parser.add_argument("--disk-min-gb", type=float, default=HARD_DISK_MIN_GB)
    parser.add_argument("--stall-heartbeats", type=int, default=DEFAULT_STALL_HEARTBEATS)
    parser.add_argument("--log-dir", default=".")
    parser.add_argument("--stage")
    parser.add_argument("--block", type=int)
    parser.add_argument("--visit", type=int)
    parser.add_argument("--arm")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.preflight:
        result = preflight(args.disk_path)
        print(json.dumps(result, indent=1, sort_keys=True))
        return 0 if result["ok"] else 2
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.run or not command:
        parser.error("use --preflight, or --run -- <command>")
    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, _handle_stop)
    limits = Limits(timeout_s=args.timeout, rss_cap_mb=args.rss_cap_mb,
                    swap_used_cap_mb=args.swap_used_cap_mb,
                    swap_growth_cap_mb=args.swap_growth_cap_mb, disk_min_gb=args.disk_min_gb,
                    heartbeat_s=args.heartbeat, stall_heartbeats=args.stall_heartbeats)
    extra = {"stage": args.stage or args.label}
    for key in ("block", "visit", "arm"):
        value = getattr(args, key)
        if value is not None:
            extra[key] = value
    receipt = run_guarded(command, cwd=os.getcwd(), env=os.environ.copy(), label=args.label,
                          log_dir=args.log_dir, limits=limits, phase=args.phase, extra=extra)
    print(json.dumps(receipt, indent=1, sort_keys=True))
    return 0 if (receipt["returncode"] == 0 and receipt["aborted_reason"] is None) else 2


if __name__ == "__main__":
    raise SystemExit(main())
