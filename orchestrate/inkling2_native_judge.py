"""Trusted judge for the in-tree Inkling-2 engine (no oMLX).

Same separation of testing from optimization as ``inkling2_judge`` (the oMLX
judge), same ledger format, same tiers, same admission rule -- only the
measured process changes: instead of launching an ``omlx-server`` and talking
HTTP, the judge runs the candidate's own in-process engine from its frozen
checkout.

Per trial, under the shared accelerator lock and with no ``omlx-server``
running:

1. freeze the candidate commit into a detached worktree; refuse it if any
   trusted evaluator differs from the lane (``evaluator_paths``);
2. **E2E**: ``enginetailor.models.inkling2.native_e2e`` on the tier's cells
   and repeats against the tier's stored baseline (the clean oMLX MTP-off
   baseline for this stage);
3. on ``full`` only, correctness, each in its own process so the engine and
   the 49 GB BF16 reference never share memory:
   * ``native_gate generate`` (engine) then ``native_gate judge`` and
     ``judge --negative-control`` (reference scorer): recorded as ``gate`` /
     ``control``;
   * ``native_semantic`` (engine): ``semantic``, which gates admission;
4. append one row to the ledger whatever the outcome.

Every child process is watched: physical footprint (Metal buffers included)
against ``memory_ceiling_gb``, machine-wide free memory and swap growth.

Arms run one after another, and each arm's swap guard measures growth from the
moment that arm starts. Before every arm after the first, the judge therefore
waits (``settle``) until wired and compressed memory are back near the level
recorded when the trial took the lock and swap has stopped growing. Without the
wait, an arm that starts while its SIGKILLed predecessor's ~60 GB is still being
reclaimed inherits that swap growth and aborts (trials 37 and 39). The wait is
sequencing only: it never sets a verdict, and an unsettled timeout proceeds
exactly as before and is recorded in the row.

    python3 orchestrate/inkling2_native_judge.py --config <native-judge.json> \
        submit --candidate <commit> --tier fast|full --round <id>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from orchestrate import inkling2_judge as base  # noqa: E402
from orchestrate.lock_run import acquired_locks  # noqa: E402

SCHEMA = "enginetailor.inkling2-native-trial.v1"
TIERS = {
    "fast": {"e2e_tier": "quick", "repeats": 2, "baseline": "quick_baseline", "gate": False},
    "full": {"e2e_tier": "full", "repeats": 3, "baseline": "full_baseline", "gate": True},
}


# Between-arm settle policy. A judge config may override any key under "settle".
SETTLE_DEFAULTS = {"timeout_s": 240.0, "poll_s": 2.0, "stable_samples": 3,
                   "wired_slack_gb": 4.0, "compressor_slack_gb": 2.0}


def vm_state() -> dict:
    """Machine-wide free, wired and compressor memory in GB, plus swap in use.

    vm_stat (macOS) gives the full picture. Without it the judge falls back to
    /proc/meminfo, which has no wired/compressor split, so those read 0.0.
    """
    try:
        text = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", text).group(1))

        def gb(label: str) -> float:
            match = re.search(rf"{label}:\s+(\d+)", text)
            return round(int(match.group(1)) * page / 2**30, 2) if match else 0.0
        return {"free_gb": gb("Pages free"), "wired_gb": gb("Pages wired down"),
                "compressor_gb": gb("Pages occupied by compressor"), "swap_gb": base.swap_used_gb()}
    except (OSError, AttributeError, ValueError):
        pass                                     # no vm_stat here: try /proc
    values: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:")):
            key, value, *_ = line.split()
            values[key] = int(value)
    return {"free_gb": round(values.get("MemAvailable", 0) / 2**20, 2), "wired_gb": 0.0,
            "compressor_gb": 0.0,
            "swap_gb": round((values.get("SwapTotal", 0) - values.get("SwapFree", 0)) / 2**20, 2)}


def settle(baseline: dict, policy: dict, *, sample=vm_state, sleep=time.sleep, clock=time.monotonic) -> dict:
    """Wait until the previous arm's memory is back before the next arm takes its swap baseline.

    Settled means ``stable_samples`` consecutive samples with wired and compressor
    memory within their slack of ``baseline`` and swap not above the sample before.
    Never a verdict: on timeout it returns ``settled: False`` and the arm runs as it
    always did.
    """
    started = clock()
    streak, previous, now = 0, None, sample()
    while True:
        reclaimed = (now["wired_gb"] <= baseline["wired_gb"] + float(policy["wired_slack_gb"])
                     and now["compressor_gb"] <= baseline["compressor_gb"] + float(policy["compressor_slack_gb"]))
        steady = previous is None or now["swap_gb"] <= previous["swap_gb"]
        streak = streak + 1 if reclaimed and steady else 0
        waited = round(clock() - started, 1)
        if streak >= int(policy["stable_samples"]):
            return {"settled": True, "waited_s": waited, **now}
        if waited >= float(policy["timeout_s"]):
            return {"settled": False, "waited_s": waited, **now}
        sleep(float(policy["poll_s"]))
        previous, now = now, sample()


class Watched:
    """One child process of the candidate engine, guarded like an omlx-server."""

    def __init__(self, guard: dict):
        self.guard = guard
        self.max_rss = 0.0
        self.swap_start = base.swap_used_gb()

    def check(self, pid: int, ceiling_gb: float) -> None:
        used = base.footprint_gb(pid)
        self.max_rss = max(self.max_rss, used)
        if used > ceiling_gb:
            raise MemoryError(f"engine footprint {used} GB exceeded the {ceiling_gb} GB ceiling")
        free, swap = base.free_gb(), base.swap_used_gb()
        growth = round(swap - self.swap_start, 2)
        self.min_free = min(getattr(self, "min_free", free), free)
        self.max_swap = max(getattr(self, "max_swap", 0.0), swap)
        self.max_swap_growth = max(getattr(self, "max_swap_growth", 0.0), growth)
        if growth > float(self.guard.get("max_swap_growth_gb", 2.0)):
            raise MemoryError(f"machine swap grew {growth} GB during the trial")
        if free < float(self.guard.get("min_free_gb", 3.0)) and growth > 0.5:
            raise MemoryError(f"machine free memory {free} GB while swapping (+{growth} GB)")


def run_watched(argv: list[str], *, cwd: Path, env: dict, log: Path, ceiling_gb: float, guard: dict,
                timeout_s: float, stats: dict, label: str) -> int:
    watch = Watched(guard)
    with log.open("w") as stream:
        process = subprocess.Popen(argv, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        deadline = time.time() + timeout_s
        try:
            while process.poll() is None:
                watch.check(process.pid, ceiling_gb)
                if time.time() > deadline:
                    raise TimeoutError(f"{label} exceeded {timeout_s:.0f} s")
                time.sleep(2)
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
        finally:
            stats[f"{label}_max_footprint_gb"] = watch.max_rss
            stats[f"{label}_min_free_gb"] = getattr(watch, "min_free", None)
            stats[f"{label}_max_swap_growth_gb"] = getattr(watch, "max_swap_growth", None)
    return process.returncode


def engine_env(config: dict, checkout: Path) -> tuple[list[str], dict]:
    """The bundled mlx interpreter with only the frozen checkout and mlx site-packages on the path."""
    app = Path(config["engine_python_home"])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "ENGINETAILOR_INKLING2"))}
    env.update(PYTHONHOME=str(app), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               PYTHONPATH=f"{checkout}:{config['engine_site_packages']}")
    return [str(app / "bin" / "python3")], env


def submit(config: dict, candidate: str, tier: str, round_id: str) -> dict:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    spec = TIERS[tier]
    started = time.time()
    record = {"schema": SCHEMA, "utc": base.now(), "round": round_id, "tier": tier, "arm": "native",
              "engine": "enginetailor-native", "candidate_commit": None, "overlay_sha256": None,
              "status": "refused", "verdict": None, "reason": None,
              "baseline_sha256": base.digest(Path(config[spec["baseline"]])), "evaluators_sha256": None,
              "cells": {}, "gate": None, "control": None, "semantic": None, "garbled": None,
              "max_rss_gb": None, "free_gb_before": base.free_gb(), "omlx_servers_before": len(base.omlx_servers())}
    directory = None
    try:
        directory, checkout = base.freeze(config, candidate, round_id)
        record["candidate_commit"] = base.git(checkout, "rev-parse", "HEAD")
        engine_dir = checkout / config["engine_path"]
        record["overlay_sha256"] = base.tree_digest(engine_dir)
        evaluators = {p: base.digest(checkout / p) for p in config["evaluator_paths"]}
        lane = base.git(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
        for path, value in evaluators.items():
            trusted = subprocess.check_output(["git", "-C", config["repository"], "show", f"{lane}:{path}"])
            if value != hashlib.sha256(trusted).hexdigest():
                raise base.Refused(f"candidate changed a trusted evaluator: {path}")
        record["evaluators_sha256"] = hashlib.sha256(json.dumps(evaluators, sort_keys=True).encode()).hexdigest()

        lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
        with acquired_locks([lock]):
            if base.omlx_servers():
                raise base.Refused(f"device not clean: omlx-server {base.omlx_servers()} is running")
            record["free_gb_before"] = base.free_gb()
            record["status"] = "running"
            memory_baseline = vm_state()
            record["memory_baseline"] = memory_baseline
            policy = {**SETTLE_DEFAULTS, **(config.get("settle") or {})}
            record["settle"] = {}

            def settle_before(label: str) -> None:
                record["settle"][label] = settle(memory_baseline, policy)
            python, env = engine_env(config, checkout)
            ceiling = float(config["memory_ceiling_gb"])
            guard = dict(config.get("memory_guard") or {})
            e2e_out = directory / "e2e.json"
            argv = python + ["-m", "enginetailor.models.inkling2.native_e2e", "--model-dir", config["model_dir"],
                             "--tier", spec["e2e_tier"], "--repeats", str(spec["repeats"]),
                             "--label", f"{round_id}:native", "--baseline", config[spec["baseline"]],
                             "--out", str(e2e_out)]
            code = run_watched(argv, cwd=checkout, env=env, log=directory / "e2e.log", ceiling_gb=ceiling,
                               guard=guard, timeout_s=4 * 3600, stats=record, label="e2e")
            if code != 0 or not e2e_out.is_file():
                raise RuntimeError(f"native_e2e exited {code}")
            record.update(base.summarize_e2e(e2e_out, Path(config[spec["baseline"]])))
            record["max_rss_gb"] = record.get("e2e_max_footprint_gb")
            if spec["gate"]:
                traj = directory / "trajectory.json"
                settle_before("gate_generate")
                code = run_watched(python + ["-m", "enginetailor.models.inkling2.native_gate", "generate",
                                             "--model-dir", config["model_dir"], "--out", str(traj)],
                                   cwd=checkout, env=env, log=directory / "gate-generate.log", ceiling_gb=ceiling,
                                   guard=guard, timeout_s=1800, stats=record, label="gate_generate")
                lane_env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
                for name, extra in (("gate", []), ("control", ["--negative-control"])):
                    if code != 0 or not traj.is_file():
                        record[name] = "NO_TRAJECTORY"
                        continue
                    log = directory / f"{name}.log"
                    settle_before(name)
                    try:
                        run_watched([config["lane_python"], "-m", "enginetailor.models.inkling2.native_gate",
                                     "judge", "--trajectory", str(traj), *extra],
                                    cwd=checkout, env=lane_env, log=log, ceiling_gb=ceiling, guard=guard,
                                    timeout_s=3600, stats=record, label=name)
                        line = base.verdict_line(log, r"^(GATE|CONTROL) (PASS|FAIL)")
                        record[name] = line.split()[1].rstrip(":") if line else "NO_VERDICT"
                        record[f"{name}_line"] = line
                    except (MemoryError, TimeoutError) as exc:
                        record[name] = "ABORTED"
                        record[f"{name}_line"] = f"{type(exc).__name__}: {exc}"
                log = directory / "semantic.log"
                settle_before("semantic")
                run_watched(python + ["-m", "enginetailor.models.inkling2.native_semantic", "--model-dir",
                                      config["model_dir"], "--out", str(directory / "semantic.json")],
                            cwd=checkout, env=env, log=log, ceiling_gb=ceiling, guard=guard, timeout_s=3600,
                            stats=record, label="semantic")
                line = base.verdict_line(log, r"^SEMANTIC (PASS|FAIL)")
                record["semantic"] = line.split()[1].rstrip(":") if line else "NO_VERDICT"
                record["semantic_line"] = line
            record["status"] = "measured"
    except base.Refused as exc:
        record["status"], record["reason"] = "refused", str(exc)
    except MemoryError as exc:
        record["status"], record["reason"] = "memory_abort", str(exc)
    except TimeoutError as exc:
        record["status"], record["reason"] = "timeout", str(exc)
    except BaseException as exc:  # noqa: BLE001 -- every outcome is a ledger row
        record["status"], record["reason"] = "error", f"{type(exc).__name__}: {exc}"[:500]
    finally:
        record["wall_s"] = round(time.time() - started, 1)
        noise = config.get("noise", {"ttft": 0.02, "suite": 0.03})
        record["verdict"], decision = base.decide(tier, record, noise)
        record["reason"] = record["reason"] or decision
        record["evidence"] = str(directory) if directory else None
        record["trial"] = base.append_trial(config, record)
        if directory is not None:
            (directory / "receipt.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path, required=True)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--candidate", required=True)
    s.add_argument("--tier", choices=sorted(TIERS), required=True)
    s.add_argument("--round", required=True)
    sub.add_parser("best")
    args = parser.parse_args()
    config = base.load_config(args.config)
    if args.action == "submit":
        record = submit(config, args.candidate, args.tier, args.round)
        keys = ("trial", "round", "tier", "status", "verdict", "reason", "suite_request_latency_s",
                "suite_change", "gate", "control", "semantic", "garbled", "max_rss_gb", "evidence")
        print(json.dumps({k: record.get(k) for k in keys}, indent=1))
        return 0 if record["status"] == "measured" else 1
    print(json.dumps(base.best(config), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
