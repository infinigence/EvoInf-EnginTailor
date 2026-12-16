"""Fresh-process ABBA/BAAB driver for the pinned baseline arm of the Qwen3.5-4B + DLite M4 target.

    python -m enginetailor.models.qwen35_dlite.baseline --plan --baseline-ref main
    python -m enginetailor.models.qwen35_dlite.baseline --check --model DIR --draft DIR
    python -m enginetailor.models.qwen35_dlite.baseline --run --model DIR --draft DIR --out DIR

The measured arm is a detached worktree at ``--baseline-ref`` (the installed
rollback path), never the current checkout. Every visit is one fresh process
that loads that tree, warms one selected case, then times the selected cases. A
block visits the arms in a shuffled order and then its reverse (ABBA/BAAB); a
block with swap/thermal contamination or a changed answer is not valid. Rounds
stop at ``--rounds`` valid blocks or ``--max-rounds`` total.

The default arms (``baseline,twin``) are an A/A calibration: both names point
at the same pinned tree, so the receipt characterises the timing apparatus and
reports ``calibration.usable``. This driver never claims a candidate speedup;
admission remains ``gate_final.py`` (numerics), ``bench.py`` (paired timing) and
the complete-answer semantic review.

Case selection is parameterised: ``timing`` (10 weighted cells), ``all`` (26),
``guards`` (16 zero-weight cells), ``group:<name>``, or a comma-separated id
list. ``--rounds`` is the number of valid ABBA/BAAB blocks.

Each visit runs under ``window.py``: host preflight, a 30 s heartbeat with child
CPU/RSS/swap/disk, a per-visit hard timeout, stack capture, and process-group
kill. The caller holds both Metal locks through one outer
``orchestrate/lock_run.py``; this driver never acquires a lock, so it must not
be nested inside another ``lock_run``.

A visit process imports the *measured* tree (``PYTHONPATH=<tree>``) but runs
this file from the current checkout, so the driver can measure a baseline commit
that predates it.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WINDOW_PATH = Path(__file__).resolve().with_name("window.py")
VISIT_PREFIX = "QWEN35_DLITE_BASELINE_VISIT "


class VisitError(RuntimeError):
    """A visit produced no usable measurement."""


class VisitAborted(VisitError):
    """The guard stopped a visit (timeout, RSS, swap, disk, thermal, stall)."""


def _iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd or ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def resolve_commit(ref):
    """Resolve a ref to one immutable commit; the receipt never stores a moving name alone."""
    return git("rev-parse", "--verify", f"{ref}^{{commit}}")


def require_target_commit(commit):
    """A rollback commit must contain the frozen target; a stale local main must fail closed."""
    probe = subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e",
                            f"{commit}:targets/qwen35-4b-dlite-m4-bf16-v1/workload.json"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise ValueError(f"{commit} does not contain the qwen35-4b-dlite target; "
                         "pass the installed rollback commit explicitly")
    return commit


def select_cases(data, spec):
    """Resolve ``timing|all|guards|group:<name>|<id,...>`` to workload cases in workload order."""
    cases = data["cases"]
    by_id = {case["id"]: case for case in cases}
    if spec in (None, "", "timing"):
        chosen = [case for case in cases if case["timing"]]
    elif spec == "all":
        chosen = list(cases)
    elif spec == "guards":
        chosen = [case for case in cases if not case["timing"]]
    elif spec.startswith("group:"):
        group = spec.split(":", 1)[1]
        chosen = [case for case in cases if case.get("group") == group]
    else:
        wanted = {part.strip() for part in spec.split(",") if part.strip()}
        missing = sorted(wanted - set(by_id))
        if missing:
            raise ValueError(f"unknown case id(s): {', '.join(missing)}")
        chosen = [case for case in cases if case["id"] in wanted]
    if not chosen:
        raise ValueError(f"case selection {spec!r} selected no case")
    return chosen


def weights_for(cases):
    """Per-cell weights; zero for guard cells and for a subset that carries no weight."""
    return {case["id"]: float(case["weight"]) if case["timing"] else 0.0 for case in cases}


def weighted_available(data, cases):
    """The production-weighted metric needs all 10 timing cells, not a chosen subset."""
    timing = {case["id"] for case in data["cases"] if case["timing"]}
    selected = {case["id"] for case in cases if case["timing"]}
    return timing == selected and abs(sum(case["weight"] for case in cases) - 1.0) < 1e-9


def parse_arms(spec):
    arms = [part.strip() for part in spec.split(",") if part.strip()]
    if not arms:
        raise ValueError("--arms must name at least baseline")
    if len(set(arms)) != len(arms) or any(arm not in {"baseline", "twin"} for arm in arms):
        raise ValueError("--arms supports baseline and twin, each once")
    if "twin" in arms and "baseline" not in arms:
        raise ValueError("twin is a second visit of the baseline tree; include baseline")
    return arms


def block_order(arms, rng):
    """Shuffled arms, then the same list reversed: ABBA/BAAB with one fresh process per visit."""
    first = list(arms)
    rng.shuffle(first)
    return first + first[::-1]


def default_dirs(args):
    model = Path(args.model or os.environ.get("ENGINETAILOR_MODEL_DIR", "")).expanduser()
    draft = Path(args.draft or os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR")
                 or model.parent / "Qwen3.5-4B-DLite-bf98d74").expanduser()
    return model, draft


def runtime_versions():
    from importlib import metadata
    versions = {}
    for name in ("mlx", "mlx-lm", "coremltools"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def dirty_tracked():
    lines = [line for line in git("status", "--porcelain", "--untracked-files=no").splitlines() if line]
    return [line[3:] for line in lines]


def pins(model=None, draft=None, *, baseline_ref="main", verify_weights=False, baseline_commit=None):
    """Bind the exact target, baseline, workload and runtime identity; no model load."""
    from enginetailor.models.qwen35_dlite import contract, gate_final, window
    baseline_commit = baseline_commit or resolve_commit(baseline_ref)
    require_target_commit(baseline_commit)
    identity = None
    if model is not None and draft is not None:
        identity = contract.model_identity(model, draft, full=verify_weights)
    data, wl_sha = contract.workload()
    reference = contract.TARGET_DIR / "reference"
    oracle = reference / "oracle.json"
    originals = reference / "originals.json"
    return {
        "schema": "enginetailor.qwen35_dlite.pins.v1", "generated_at": _iso(),
        "checkout": {"commit": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                     "dirty_tracked": dirty_tracked()},
        "baseline": {"ref": baseline_ref, "commit": baseline_commit},
        "workload": {"path": str(contract.WORKLOAD_PATH), "sha256": wl_sha, "cases": len(data["cases"])},
        "oracle": {"path": str(oracle), "sha256": contract.sha256(oracle),
                   "expected_sha256": gate_final.ORACLE_SHA256},
        "originals": {"path": str(originals), "sha256": contract.sha256(originals)},
        "model": identity, "runtime": runtime_versions(), "host": window.host_facts(),
    }


def build_plan(args, data, wl_sha, baseline_commit, cases):
    """Describe the exact run before a single model process exists."""
    weights = weights_for(cases)
    model, draft = default_dirs(args)
    visit = [sys.executable, str(Path(__file__).resolve()), "--visit",
             "--model", str(model) if str(model) not in ("", ".") else "<model>",
             "--draft", str(draft) if str(draft) not in ("", ".") else "<draft>",
             "--case-ids", ",".join(case["id"] for case in cases), "--calls", str(args.calls),
             "--workload-sha256", wl_sha]
    return {
        "schema": "enginetailor.qwen35_dlite.baseline.plan.v1", "generated_at": _iso(),
        "mode": "plan", "baseline_ref": args.baseline_ref, "baseline_commit": baseline_commit,
        "checkout_commit": git("rev-parse", "HEAD"),
        "arms": parse_arms(args.arms), "cases": [case["id"] for case in cases],
        "timing_weights": weights, "weighted_available": weighted_available(data, cases),
        "calibration_possible": len(parse_arms(args.arms)) == 2 and sum(weights.values()) > 0,
        "rounds": args.rounds, "max_rounds": args.max_rounds, "calls": args.calls,
        "block_policy": "arms shuffled then reversed (ABBA/BAAB); one fresh process per visit",
        "visit_argv": visit,
        "limits": {"visit_timeout_s": args.visit_timeout, "heartbeat_s": args.heartbeat,
                   "rss_cap_mb": args.rss_cap_gb * 1024.0,
                   "swap_used_cap_mb": args.swap_used_cap_mb,
                   "swap_growth_cap_mb": args.swap_growth_cap_mb, "disk_min_gb": args.disk_min_gb},
        "preflight": {"swap_used_mb": args.preflight_swap_mb, "disk_gb": args.preflight_disk_gb,
                      "max_load": args.max_load},
        "locks": "none; the caller holds /tmp/enginetailor-metal.lock and "
                 "~/.cache/enginetailor/metal-measure.lock through one outer lock_run",
        "admission": False,
        "note": "A/A timing characterisation only; candidate admission is bench.py, gate_final.py and the semantic review",
    }


def _guard_receipt(guard_cmd, env, cwd, outer_timeout):
    """Run one guard process; on an outer overrun TERM its group so the guard can kill the visit."""
    started = time.monotonic()
    # The guard stays in the window's process group so a window-wide TERM reaches
    # it and its handler can kill the measured visit group. Do not setsid here.
    proc = subprocess.Popen(guard_cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    try:
        stdout, stderr = proc.communicate(timeout=outer_timeout)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            stdout, stderr = proc.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            stdout, stderr = proc.communicate()
        raise VisitError(f"guard did not enforce its own timeout after {outer_timeout:g} s; "
                         f"stderr tail: {stderr[-500:]}")
    if proc.returncode not in (0, 2) or not stdout.strip():
        raise VisitError(f"guard failed ({proc.returncode}) after {time.monotonic() - started:.1f} s; "
                         f"stderr tail: {stderr[-500:]}")
    try:
        return json.loads(stdout)
    except json.JSONDecodeError as exc:
        raise VisitError(f"guard receipt is not JSON: {exc}; stderr tail: {stderr[-500:]}") from exc


def run_visit(tree, args, cases, wl_sha, label, log_dir, block, index, arm):
    """One fresh-process visit under the window guard. Raises VisitAborted/VisitError."""
    from enginetailor.models.qwen35_dlite import window
    model, draft = default_dirs(args)
    visit_cmd = [sys.executable, str(Path(__file__).resolve()), "--visit",
                 "--model", str(model), "--draft", str(draft),
                 "--case-ids", ",".join(case["id"] for case in cases),
                 "--calls", str(args.calls), "--workload-sha256", wl_sha]
    guard_cmd = [sys.executable, str(WINDOW_PATH), "--run", "--label", label, "--phase", "visit",
                 "--timeout", str(args.visit_timeout), "--heartbeat", str(args.heartbeat),
                 "--rss-cap-mb", str(args.rss_cap_gb * 1024.0),
                 "--swap-used-cap-mb", str(args.swap_used_cap_mb),
                 "--swap-growth-cap-mb", str(args.swap_growth_cap_mb),
                 "--disk-min-gb", str(args.disk_min_gb), "--stall-heartbeats", "3",
                 "--stage", "visit", "--block", str(block), "--visit", str(index), "--arm", arm,
                 "--log-dir", str(log_dir), "--", *visit_cmd]
    env = {**os.environ, "PYTHONPATH": str(tree), "PYTHONNOUSERSITE": "1"}
    receipt = _guard_receipt(guard_cmd, env, tree, args.visit_timeout + 180.0)
    if receipt.get("interrupted"):
        raise VisitError(f"{label}: guard interrupted by signal {receipt['interrupted']}")
    if receipt.get("aborted_reason"):
        raise VisitAborted(f"{label}: {receipt['aborted_reason']}")
    if receipt.get("returncode") != 0:
        tail = Path(receipt["stderr"]).read_text(errors="replace")[-800:] if Path(receipt["stderr"]).exists() else ""
        raise VisitError(f"{label}: visit exited {receipt.get('returncode')}: {tail}")
    stdout = Path(receipt["stdout"]).read_text(errors="replace")
    lines = [line for line in stdout.splitlines() if line.startswith(VISIT_PREFIX)]
    if len(lines) != 1:
        raise VisitError(f"{label}: expected one {VISIT_PREFIX.strip()} line, got {len(lines)}")
    payload = json.loads(lines[0][len(VISIT_PREFIX):])
    if set(payload["times"]) != {case["id"] for case in cases}:
        raise VisitError(f"{label}: visit did not time the selected cases")
    return {"guard": receipt, "visit": payload}


def run_visit_with_retry(tree, args, cases, wl_sha, label, log_dir, block, index, arm):
    """One retry only for a guard abort; a code/output error aborts the run."""
    try:
        return run_visit(tree, args, cases, wl_sha, label, log_dir, block, index, arm)
    except VisitAborted as first:
        print(json.dumps({"block": block, "visit": index, "arm": arm, "retry_after": str(first)}), flush=True)
        return run_visit(tree, args, cases, wl_sha, f"{label}-retry", log_dir, block, index, arm)


@contextlib.contextmanager
def baseline_worktree(ref):
    """A detached worktree at the pinned baseline commit; kept intact when removal refuses."""
    tmp = Path(tempfile.mkdtemp(prefix="enginetailor-qwen35-dlite-baseline-"))
    path = tmp / "baseline"
    subprocess.run(["git", "-C", str(ROOT), "worktree", "add", "--detach", str(path), ref],
                   check=True, stdout=subprocess.DEVNULL)
    try:
        yield path
    finally:
        removal = subprocess.run(["git", "-C", str(ROOT), "worktree", "remove", str(path)],
                                 capture_output=True, text=True)
        if removal.returncode:
            print(json.dumps({"worktree_kept": str(path), "reason": removal.stderr.strip()}), file=sys.stderr)
        else:
            with contextlib.suppress(OSError):
                tmp.rmdir()


def summarize(blocks, weights, arms, stats):
    """Per-arm medians, CV, per-case peak, and the A/A calibration verdict; no admission."""
    valid = [block for block in blocks if block.get("valid")]
    per_arm = {}
    for arm in arms:
        series = {case_id: [] for case_id in weights}
        weighted = []
        for block in valid:
            if len(arms) == 1:
                for times in block["calls"]:
                    for case_id in weights:
                        series[case_id].append(times[case_id])
                    if abs(sum(weights.values()) - 1.0) < 1e-9:
                        weighted.append(sum(weight * times[case_id] for case_id, weight in weights.items()))
            else:
                paired = stats_arms(block, arms, stats)
                key = "A" if arm == arms[0] else "B"
                for case_id in weights:
                    series[case_id].append(paired[key][case_id])
                if abs(sum(weights.values()) - 1.0) < 1e-9:
                    weighted.append(sum(weight * paired[key][case_id] for case_id, weight in weights.items()))
        per_arm[arm] = {
            "weighted_ms": statistics.median(weighted) if weighted else None,
            "per_case": {case_id: {"median_ms": statistics.median(values) if values else None,
                                   "cv": stats.cv(values) if len(values) > 1 else None,
                                   "samples": len(values)} for case_id, values in series.items()},
            "peak_bytes": {case_id: (statistics.median(values) if (values := [
                               row["peak_bytes"][case_id] for block in valid for row in block["visits"]
                               if row["arm"] == arm and case_id in row["peak_bytes"]]) else None)
                           for case_id in weights},
        }
    calibration, calibration_note = None, None
    if len(arms) == 2 and len(valid) >= 2 and sum(weights.values()) > 0:
        pairs = [stats_pair(block, arms) for block in valid]
        verdict = stats.timing_verdict(pairs, weights, calibration=True)
        calibration = {"usable": verdict.get("usable"), "workload_gain": verdict.get("workload_gain"),
                       "p_faster": verdict.get("p_faster"), "p_slower": verdict.get("p_slower")}
    elif len(arms) == 2:
        calibration_note = ("A/A calibration needs at least two valid blocks with a positive timing weight; "
                            "a guard-only selection has no weighted aggregate")
    return {"valid_blocks": len(valid), "total_blocks": len(blocks),
            "contaminated_blocks": len(blocks) - len(valid),
            "all_stable": all(block.get("stable") for block in blocks),
            "weighted_available": all(weight >= 0 for weight in weights.values()) and abs(sum(weights.values()) - 1.0) < 1e-9,
            "per_case_peak_available": all(row.get("per_case_peak") for block in valid for row in block["visits"]),
            "per_arm": per_arm, "calibration": calibration, "calibration_note": calibration_note}


def stats_pair(block, arms):
    """Map one palindromic block to an A/B pair for rank_stats."""
    return {"order": "".join("A" if arm == arms[0] else "B" for arm in block["order"]),
            "calls": block["calls"]}


def stats_arms(block, arms, stats):
    return stats.block_arms(stats_pair(block, arms))


def visit(model, draft, case_ids, calls, workload_sha256):
    """One fresh-process measurement: warm, then time every selected case."""
    from enginetailor.models.qwen35_dlite import contract
    data, wl_sha = contract.workload()
    if wl_sha != workload_sha256:
        raise ValueError(f"arm workload {wl_sha} != pinned {workload_sha256}")
    import mlx.core as mx
    from enginetailor.models.qwen35_dlite.engine import Engine
    by_id = {case["id"]: case for case in data["cases"]}
    missing = [case_id for case_id in case_ids if case_id not in by_id]
    if missing:
        raise ValueError(f"unknown case id(s) in the arm workload: {', '.join(missing)}")
    cases = [by_id[case_id] for case_id in case_ids]
    engine = Engine(model, draft)
    warm = min(cases, key=lambda case: case["prompt_tokens"])
    engine.generate(warm["prompt_token_ids"], 32, contract.EOS)
    reset = getattr(mx, "reset_peak_memory", None)
    if reset:
        reset()
    times, outputs, accept, peaks = {}, {}, {}, {}
    for case in cases:
        samples = []
        generation = None
        for _ in range(calls):
            mx.synchronize()
            start = time.perf_counter()
            generation = engine.generate(case["prompt_token_ids"], contract.MAX_NEW_TOKENS, contract.EOS)
            mx.synchronize()
            samples.append(1e3 * (time.perf_counter() - start))
        times[case["id"]] = statistics.median(samples)
        outputs[case["id"]] = generation["token_ids"]
        stats = generation["stats"]
        accept[case["id"]] = round((stats["accepted"] + stats["rounds"]) / max(1, stats["rounds"]), 3)
        peaks[case["id"]] = int(mx.get_peak_memory())
        if reset:
            reset()
    print(VISIT_PREFIX + json.dumps({"times": times, "outputs": outputs, "mean_accept": accept,
                                     "peak_bytes": peaks, "per_case_peak": bool(reset),
                                     "process_peak_bytes": None if reset else int(mx.get_peak_memory())}),
          flush=True)


def run(args):
    from enginetailor.models.qwen35_dlite import bench, contract, window
    model, draft = default_dirs(args)
    if not model.is_dir() or not draft.is_dir():
        raise SystemExit("--model and --draft must name the pinned snapshots")
    out = Path(args.out).expanduser().resolve()
    if out.exists():
        raise SystemExit(f"{out} already exists; a run never reuses an output directory")
    data, wl_sha = contract.workload()
    cases = select_cases(data, args.cases)
    weights = weights_for(cases)
    arms = parse_arms(args.arms)
    disk_path = out.parent if out.parent.exists() else Path.cwd()
    early = window.preflight(disk_path, disk_gb=args.preflight_disk_gb,
                             swap_mb=args.preflight_swap_mb, max_load=args.max_load)
    if not early["ok"]:
        print(json.dumps({"preflight": early, "started": False}, indent=1, sort_keys=True))
        return 2
    baseline_commit = resolve_commit(args.baseline_ref)
    plan = build_plan(args, data, wl_sha, baseline_commit, cases)
    out.mkdir(parents=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    binding = pins(model, draft, baseline_ref=args.baseline_ref, verify_weights=args.verify_weights,
                   baseline_commit=baseline_commit)
    (out / "pins.json").write_text(json.dumps(binding, indent=1, sort_keys=True) + "\n")
    stats = bench.rank_stats()
    rng = random.SystemRandom() if args.seed is None else random.Random(args.seed)
    logs = out / "visits"
    blocks, references = [], {}
    decision = "INCOMPLETE"
    error = None
    started = time.monotonic()
    with baseline_worktree(baseline_commit) as tree:
        if not (tree / "enginetailor/models/qwen35_dlite/engine.py").is_file():
            raise SystemExit(f"{tree} does not contain the qwen35_dlite package")
        arm_workload = tree / "targets/qwen35-4b-dlite-m4-bf16-v1/workload.json"
        arm_workload_sha = (contract.sha256(arm_workload) if arm_workload.is_file() else None)
        if arm_workload_sha != wl_sha:
            raise SystemExit(f"{tree} holds workload {arm_workload_sha}, not the pinned {wl_sha}")
        arm_tree = {"commit": git("rev-parse", "HEAD", cwd=tree),
                    "contract_sha256": contract.sha256(tree / "enginetailor/models/qwen35_dlite/contract.py"),
                    "engine_sha256": contract.sha256(tree / "enginetailor/models/qwen35_dlite/engine.py"),
                    "workload_sha256": arm_workload_sha}
        if arm_tree["commit"] != baseline_commit:
            raise SystemExit(f"{tree} is at {arm_tree['commit']}, not the pinned {baseline_commit}")
        trees = {arm: tree for arm in arms}
        while sum(block["valid"] for block in blocks) < args.rounds and len(blocks) < args.max_rounds:
            order = block_order(arms, rng)
            before = bench.host_snapshot()
            visits, calls, stable = [], [], True
            try:
                for index, arm in enumerate(order):
                    label = f"{len(blocks) + 1:03d}-{index:02d}-{arm}"
                    result = run_visit_with_retry(trees[arm], args, cases, wl_sha, label, logs,
                                                  len(blocks) + 1, index, arm)
                    outputs = result["visit"]["outputs"]
                    digest = hashlib.sha256(json.dumps(outputs, sort_keys=True).encode()).hexdigest()
                    references.setdefault(arm, digest)
                    stable &= digest == references[arm]
                    calls.append(result["visit"]["times"])
                    visits.append({"arm": arm, "peak_bytes": result["visit"]["peak_bytes"],
                                   "per_case_peak": result["visit"]["per_case_peak"],
                                   "mean_accept": result["visit"]["mean_accept"],
                                   "outputs_sha256": digest, "guard": result["guard"]})
            except VisitError as exc:
                error = str(exc)
                print(json.dumps({"block": len(blocks) + 1, "error": error}), flush=True)
                break
            after = bench.host_snapshot()
            contaminated = stats.contaminated(before, after)
            block = {"block": len(blocks) + 1, "order": order, "calls": calls, "visits": visits,
                     "stable": stable, "host_before": before, "host_after": after,
                     "contaminated": contaminated, "valid": (not contaminated) and stable}
            blocks.append(block)
            with (out / "blocks.jsonl").open("a") as journal:
                journal.write(json.dumps(block) + "\n")
            print(json.dumps({"block": block["block"], "valid": block["valid"],
                              "contaminated": contaminated, "stable": stable}), flush=True)
    summary = summarize(blocks, weights, arms, stats)
    calibration_ok = (True if len(arms) == 1 else
                      bool(summary["calibration"] and summary["calibration"]["usable"]))
    decision = ("COMPLETE" if (summary["valid_blocks"] >= args.rounds and summary["all_stable"]
                               and calibration_ok) else "INCOMPLETE")
    receipt = {"schema": "enginetailor.qwen35_dlite.baseline.v1", "finished_at": _iso(),
               "elapsed_s": round(time.monotonic() - started, 1), "plan": plan, "pins": binding,
               "arm_tree": arm_tree, "blocks": blocks, "summary": summary, "decision": decision,
               "error": error, "admission": False,
               "note": "timing characterisation only; no candidate speedup is claimed here"}
    (out / "baseline.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"decision": decision, "valid_blocks": summary["valid_blocks"],
                      "calibration": summary["calibration"], "error": error}, sort_keys=True))
    print("BASELINE " + decision)
    return 0 if decision == "COMPLETE" else 2


def check(args):
    from enginetailor.models.qwen35_dlite import window
    model, draft = default_dirs(args)
    if not model.is_dir() or not draft.is_dir():
        raise SystemExit("--model and --draft must name the pinned snapshots")
    binding = pins(model, draft, baseline_ref=args.baseline_ref, verify_weights=args.verify_weights)
    if binding["oracle"]["sha256"] != binding["oracle"]["expected_sha256"]:
        raise SystemExit("oracle differs from the frozen receipt")
    pre = window.preflight(Path.cwd(), disk_gb=args.preflight_disk_gb,
                           swap_mb=args.preflight_swap_mb, max_load=args.max_load)
    result = {"pins": binding, "preflight": pre, "ok": pre["ok"]}
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    if args.write_pins:
        path = Path(args.write_pins).expanduser()
        if path.exists():
            raise SystemExit(f"{path} exists; pins are never overwritten")
        path.write_text(text)
    print(text, end="")
    return 0 if pre["ok"] else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true", help="print the resolved run plan; no model")
    mode.add_argument("--check", action="store_true", help="check pins and preflight; no model")
    mode.add_argument("--run", action="store_true", help="run valid rounds under the window guard")
    mode.add_argument("--visit", action="store_true", help="internal: one fresh-process visit")
    parser.add_argument("--model")
    parser.add_argument("--draft")
    parser.add_argument("--baseline-ref", default="main")
    parser.add_argument("--arms", default="baseline,twin")
    parser.add_argument("--cases", default="timing")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--calls", type=int, default=1)
    parser.add_argument("--visit-timeout", type=float, default=900.0)
    parser.add_argument("--heartbeat", type=float, default=30.0)
    parser.add_argument("--rss-cap-gb", type=float, default=10.0)
    parser.add_argument("--swap-used-cap-mb", type=float, default=4096.0)
    parser.add_argument("--swap-growth-cap-mb", type=float, default=512.0)
    parser.add_argument("--disk-min-gb", type=float, default=8.0)
    parser.add_argument("--preflight-disk-gb", type=float, default=15.0)
    parser.add_argument("--preflight-swap-mb", type=float, default=3000.0)
    parser.add_argument("--max-load", type=float, default=4.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--out")
    parser.add_argument("--write-pins")
    parser.add_argument("--verify-weights", action="store_true")
    parser.add_argument("--case-ids")
    parser.add_argument("--workload-sha256")
    args = parser.parse_args(argv)
    if args.run and not args.out:
        parser.error("--run requires --out")
    if args.rounds < 1 or args.max_rounds < args.rounds:
        parser.error("require --rounds >= 1 and --max-rounds >= --rounds")
    if args.calls < 1:
        parser.error("--calls must be >= 1")
    if args.visit:
        if not (args.model and args.draft and args.case_ids and args.workload_sha256):
            parser.error("--visit requires --model, --draft, --case-ids and --workload-sha256")
        visit(args.model, args.draft, [part.strip() for part in args.case_ids.split(",") if part.strip()],
              args.calls, args.workload_sha256)
        return 0
    if args.plan:
        from enginetailor.models.qwen35_dlite import contract
        data, wl_sha = contract.workload()
        cases = select_cases(data, args.cases)
        plan = build_plan(args, data, wl_sha, resolve_commit(args.baseline_ref), cases)
        print(json.dumps(plan, indent=1, sort_keys=True))
        return 0
    if args.check:
        return check(args)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
