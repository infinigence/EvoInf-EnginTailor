"""Trusted judge, trial ledger and request queue for the MiniMax-H3 lane (vendored h3.c).

Testing is separate from optimization. A worker submits a committed candidate by commit, never
by numbers; this judge, running from the controller checkout, produces every number:

1. freezes the candidate into a detached worktree under the evidence root and refuses it if any
   trusted evaluator (``evaluator_paths``) differs from the lane branch;
2. builds two binaries out of tree with the lane's own ``build.py``: the **baseline** from the
   pinned baseline commit (its vendored source digest must equal ``baseline_source_digest``) and
   the **candidate** from the frozen checkout;
3. under the shared accelerator lock, warms each cell once with the candidate, then runs
   candidate and baseline **paired and interleaved** (AB, BA, AB, ...) per cell. Video generation
   on this machine is thermally sensitive, so a same-window paired comparison is the claim, not
   a comparison with numbers stored days earlier;
4. judges every run against the frozen capture (``gate.judge_cell``: Layer E exact + Layer S
   sanity). Layer N (numeric bars) is not available until the owner approves its bars, so today
   a candidate must be byte-identical on every run;
5. appends exactly one ledger row whatever the outcome.

Tiers:

* ``fast``: ``s1-establish`` (t2v), ``s3-intervene`` (fl2va) and ``s4-water`` (fl2va, 1344x768), 2 pairs
  each: one cell per axis. Budget <= 20 min (owner, 2026-11-27). Screening only, never admission.
* ``full``: all six drama shots, 2 pairs (AB/BA) each. Budget <= 30 min (owner, 2026-11-27). Admission.
* ``milestone``: ``m4-water-107`` (s4-water at 1344x768x107, where denoise dominates), 1 pair.
  Budget <= 25 min (a run is ~575 s). A production-shape check run at campaign milestones; never admission and never
  part of ``suite_generate_s``. The script-length long takes stay unjudged.

The page cache is warmed once per trial by one discarded candidate run of ``WARM_CELL`` (the cheapest
cell): every cell maps the same 134 GB of weights, so a per-cell warm-up would only spend budget.

``ADMITTED`` (full only) needs: every candidate run exact; no cell slower than its paired
baseline by more than ``noise.cell``; suite (sum of per-cell medians) faster by more than
``noise.suite``. Both noise values come from the hash-pinned judge config, which the owner
sets from the bring-up A/A twin.

    python3 orchestrate/minimax_h3_judge.py --config <judge.json> submit --candidate <commit> --tier fast|full --round <id>
    python3 orchestrate/minimax_h3_judge.py --config <judge.json> serve --until <UTC>       # owner, outside the fence
    python3 orchestrate/minimax_h3_judge.py request --id <id> --candidate <commit> --tier fast --wait   # worker
    python3 orchestrate/minimax_h3_judge.py --config <judge.json> best
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from orchestrate.lock_run import acquired_locks  # noqa: E402

SCHEMA = "enginetailor.minimax-h3-trial.v1"
CONFIG_SCHEMA = "enginetailor.minimax-h3-judge-config.v1"
ROUND_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}\Z")
COMMIT_RE = re.compile(r"[0-9a-f]{40}\Z")
TIERS = {
    "fast": {"cells": ("s1-establish", "s3-intervene", "s4-water"), "pairs": 2, "budget_s": 20 * 60},
    "full": {"cells": ("s1-establish", "s2-conflict", "s3-intervene", "s4-water", "s5-realize", "s6-night"),
             "pairs": 2, "budget_s": 30 * 60},
    "milestone": {"cells": ("m4-water-107",), "pairs": 1, "budget_s": 25 * 60},
}
WARM_CELL = "s1-establish"
# Optional deterministic offline preparation (owner 2026-11-27, OWNER-NOTE-20261127 s1): the judge runs
# ``<candidate h3> --enginetailor-prepare -d <model dir>`` once per trial, in the candidate's build tree,
# under the accelerator lock, before the warm-up, twice (the second run must reproduce every byte).
PREPARE_FLAG = "--enginetailor-prepare"
PREPARE_UNSUPPORTED = f"unrecognized option `{PREPARE_FLAG}'"
PREPARE_RUN_TIMEOUT_S = 15 * 60      # one prepare run
PREPARE_TOTAL_TIMEOUT_S = 25 * 60    # both runs together
UNSUPPORTED_MAX_S = 10.0             # a binary without the option exits at argument parsing
VENDOR_REL = "enginetailor/models/minimax_h3/vendor/h3c"
CSV_FIELDS = (["trial", "utc", "round", "tier", "candidate_commit", "status", "verdict", "reason",
               "suite_candidate_s", "suite_baseline_s", "suite_change", "all_exact", "max_footprint_gb",
               "swap_growth_gb", "candidate_source_digest", "evaluators_sha256", "wall_s"]
              + [f"{c}:{m}" for c in TIERS["full"]["cells"]
                 for m in ("candidate_median_s", "baseline_median_s", "change", "exact_runs")])
QUEUE = Path("/tmp") / f"enginetailor-minimax-h3-judge-{os.getuid()}"
# The code this process loaded (computed once at import), recorded on every ledger row.
JUDGE_SHA256 = hashlib.sha256(Path(__file__).resolve().read_bytes()).hexdigest()


class Refused(RuntimeError):
    """A precondition failed before any model ran; still recorded as a trial."""


def digest(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(repo, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def swap_used_gb() -> float:
    text = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    match = re.search(r"used = ([0-9.]+)M", text)
    return round(float(match.group(1)) / 1024, 2) if match else 0.0


# --------------------------------------------------------------------------- config

def load_config(path: Path) -> dict:
    """Controller-owned config; every input it names is hash-pinned."""
    raw = Path(path).read_bytes()
    config = json.loads(raw)
    required = {"schema", "repository", "lane_branch", "evidence_root", "baseline_commit",
                "baseline_source_digest", "baseline_binary_sha256", "evaluator_paths", "noise", "pins",
                "memory_guard", "prepare_max_bytes"}
    missing = required - set(config)
    if missing or config["schema"] != CONFIG_SCHEMA:
        raise ValueError(f"judge config invalid or missing {sorted(missing)}")
    for key in ("cell", "suite"):
        value = config["noise"].get(key)
        if not isinstance(value, (int, float)) or not 0 < value < 0.5:
            raise ValueError(f"noise.{key} must be a fraction in (0, 0.5)")
    if not COMMIT_RE.fullmatch(config["baseline_commit"]):
        raise ValueError("baseline_commit must be a 40-hex commit")
    for name, expected in config["pins"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"pinned judge input changed: {name}")
    config["_config_sha256"] = hashlib.sha256(raw).hexdigest()
    return config


# --------------------------------------------------------------------------- ledger

def _ledger_dir(config: dict) -> Path:
    path = Path(config["evidence_root"]) / "ledger"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_trials(ledger: Path) -> list:
    path = ledger / "trials.jsonl"
    return [json.loads(line) for line in path.open() if line.strip()] if path.exists() else []


def flatten(record: dict) -> dict:
    row = {k: record.get(k) for k in CSV_FIELDS if ":" not in k}
    for cell, values in (record.get("cells") or {}).items():
        for metric in ("candidate_median_s", "baseline_median_s", "change", "exact_runs"):
            row[f"{cell}:{metric}"] = values.get(metric)
    return row


def append_trial(config: dict, record: dict) -> int:
    ledger = _ledger_dir(config)
    with (ledger / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        number = len(read_trials(ledger)) + 1
        record["trial"] = number
        with (ledger / "trials.jsonl").open("a") as stream:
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
    return number


def best(config: dict):
    admitted = [t for t in read_trials(_ledger_dir(config))
                if t.get("tier") == "full" and t.get("verdict") == "ADMITTED"]
    return min(admitted, key=lambda t: t["suite_candidate_s"]) if admitted else None


# --------------------------------------------------------------------------- trial

def freeze(config: dict, candidate: str, round_id: str):
    if not ROUND_RE.fullmatch(round_id):
        raise ValueError("invalid round identifier")
    resolved = git(config["repository"], "rev-parse", "--verify", candidate + "^{commit}")
    if not COMMIT_RE.fullmatch(resolved):
        raise ValueError("candidate must resolve to one commit")
    lane = git(config["repository"], "rev-parse", f"refs/heads/{config['lane_branch']}")
    if subprocess.run(["git", "-C", config["repository"], "merge-base", lane, resolved],
                      capture_output=True).returncode:
        raise Refused("candidate shares no history with the lane")
    directory = Path(config["evidence_root"]).resolve() / "trials" / round_id
    directory.mkdir(parents=True, exist_ok=False)
    checkout = directory / "checkout"
    subprocess.run(["git", "-C", config["repository"], "worktree", "add", "--detach", str(checkout), resolved],
                   check=True, capture_output=True)
    return directory, checkout, resolved, lane


def check_evaluators(config: dict, checkout: Path, lane: str) -> str:
    values = {}
    for path in config["evaluator_paths"]:
        ours = checkout / path
        if not ours.is_file():
            raise Refused(f"candidate removed a trusted evaluator: {path}")
        trusted = subprocess.check_output(["git", "-C", config["repository"], "show", f"{lane}:{path}"])
        if digest(ours) != hashlib.sha256(trusted).hexdigest():
            raise Refused(f"candidate changed a trusted evaluator: {path}")
        values[path] = digest(ours)
    return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()


def baseline_vendor(config: dict, build_mod) -> Path:
    """The pinned baseline sources, extracted once and verified by source digest."""
    target = Path(config["evidence_root"]).resolve() / "baseline" / config["baseline_commit"][:12]
    vendor = target / VENDOR_REL
    if not vendor.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        archive = target / "vendor.tar"
        with archive.open("wb") as stream:
            subprocess.run(["git", "-C", config["repository"], "archive", config["baseline_commit"], VENDOR_REL],
                           stdout=stream, check=True)
        with tarfile.open(archive) as tar:
            tar.extractall(target)
        archive.unlink()
    if build_mod.source_digest(vendor) != config["baseline_source_digest"]:
        raise Refused("baseline sources do not match the pinned baseline_source_digest")
    return vendor


def refuse_vendor_symlinks(checkout: Path) -> None:
    """A candidate's vendored tree must hold its sources itself.

    ``source_digest`` and ``copytree`` follow file symlinks, so a committed symlink would let the
    judge build and measure bytes that are not in the commit. Every path component down to
    ``vendor/h3c`` and every entry below it must be a regular file or directory.
    """
    path = checkout
    for part in Path(VENDOR_REL).parts:
        path = path / part
        if path.is_symlink():
            raise Refused(f"candidate path {path.relative_to(checkout)} is a symlink")
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise Refused(f"candidate vendored tree contains a symlink: {entry.relative_to(checkout)}")


def refuse_committed_products(build_mod, checkout: Path) -> None:
    """A file the build classifies as a product is skipped by the source digest and by the copy into the
    build tree, so a committed one would be invisible to ``candidate_source_digest``; refuse it."""
    for entry in (checkout / VENDOR_REL).rglob("*"):
        if entry.is_file() and build_mod._is_product(entry):
            raise Refused(f"candidate commits a build-product-named file: {entry.relative_to(checkout)}")


@contextlib.contextmanager
def arm_vendor_verification(build_mod, vendors: dict):
    """Check each arm's build against the vendored tree the judge built it from.

    ``runner.run_cell`` calls ``build.verify(record)``, whose default ``vendor`` is the *judging
    process's* checkout. That tree holds the baseline sources, so before this hook every candidate
    that edited ``vendor/h3c`` was refused before its first run (ledger trial 2,
    ``dit-load-prep-b-fast-1``) and only an unchanged engine could ever be measured. The judge picks
    both trees itself: the candidate's frozen checkout, and the baseline tree that
    ``baseline_vendor`` has already checked against ``baseline_source_digest``. So for the duration
    of a trial, ``build.verify`` checks each build against its own tree. Its other checks run
    unchanged (build tree digest, binary and shader sha256), and an unknown build is refused.
    Owner-delegated infra change, campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-arm-vendor.md.
    """
    stock = build_mod.verify

    def verify(record: dict, vendor=None) -> None:
        own = vendors.get(record.get("binary"))
        if own is None:
            raise RuntimeError(f"build {record.get('binary')!r} is not one of this trial's two arms")
        stock(record, own)

    build_mod.verify = verify
    try:
        yield
    finally:
        build_mod.verify = stock


def _sha256_file(path: Path) -> str:
    value = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 22), b""):
            value.update(block)
    return value.hexdigest()


def _tree_state(root: Path) -> dict:
    """(type, size, mtime_ns, inode, links) of every entry below ``root``, without following links."""
    state = {}
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = Path(base) / name
            st = os.lstat(path)
            state[path.relative_to(root).as_posix()] = (
                stat_kind(st.st_mode), st.st_size, st.st_mtime_ns, st.st_ino, st.st_nlink, st.st_ctime_ns)
    return state


def stat_kind(mode: int) -> str:
    import stat as _stat
    for test, kind in ((_stat.S_ISREG, "file"), (_stat.S_ISDIR, "dir"), (_stat.S_ISLNK, "symlink"),
                       (_stat.S_ISFIFO, "fifo"), (_stat.S_ISSOCK, "socket")):
        if test(mode):
            return kind
    return "other"


def _state_diff(before: dict, after: dict) -> list:
    return sorted({rel for rel in before.keys() | after.keys() if before.get(rel) != after.get(rel)})


class TreeGuard:
    """Snapshots of trees no measured run may change: both build trees and the model directory.

    A run that writes a product-named cache into its build tree, or anything into the model
    directory, would let a later run reuse work that the contract (one video per fresh process)
    requires every run to pay; checked after every run.
    """

    def __init__(self, roots: dict):
        self.roots = {name: Path(root) for name, root in roots.items()}
        self.state = {name: _tree_state(root) for name, root in self.roots.items()}

    def check(self, when: str) -> None:
        for name, root in self.roots.items():
            diff = _state_diff(self.state[name], _tree_state(root))
            if diff:
                raise Refused(f"{name} changed {when}: {diff[:5]}")


def _run_group(argv: list, cwd: Path, env: dict, timeout_s: float):
    """Run in its own session; on timeout, and after exit, kill whatever is left of the group."""
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", start_new_session=True)
    out = err = ""
    timed_out = False
    try:
        out, err = proc.communicate(timeout=max(1.0, timeout_s))
    except subprocess.TimeoutExpired:
        timed_out = True
    finally:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    if timed_out:
        try:
            out, err = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:  # a child left the group and still holds the pipes
            proc.kill()
            out, err = "", "pipes still held 30 s after the process-group kill"
    return proc.returncode, out or "", err or "", timed_out


_TIME_FIELDS = {"real_s": r"([\d.]+) real", "peak_footprint_bytes": r"(\d+)\s+peak memory footprint",
                "max_rss_bytes": r"(\d+)\s+maximum resident set size"}


def _time_report(text: str) -> dict:
    found = {}
    for key, pattern in _TIME_FIELDS.items():
        match = re.search(pattern, text)
        if match:
            found[key] = float(match.group(1)) if key == "real_s" else int(match.group(1))
    return found


def _artifact_name_ok(rel: str, entry: tuple) -> bool:
    kind, _, _, _, links, _ = entry
    return ("/" not in rel and kind == "file" and links == 1
            and ((rel.startswith("h3_prep_") and "." not in rel) or rel.endswith(".metallib")))


def prepare_candidate(contracts, cand_build: dict, directory: Path, max_bytes: int) -> dict:
    """Run the candidate's optional offline preparation twice and require identical bytes.

    Protocol in campaigns/minimax-h3-native-m5ultra/infra/20261127-judge-prepare-step.md. Artifacts
    are top-level regular files named ``h3_prep_*`` (no dot) or ``*.metallib`` in the candidate's
    build tree. Both are build products to ``build.py``, so the source digest and ``build.verify``
    are untouched. Everything else is refused, and so is a repeat that does not rebuild the same bytes.
    """
    cwd = Path(cand_build["cwd"])
    model = Path(contracts.MODEL_DIR)
    model_before = _tree_state(model)
    before = _tree_state(cwd)
    argv = ["/usr/bin/time", "-l", cand_build["binary"], PREPARE_FLAG, "-d", str(model)]
    deadline = time.time() + PREPARE_TOTAL_TIMEOUT_S
    runs = []
    for attempt in (1, 2):
        os.sync()  # earlier write-back must not be charged to this run
        started = time.time()
        code, out, err, timed_out = _run_group(argv, cwd, contracts.pinned_env(),
                                               min(PREPARE_RUN_TIMEOUT_S, deadline - started))
        exited = time.time()
        os.sync()
        wall = round(time.time() - started, 3)
        (directory / f"prepare-{attempt}.log").write_text(out + err)
        after = _tree_state(cwd)
        diff = _state_diff(before, after)
        if _state_diff(model_before, _tree_state(model)):
            raise Refused(f"prepare run {attempt} changed the model directory")
        if timed_out:
            raise Refused(f"prepare run {attempt} timed out")
        if attempt == 1 and code == 2 and PREPARE_UNSUPPORTED in err:
            if diff:
                raise Refused(f"a binary reporting no prepare support changed its build tree: {diff[:5]}")
            if exited - started > UNSUPPORTED_MAX_S:
                raise Refused(f"a binary reporting no prepare support ran {round(exited - started, 3)} s")
            return {"status": "unsupported", "wall_s": wall}
        if code != 0:
            raise Refused(f"prepare run {attempt} failed with exit {code}")
        changed = [rel for rel in diff if rel in before]
        if changed:
            raise Refused(f"prepare changed existing build files: {changed[:5]}")
        created = {rel: after[rel] for rel in diff}
        bad = [rel for rel, entry in created.items() if not _artifact_name_ok(rel, entry)]
        if bad:
            raise Refused(f"prepare wrote entries that are not top-level h3_prep_*/.metallib regular files: {bad[:5]}")
        if not created:
            raise Refused("prepare exited 0 but wrote nothing")
        total = sum(entry[1] for entry in created.values())
        if total > max_bytes:
            raise Refused(f"prepare wrote {total} bytes > prepare_max_bytes {max_bytes}")
        artifacts = [{"path": rel, "bytes": entry[1], "sha256": _sha256_file(cwd / rel)}
                     for rel, entry in sorted(created.items())]
        runs.append({"wall_s": wall, "time": _time_report(err), "artifacts": artifacts})
        if attempt == 1:
            # The repeat must rebuild every artifact from scratch, not find the first run's output.
            for rel in created:
                (cwd / rel).unlink()
    if runs[0]["artifacts"] != runs[1]["artifacts"]:
        raise Refused("prepare is not deterministic: the second run did not reproduce every byte")
    return {"status": "prepared", "wall_s": runs[0]["wall_s"], "repeat_wall_s": runs[1]["wall_s"],
            "time": runs[0]["time"], "repeat_time": runs[1]["time"],
            "bytes": sum(a["bytes"] for a in runs[0]["artifacts"]), "artifacts": runs[0]["artifacts"]}


def cell_summary(cand: list, base: list) -> dict:
    cm, bm = statistics.median(r["real_s"] for r in cand), statistics.median(r["real_s"] for r in base)
    return {"candidate_samples_s": [r["real_s"] for r in cand], "baseline_samples_s": [r["real_s"] for r in base],
            "candidate_median_s": cm, "baseline_median_s": bm, "change": cm / bm - 1.0,
            "exact_runs": sum(1 for r in cand if r["exact"]), "runs": len(cand)}


def decide(tier: str, record: dict, noise: dict):
    if record["status"] != "measured":
        return "NO_RESULT", record.get("reason") or record["status"]
    if not record["all_exact"]:
        return "REJECTED", "a candidate run is not byte-identical to the frozen capture (Layer N not enabled)"
    if tier == "fast":
        return "SCREENED", "fast tier is screening evidence only"
    if tier == "milestone":
        return "MILESTONE", f"production-shape check, change {record['suite_change']:+.2%}; never admission"
    for cell, values in record["cells"].items():
        if values["change"] > noise["cell"]:
            return "REJECTED", f"{cell} slower than its paired baseline by {values['change']:+.2%} > {noise['cell']:.0%}"
    change = record["suite_change"]
    if change > -noise["suite"]:
        return "NOT_SIGNIFICANT", f"suite change {change:+.2%} within the {noise['suite']:.0%} bar"
    return "ADMITTED", f"suite {change:+.2%}, every run byte-identical"


def submit(config: dict, candidate: str, tier: str, round_id: str) -> dict:
    from enginetailor.models.minimax_h3 import build as build_mod
    from enginetailor.models.minimax_h3 import contracts, gate, runner

    if tier not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    spec = TIERS[tier]
    started = time.time()
    record = {"schema": SCHEMA, "utc": now(), "round": round_id, "tier": tier, "candidate_commit": None,
              "status": "refused", "verdict": None, "reason": None, "cells": {}, "all_exact": None,
              "baseline_commit": config["baseline_commit"], "noise": config["noise"],
              "judge_sha256": JUDGE_SHA256, "config_sha256": config.get("_config_sha256")}
    directory = None
    try:
        directory, checkout, resolved, lane = freeze(config, candidate, round_id)
        record["candidate_commit"] = resolved
        record["evaluators_sha256"] = check_evaluators(config, checkout, lane)
        refuse_vendor_symlinks(checkout)
        refuse_committed_products(build_mod, checkout)
        capture = gate.load_capture()
        base_vendor = baseline_vendor(config, build_mod)
        base_build = build_mod.build(Path(config["evidence_root"]).resolve() / "baseline" / "build", base_vendor)
        cand_build = build_mod.build(directory / "build", checkout / VENDOR_REL)
        if base_build["binary_sha256"] != config["baseline_binary_sha256"]:
            raise Refused("baseline binary does not match the pinned baseline_binary_sha256")
        if cand_build["compiler"] != base_build["compiler"]:
            raise Refused("candidate and baseline were built by different compilers")
        arm_vendors = {cand_build["binary"]: checkout / VENDOR_REL, base_build["binary"]: base_vendor}
        if len(arm_vendors) != 2:
            raise Refused("candidate and baseline builds share one binary path")
        record["candidate_source_digest"] = cand_build["source_digest"]
        record["candidate_binary_sha256"] = cand_build["binary_sha256"]
        record["baseline_binary_sha256"] = base_build["binary_sha256"]
        lock = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
        guard = config["memory_guard"]
        with acquired_locks([lock]), arm_vendor_verification(build_mod, arm_vendors):
            record["status"] = "running"
            swap_start = swap_used_gb()
            runs = []

            def measure(arm: str, rec_build: dict, cell: str, tag: str) -> dict:
                out = runner.run_cell(rec_build, cell, directory / "runs" / cell / tag, lock=False)
                verdict = gate.judge_cell(out, capture["cells"][cell])
                growth = swap_used_gb() - swap_start
                if growth > float(guard.get("max_swap_growth_gb", 2.0)):
                    raise MemoryError(f"machine swap grew {growth:.2f} GB during the trial")
                trees.check(f"by {arm} run {cell}/{tag}")
                row = {"arm": arm, "cell": cell, "tag": tag, "real_s": out["real_s"], "exact": verdict["exact"],
                       "problems": verdict["problems"], "frames_equal": verdict["frames_equal"],
                       "audio_equal": verdict["audio_equal"],
                       "peak_footprint_gb": (out["peak_footprint_bytes"] or 0) / 2**30}
                runs.append(row)
                if arm == "baseline" and not verdict["exact"]:
                    raise RuntimeError(f"baseline run {cell}/{tag} is not exact: the measurement environment is broken")
                return row

            record["prepare"] = prepare_candidate(contracts, cand_build, directory, int(config["prepare_max_bytes"]))
            trees = TreeGuard({"candidate build tree": cand_build["cwd"], "baseline build tree": base_build["cwd"],
                               "model directory": contracts.MODEL_DIR})
            measure_started = time.time()
            measure("candidate-warm", cand_build, WARM_CELL, "warm")
            for cell in spec["cells"]:
                for pair in range(spec["pairs"]):
                    order = (("candidate", cand_build), ("baseline", base_build))
                    for arm, rec_build in (order if pair % 2 == 0 else tuple(reversed(order))):
                        measure(arm, rec_build, cell, f"{arm}{pair}")
            record["runs"] = runs
            record["measure_wall_s"] = round(time.time() - measure_started, 1)
            record["swap_growth_gb"] = round(swap_used_gb() - swap_start, 2)
        for artifact in (record.get("prepare") or {}).get("artifacts", []):
            if _sha256_file(Path(cand_build["cwd"]) / artifact["path"]) != artifact["sha256"]:
                raise Refused(f"prepared artifact {artifact['path']} changed during the trial")
        reference = config.get("reference_baseline_medians_s") or {}
        for cell in spec["cells"]:
            cand = [r for r in runs if r["cell"] == cell and r["arm"] == "candidate"]
            base = [r for r in runs if r["cell"] == cell and r["arm"] == "baseline"]
            record["cells"][cell] = cell_summary(cand, base)
            if cell in reference:
                record.setdefault("baseline_vs_reference", {})[cell] = round(
                    record["cells"][cell]["baseline_median_s"] / float(reference[cell]) - 1.0, 5)
        record["all_exact"] = all(r["exact"] for r in runs if r["arm"].startswith("candidate"))
        record["suite_candidate_s"] = sum(v["candidate_median_s"] for v in record["cells"].values())
        record["suite_baseline_s"] = sum(v["baseline_median_s"] for v in record["cells"].values())
        record["suite_change"] = record["suite_candidate_s"] / record["suite_baseline_s"] - 1.0
        record["max_footprint_gb"] = round(max(r["peak_footprint_gb"] for r in runs), 2)
        record["status"] = "measured"
    except Refused as exc:
        record["status"], record["reason"] = "refused", str(exc)
    except MemoryError as exc:
        record["status"], record["reason"] = "memory_abort", str(exc)
    except BaseException as exc:  # noqa: BLE001 -- every outcome is a ledger row
        record["status"], record["reason"] = "error", f"{type(exc).__name__}: {exc}"[:500]
    finally:
        record["wall_s"] = round(time.time() - started, 1)
        # Informational: a tier that runs past the owner's budget is flagged, not failed.
        record["over_budget"] = record["wall_s"] > TIERS[tier]["budget_s"] if tier in TIERS else None
        record["verdict"], decision = decide(tier, record, config["noise"])
        record["reason"] = record["reason"] or decision
        record["evidence"] = str(directory) if directory else None
        append_trial(config, record)
        if directory is not None:
            (directory / "receipt.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
            shutil.rmtree(directory / "build" / "src", ignore_errors=True)
    return record


# --------------------------------------------------------------------------- queue

FIELDS = {"id", "candidate", "tier"}


def parse_request(path: Path) -> dict:
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(descriptor, "rb") as stream:
        raw = stream.read(1025)
    if len(raw) > 1024:
        raise ValueError("request exceeds byte limit")
    request = json.loads(raw)
    if not isinstance(request, dict) or set(request) != FIELDS:
        raise ValueError(f"request must hold exactly {sorted(FIELDS)}")
    if request["id"] != path.stem or not ROUND_RE.fullmatch(request["id"]):
        raise ValueError("request id must be a lowercase token equal to the filename")
    if not COMMIT_RE.fullmatch(str(request["candidate"])):
        raise ValueError("candidate must be a full 40-hex commit")
    if request["tier"] not in TIERS:
        raise ValueError(f"tier must be one of {sorted(TIERS)}")
    return request


def _write(path: Path, body: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(json.dumps(body, indent=1))
    os.replace(temporary, path)


def summary(record: dict) -> dict:
    keys = ("trial", "round", "tier", "candidate_commit", "status", "verdict", "reason", "prepare",
            "baseline_vs_reference", "measure_wall_s", "suite_candidate_s",
            "suite_baseline_s", "suite_change", "all_exact", "max_footprint_gb", "evidence")
    out = {k: record.get(k) for k in keys}
    out["cells"] = {c: {m: v.get(m) for m in ("candidate_median_s", "baseline_median_s", "change", "exact_runs")}
                    for c, v in (record.get("cells") or {}).items()}
    return out


def serve(config_path: Path, until: dt.datetime, poll_seconds: float = 3.0) -> None:
    load_config(config_path)
    for sub in ("requests", "receipts"):
        (QUEUE / sub).mkdir(parents=True, exist_ok=True)
    os.chmod(QUEUE, 0o755)
    with (QUEUE / "service.lock").open("a") as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _write(QUEUE / "status.json", {"status": "running", "pid": os.getpid(), "until": until.isoformat()})
        try:
            while dt.datetime.now(dt.timezone.utc) < until:
                for path in sorted((QUEUE / "requests").glob("*.json")):
                    receipt = QUEUE / "receipts" / path.name
                    if receipt.exists():
                        continue
                    _write(receipt, {"status": "reserved", "reserved_utc": now()})
                    try:
                        request = parse_request(path)
                        record = submit(load_config(config_path), request["candidate"], request["tier"], request["id"])
                        _write(receipt, {"status": "done", "finished_utc": now(), **summary(record)})
                    except Exception as exc:  # noqa: BLE001 -- a bad request must not stop the service
                        _write(receipt, {"status": "rejected", "finished_utc": now(),
                                         "error": f"{type(exc).__name__}: {exc}"[:300]})
                time.sleep(poll_seconds)
        finally:
            _write(QUEUE / "status.json", {"status": "stopped", "pid": os.getpid(), "until": until.isoformat()})


def request(request_id: str, candidate: str, tier: str, wait: bool, timeout_s: float) -> int:
    status = QUEUE / "status.json"
    if not status.is_file() or json.loads(status.read_text()).get("status") != "running":
        print(json.dumps({"status": "no_service", "queue": str(QUEUE)}))
        return 2
    target = QUEUE / "requests" / f"{request_id}.json"
    if target.exists():
        print(json.dumps({"status": "duplicate_id", "request": str(target)}))
        return 3
    _write(target, {"id": request_id, "candidate": candidate, "tier": tier})
    print(json.dumps({"status": "queued", "request": str(target)}), flush=True)
    if not wait:
        return 0
    receipt = QUEUE / "receipts" / f"{request_id}.json"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if receipt.is_file():
            body = json.loads(receipt.read_text())
            if body.get("status") in {"done", "rejected"}:
                print(json.dumps(body, indent=1))
                return 0 if body["status"] == "done" else 1
        time.sleep(10)
    print(json.dumps({"status": "wait_timeout", "receipt": str(receipt)}))
    return 4


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("submit")
    s.add_argument("--candidate", required=True)
    s.add_argument("--tier", choices=sorted(TIERS), required=True)
    s.add_argument("--round", required=True)
    v = sub.add_parser("serve")
    v.add_argument("--until", required=True)
    r = sub.add_parser("request")
    r.add_argument("--id", required=True)
    r.add_argument("--candidate", required=True)
    r.add_argument("--tier", choices=sorted(TIERS), required=True)
    r.add_argument("--wait", action="store_true")
    r.add_argument("--timeout", type=float, default=2 * 3600)
    sub.add_parser("best")
    args = parser.parse_args()
    if args.action == "request":
        return request(args.id, args.candidate, args.tier, args.wait, args.timeout)
    if args.config is None:
        parser.error(f"{args.action} requires --config")
    if args.action == "serve":
        serve(args.config, dt.datetime.fromisoformat(args.until.replace("Z", "+00:00")))
        return 0
    config = load_config(args.config)
    if args.action == "submit":
        record = submit(config, args.candidate, args.tier, args.round)
        print(json.dumps(summary(record), indent=1))
        return 0 if record["status"] == "measured" else 1
    print(json.dumps(best(config), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
