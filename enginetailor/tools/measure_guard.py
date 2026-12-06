"""Measurement-path guard: arm sources, re-entrant output dirs, host checks, run criteria.

Why this exists
---------------
The A/B drivers in this repository (``abba_driver*``, ``ab68_driver`` and the
hand-written scripts around them) each re-implement the same four guards, and the
gaps between those copies cost real device time.  The two expensive ones seen on
2026-11-11..13 were:

* ``--baseline`` accepted a short SHA, the arm child recorded the full ``HEAD``,
  and the comparison failed with ``timed arm source differs`` *after* the arm had
  run.  ``--dry-run`` returned before that check, so it could not catch it.
* ``--out`` was created with ``exist_ok=False``, so a rerun crashed immediately
  and the operator had to invent a new directory by hand.

This module is an opt-in guardrail placed *around* an unchanged driver.  It does
not judge results, rewrite a driver, acquire a device lock or load a model.  It:

1. resolves ``--baseline``/``--candidate`` to full 40-hex commits and substitutes
   them into the command, so the arm comparison sees the same source string;
2. never reuses an output directory silently: a partial/empty one is renamed to
   ``<out>.attempt-<UTC>`` (evidence is preserved, never deleted), a completed
   one is refused unless ``--replace-complete`` is explicit.  A run's real
   receipt in this repository is ``RESULT.md``; ``report.json`` is only the
   A/B-driver convention, and ``META.md`` alone is the pre-registration stage;
3. runs a read-only host preflight (disk, swap, load, thermal, Metal locks,
   CoreML/ANE cache state both under- and over-sized, worktree count) before
   touching the output path;
4. requires a criteria file and stores it, with its SHA-256, in a sidecar
   ``<out>.guard/`` next to the driver's own output directory.

Zero-device by construction: the only subprocesses are git, ``lsof``,
``notifyutil`` and the driver itself.  Nothing here imports MLX/torch or reads
model weights.

Usage
-----
::

    # 1. inspect without running anything
    python -m enginetailor.tools.measure_guard check-arms --repo . \
        --baseline 03f17029 --candidate HEAD

    python -m enginetailor.tools.measure_guard preflight --repo . \
        --cache ~/.cache/enginetailor/clef-ane --min-cache-packages 32

    # Known CoreML/ANE cache roots are scanned by default; --max-cache-gib
    # warns when one root (or their total) gets large.  The two cache switches
    # compose like this, and `max_cache_gib` always judges the known roots alone:
    #
    #   (no switch)                        known roots
    #   --cache X                          known roots + X
    #   --no-default-cache-scan            nothing
    #   --cache X --no-default-cache-scan  X only
    #
    python -m enginetailor.tools.measure_guard preflight --repo . --max-cache-gib 8

    # 2. launch a driver through the guard (the placeholders are substituted)
    python -m enginetailor.tools.measure_guard launch --repo . \
        --out /tmp/band-0511 --baseline 03f17029 \
        --criteria runs/.../META.md -- \
        python3 devlocal/.../abba_driver_grid.py \
            --repo . --baseline {baseline} --out {out} --only-stratum 0-511

Add ``--dry-run`` to ``launch`` to print the resolved command, the out-dir plan
and the host verdict without creating anything.

Exit codes: 0 = pass/ok, 2 = usage, 3 = the guard refused (bad arm, missing
criteria, host gate, unsafe output dir).  A launched driver's own exit code is
returned unchanged; ``128 + signal`` for a signal.

Sidecar format
--------------
``<out>.guard/guard.json`` is written atomically and moves through ``running`` ->
``completed`` / ``failed`` / ``aborted``.  It records the resolved arms, the
substituted argv, the criteria hash, the preflight result and the driver exit
code.  It is a receipt, not an admission decision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

SCHEMA = "enginetailor.measure_guard.v1"
SIDECAR_SUFFIX = ".guard"
# Kept under the old name as well: it was module-level and public before round
# 61, and `DEFAULT_WORKTREE_WARN` is what every other threshold default is
# called.  The value belongs in HostThresholds so that `facts.thresholds` is
# the whole criterion and not most of it.
DEFAULT_WORKTREE_WARN = 20
WORKTREE_WARN = DEFAULT_WORKTREE_WARN

DEFAULT_MIN_DISK_GIB = 15.0
DEFAULT_MAX_SWAP_MIB = 3000.0
DEFAULT_MAX_LOAD = 4.0
DEFAULT_THERMAL_MAX = 0
DEFAULT_ORPHAN_MIN_HOURS = 6.0

# A too-large CoreML/ANE cache is the common real cause of a disk warning: the
# round-56 audit saw 11.39 GiB / 30706 files beside a 12.00 GiB free-disk gate
# that never mentioned it.  Lane caches of 8–15 GiB are common on this host, so
# the upper bound starts where a cache stops being "warm" and starts explaining
# the disk alarm.
DEFAULT_MAX_CACHE_GIB = 8.0

# Glob families, not exact system paths.  Round 56 measured 0.00 GiB in the
# hard-coded Core ML locations while the space sat in lane-named siblings
# (r9_bw 6.28 GiB, apxinf_model-* 1.16 GiB, apxinf-latency-worker-clean 1.21
# GiB): a hard-coded list reports "cache is fine" and is worse than no check.
DEFAULT_CACHE_GLOBS = (
    "~/Library/Caches/apxinf*",
    "~/Library/Caches/r9_*",
    "~/Library/Caches/com.apple.e5rt*",
    "~/Library/Developer/CoreML",
    "~/.cache/enginetailor",
)

_CACHE_ADVICE = (
    "A cache that has grown too large is the common real cause of a disk warning: "
    "read the cache rows before the worktree rows. "
    "缓存过大是磁盘告警的常见真因，先看缓存再看 worktree。"
)

# A glob family still only finds what someone thought to name.  Round 58 measured
# the gap on this host: the families catch r9_bw, apxinf-latency-worker-clean and
# apxinf_model-*, and miss ~/.cache/e9-5c7cb28e at 10.79 GiB (27301 files) --
# larger than any single named root (6.52 GiB) and seven tenths of all 22 of them
# (15.26 GiB) -- because nothing about that name says "cache".  A list finds it
# only after somebody has already been told it exists, so the sweep is opt-in and
# the disk gate names it, because a disk alarm is exactly when it is worth the
# wait.  The cost is 1.8-5.1 s for the whole preflight against a steady 0.36-0.41
# s by default (same day, three runs each, minimum taken): the sweep's half tracks
# file count and page-cache warmth, so treat any single figure here as a date, not
# a constant -- vproj_compile_probe and sdpa_probe were ~1 GiB when this was first
# written and are 0.00 GiB now.
DEFAULT_CACHE_SWEEP_MIN_GIB = 0.5

_CACHE_SWEEP_HINT = (
    "Pass --cache-sweep to also look one level under the cache roots for "
    "directories the glob families do not name (slower: 1.8-5.1 s against 0.4 s here). "
    "磁盘告警时加 --cache-sweep 找名单外的缓存。"
)

DEFAULT_LOCK_PATHS = (
    Path("/tmp/enginetailor-metal.lock"),
    Path.home() / ".cache/enginetailor/metal-measure.lock",
    Path("/tmp/enginetor-metal.lock"),
)

_ETIME = re.compile(r"^(?:(\d+)-)?(?:(\d+):)?(\d+):(\d+)$")

# Command-line shapes of a leftover *experiment* process.  Matched on shape, not
# on a literal command: round 57's two real orphans were
#   `until grep -q "^real" all.log ...; do sleep 15; done`   (M1 Pro)
#   `until [ -s devlocal/.../aa-0.log ]; do sleep 20; done`  (Mac mini)
# A list of literal commands would have caught the first and missed the second,
# which is the F6 mistake (a check that answers wrongly is worse than no check).
_ORPHAN_SHAPES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("experiment-tree", re.compile(r"devlocal|results/abba|/runs/")),
    ("wait-loop", re.compile(r"\b(?:until|while)\b[^\n]{0,400}?\bsleep\b")),
    ("log-follow", re.compile(r"\btail\b[^|;]{0,200}?\s-[A-Za-z]*[fF]\b")),
    ("experiment-driver", re.compile(r"\b(?:abba_\w+|ab68_\w+|arm_child|bench_\w+|\w+_driver)\b")),
)
_ORPHAN_ADVICE = (
    "An orphaned experiment process does not hold the Metal lock and looks like an "
    "ordinary shell in `ps`, so it shows up as \"the environment is dirty\" or \"the "
    "driver/CoreML is broken\" rather than as a lock conflict. Kill it and re-measure "
    "before you restart the host: round 57 went from 1/7 to 6/6 successful Clef runs "
    "after `kill` on one 58-hour wait loop. Inspect with "
    "`ps -Ao pid,etime,command | sort -k2 -r | head`."
)

_FULL_SHA = re.compile(r"^[0-9a-f]{40}$")
_PLACEHOLDER = re.compile(r"\{[a-z_]+\}")
_CRITERIA_HEADING = re.compile(
    r"(?mi)^#{1,6}\s+.*?(判据|验收|标准|criteria|acceptance|decision).*$"
)


class GuardError(RuntimeError):
    """The guard refuses the run, or a required fact cannot be read."""


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #


def _iso(moment: datetime | None = None) -> str:
    return (moment or datetime.now(timezone.utc)).isoformat(timespec="seconds")


def _command(argv: Sequence[str], timeout: float = 20.0, cwd: str | Path | None = None) -> str | None:
    """Return stdout of a successful command; ``None`` on any failure."""
    try:
        proc = subprocess.run(
            list(argv), capture_output=True, text=True, timeout=timeout, cwd=cwd
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write JSON atomically so a killed guard never leaves half a receipt."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=str(target.parent), prefix=target.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, target)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return target


def _nearest_existing(path: str | Path) -> Path:
    candidate = Path(path).expanduser()
    try:
        candidate = candidate.resolve()
    except OSError:
        pass
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


# --------------------------------------------------------------------------- #
# 1. arm sources: resolve to the full SHA the arm child will record
# --------------------------------------------------------------------------- #


def resolve_commit(repo: str | Path, ref: str) -> str:
    """Resolve any revision to the full 40-hex commit the child records.

    A short SHA is accepted when it is unambiguous; the returned value is always
    the full SHA, which is what must be compared with the arm's recorded source.
    """
    text = (ref or "").strip()
    if not text:
        raise GuardError("empty revision; pass a commit SHA or ref")
    if text.startswith("-"):
        raise GuardError(f"refusing an option-looking revision: {text!r}")
    repo_path = Path(repo).expanduser()
    argv = ["git", "-C", str(repo_path), "rev-parse", "--verify", "--quiet", f"{text}^{{commit}}"]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GuardError(f"cannot run git in {repo_path}: {exc}") from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip() or "not found"
        raise GuardError(
            f"cannot resolve {text!r} to a commit in {repo_path}: {detail}. "
            "Pass a full 40-hex SHA; a short SHA is only safe when it is resolved "
            "before the driver starts (this is the 'timed arm source differs' bug)."
        )
    commit = proc.stdout.strip().lower()
    if not _FULL_SHA.fullmatch(commit):
        raise GuardError(f"git returned a non-canonical commit for {text!r}: {commit!r}")
    return commit


def check_arms(
    repo: str | Path,
    baseline: str,
    candidate: str | None = None,
    *,
    require_distinct: bool = True,
) -> dict[str, Any]:
    """Resolve both arms and report what will be passed to the driver."""
    base = resolve_commit(repo, baseline)
    candidate_input = candidate or "HEAD"
    cand = resolve_commit(repo, candidate_input)
    errors: list[str] = []
    if require_distinct and base == cand:
        errors.append(
            f"baseline and candidate both resolve to {base}; an A/B run needs two different commits"
        )

    def describe(value: str, commit: str) -> dict[str, Any]:
        stripped = value.strip()
        short_input = bool(re.fullmatch(r"[0-9a-fA-F]{4,39}", stripped))
        return {
            "input": value,
            "commit": commit,
            "short": commit[:12],
            "resolved_from_short": short_input and stripped.lower() != commit,
        }

    return {
        "ok": not errors,
        "schema": SCHEMA,
        "repo": str(Path(repo).expanduser().resolve()),
        "baseline": describe(baseline, base),
        "candidate": describe(candidate_input, cand),
        "errors": errors,
    }


# --------------------------------------------------------------------------- #
# 2. output directories: never overwrite, never delete; make reruns re-entrant
# --------------------------------------------------------------------------- #


def out_sidecar(out: str | Path) -> Path:
    """The guard receipt lives beside the driver's output, not inside it."""
    return Path(str(out).rstrip("/") + SIDECAR_SUFFIX)


def _guard_out_path(out: str | Path, repo: str | Path | None) -> Path:
    raw = Path(out).expanduser()
    if raw.is_symlink():
        raise GuardError(f"refusing a symlinked --out path: {raw}")
    target = raw.resolve()
    if target == Path(target.anchor):
        raise GuardError(f"refusing the filesystem root as --out: {target}")
    if target == Path.home().resolve():
        raise GuardError(f"refusing the home directory as --out: {target}")
    protected = [Path.cwd().resolve()]
    if repo is not None:
        protected.append(Path(repo).expanduser().resolve())
    for path in protected:
        if target == path or path.is_relative_to(target):
            raise GuardError(
                f"refusing to touch {target}: it contains {path}; choose a fresh run directory"
            )
    return target


def _read_guard(sidecar: Path) -> dict[str, Any] | None:
    path = sidecar / "guard.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def classify_out(out: str | Path) -> dict[str, Any]:
    """Classify an output directory without changing it.

    ``complete`` means the run already wrote its conclusion: a valid
    ``report.json``, a ``RESULT.md``, or a guard sidecar recording a clean exit.
    ``RESULT.md`` is this repository's real receipt (356 of them versus 0
    ``report.json`` on 2026-11-14), so a finished ``runs/<slug>/`` is refused
    instead of silently renamed.  ``META.md`` alone is the pre-registration
    stage, not a finished run: that directory stays ``partial``.

    ``absent``/``empty``/``partial``/``sidecar_only`` are rerunnable (the guard
    quarantines them), ``complete`` is refused unless ``--replace-complete`` is
    explicit, and ``blocked`` is never touched.
    """
    out_path = Path(out).expanduser()
    sidecar = out_sidecar(out_path)
    info: dict[str, Any] = {
        "out": str(out_path),
        "sidecar": str(sidecar),
        "out_exists": out_path.exists(),
        "sidecar_exists": sidecar.exists(),
        "kind": "absent",
        "entries": 0,
        "report_present": False,
        "report_valid": False,
        "result_md_present": False,
        "meta_md_present": False,
        "guard_state": None,
        "errors": [],
        "warnings": [],
    }
    guard = _read_guard(sidecar) if sidecar.is_dir() else None
    if guard is not None:
        info["guard_state"] = guard.get("state")

    if out_path.is_symlink():
        info["kind"] = "blocked"
        info["errors"].append("output path is a symlink")
        return info
    if not out_path.exists():
        info["kind"] = "sidecar_only" if info["sidecar_exists"] else "absent"
        if info["kind"] == "sidecar_only":
            info["warnings"].append("guard sidecar exists without an output directory")
        return info
    if not out_path.is_dir():
        info["kind"] = "blocked"
        info["errors"].append("output path exists and is not a directory")
        return info

    try:
        entries = list(out_path.iterdir())
    except OSError as exc:
        info["kind"] = "blocked"
        info["errors"].append(f"cannot list output directory: {exc}")
        return info
    info["entries"] = len(entries)

    report = out_path / "report.json"
    if report.is_file():
        info["report_present"] = True
        try:
            payload = json.loads(report.read_text(encoding="utf-8"))
            info["report_valid"] = isinstance(payload, dict)
            if not info["report_valid"]:
                info["warnings"].append("report.json is not a JSON object")
        except (OSError, ValueError):
            info["warnings"].append("report.json exists but is not valid JSON")
    info["result_md_present"] = (out_path / "RESULT.md").is_file()
    info["meta_md_present"] = (out_path / "META.md").is_file()

    if info["report_valid"]:
        info["kind"] = "complete"
    elif info["guard_state"] == "completed" and guard is not None and guard.get("exit_code") == 0:
        info["kind"] = "complete"
    elif info["result_md_present"]:
        info["kind"] = "complete"
    elif not entries:
        info["kind"] = "empty"
    else:
        info["kind"] = "partial"
    return info


def _quarantine_name(path: Path, moment: datetime) -> Path:
    stamp = moment.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = path.with_name(f"{path.name}.attempt-{stamp}")
    candidate = base
    index = 1
    while candidate.exists() or candidate.is_symlink():
        candidate = base.with_name(f"{base.name}-{index}")
        index += 1
    return candidate


def quarantine_path(path: str | Path, *, moment: datetime | None = None) -> Path:
    """Rename one path out of the way.  Never deletes or overwrites evidence."""
    source = Path(path).expanduser()
    target = _quarantine_name(source, moment or datetime.now(timezone.utc))
    source.rename(target)
    return target


def prepare_out(
    out: str | Path,
    *,
    repo: str | Path | None = None,
    replace_complete: bool = False,
    moment: datetime | None = None,
) -> dict[str, Any]:
    """Make ``out`` usable for a fresh driver invocation.

    Returns ``action`` = ``use`` when nothing existed, or ``quarantined`` with the
    moved paths.  A completed run is never touched without ``replace_complete``.
    """
    out_path = _guard_out_path(out, repo)
    info = classify_out(out_path)
    if info["kind"] == "blocked":
        raise GuardError("; ".join(info["errors"]) or f"output path is not usable: {out_path}")
    if info["kind"] == "complete" and not replace_complete:
        raise GuardError(
            f"output directory already holds a completed run: {out_path}. "
            "Choose a new --out, or pass --replace-complete to quarantine it (evidence is "
            "renamed, never deleted)."
        )
    moved: list[dict[str, str]] = []
    for path in (out_path, out_sidecar(out_path)):
        if path.exists() or path.is_symlink():
            if path.is_symlink():
                raise GuardError(f"refusing to quarantine a symlink: {path}")
            target = quarantine_path(path, moment=moment)
            moved.append({"from": str(path), "to": str(target)})
    return {
        "ok": True,
        "action": "quarantined" if moved else "use",
        "kind": info["kind"],
        "out": str(out_path),
        "sidecar": str(out_sidecar(out_path)),
        "quarantined": moved,
        "warnings": info["warnings"],
    }


# --------------------------------------------------------------------------- #
# 3. host / cache / worktree preflight
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class HostThresholds:
    min_disk_gib: float = DEFAULT_MIN_DISK_GIB
    max_swap_mib: float = DEFAULT_MAX_SWAP_MIB
    max_load: float = DEFAULT_MAX_LOAD
    thermal_max: int = DEFAULT_THERMAL_MAX
    min_cache_gib: float = 0.0
    min_cache_packages: int = 0
    max_cache_gib: float = DEFAULT_MAX_CACHE_GIB
    cache_sweep_min_gib: float = DEFAULT_CACHE_SWEEP_MIN_GIB
    max_worktrees: int | None = None
    worktree_warn: int = DEFAULT_WORKTREE_WARN
    orphan_min_hours: float = DEFAULT_ORPHAN_MIN_HOURS


def disk_free_gib(path: str | Path = ".") -> float | None:
    try:
        stat = os.statvfs(str(_nearest_existing(path)))
    except OSError:
        return None
    return stat.f_bavail * stat.f_frsize / 2 ** 30


def parse_swap_used_mib(text: str | None) -> float | None:
    match = re.search(r"used\s*=\s*([\d.]+)([MG])", text or "")
    if not match:
        return None
    value = float(match.group(1))
    return value * 1024.0 if match.group(2) == "G" else value


def swap_used_mib() -> float | None:
    parsed = parse_swap_used_mib(_command(["/usr/sbin/sysctl", "-n", "vm.swapusage"]))
    if parsed is not None:
        return parsed
    parsed = parse_swap_used_mib(_command(["sysctl", "-n", "vm.swapusage"]))
    if parsed is not None:
        return parsed
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    total = re.search(r"^SwapTotal:\s+(\d+)\s+kB", text, re.MULTILINE)
    free = re.search(r"^SwapFree:\s+(\d+)\s+kB", text, re.MULTILINE)
    if not total or not free:
        return None
    return max(0, int(total.group(1)) - int(free.group(1))) / 1024.0


def load1() -> float | None:
    try:
        return float(os.getloadavg()[0])
    except (OSError, AttributeError):
        return None


def thermal_pressure() -> int | None:
    if sys.platform != "darwin":
        return None
    out = _command(["/usr/bin/notifyutil", "-g", "com.apple.system.thermalpressurelevel"])
    if out is None:
        out = _command(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"])
    match = re.search(r"(\d+)\s*$", out or "")
    return int(match.group(1)) if match else None


def lock_holders(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    """Read-only Metal-lock holders.  ``None`` holders means lsof could not answer."""
    rows: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw).expanduser()
        holders: list[int] | None = []
        if path.exists():
            tool = "/usr/sbin/lsof" if Path("/usr/sbin/lsof").exists() else shutil.which("lsof")
            if tool is None:
                holders = None
            else:
                try:
                    proc = subprocess.run(
                        [tool, "-t", str(path)], capture_output=True, text=True, timeout=10
                    )
                except (OSError, subprocess.TimeoutExpired):
                    proc = None
                if proc is None or proc.returncode not in (0, 1):
                    holders = None
                else:
                    holders = [int(item) for item in proc.stdout.split() if item.isdigit()]
        rows.append({"path": str(path), "exists": path.exists(), "holder_pids": holders})
    return rows


def cache_state(path: str | Path) -> dict[str, Any]:
    """Size and package count of a CoreML/ANE cache directory (read-only)."""
    root = Path(path).expanduser()
    row: dict[str, Any] = {
        "path": str(root),
        "exists": root.is_dir(),
        "bytes": 0,
        "gib": 0.0,
        "files": 0,
        "mlpackage": 0,
        "mlmodelc": 0,
        "packages": 0,
    }
    if not row["exists"]:
        return row
    total = 0
    files = 0
    mlpackage = 0
    mlmodelc = 0
    for directory, dirnames, filenames in os.walk(root):
        if Path(directory) == root:
            mlpackage += sum(1 for name in dirnames if name.endswith(".mlpackage"))
            mlmodelc += sum(1 for name in dirnames if name.endswith(".mlmodelc"))
        for name in filenames:
            try:
                total += (Path(directory) / name).stat().st_size
            except OSError:
                continue
            files += 1
    row.update({"bytes": total, "gib": total / 2 ** 30, "files": files,
                "mlpackage": mlpackage, "mlmodelc": mlmodelc,
                "packages": mlpackage + mlmodelc})
    return row


def default_cache_paths() -> list[Path]:
    """Known CoreML/ANE cache roots, expanding the lane-named glob families.

    Exact system paths are not enough: round 56 measured 0.00 GiB in the
    hard-coded Core ML locations while 8+ GiB sat in ``r9_*``/``apxinf_*``
    siblings that the lanes created.  The families are globbed so a new lane
    cache is discovered without editing this list.
    """
    found: dict[Path, None] = {}
    for pattern in DEFAULT_CACHE_GLOBS:
        raw = Path(pattern).expanduser()
        text = str(raw)
        if any(ch in text for ch in "*?["):
            for match in sorted(raw.parent.glob(raw.name)):
                found.setdefault(match, None)
        else:
            found.setdefault(raw, None)
    paths = list(found)
    # A glob family can match both a parent cache and its lane children (for
    # example an ``apxinf`` parent holding ``apxinf-*``).  Keep the children so
    # the rows stay per lane and the total is not counted twice.
    return [path for path in paths
            if not any(other != path and other.is_relative_to(path) for other in paths)]


def cache_sweep_paths(min_gib: float = DEFAULT_CACHE_SWEEP_MIN_GIB) -> list[Path]:
    """Sizeable cache directories the glob families do not name.

    One level under each family's parent, keeping only directories at or above
    ``min_gib`` that ``default_cache_paths`` has not already claimed.  This is
    the question a list cannot answer -- round 58's disk alarm was chased to
    worktrees first, and the largest cache on the host (``~/.cache/e9-5c7cb28e``,
    10.79 GiB of mflux / qwen-mlx weights) is bigger than any named root under a
    name that says nothing about caching.

    Opt-in: it walks every sibling.  Measured here the same day, three runs each,
    minimum taken: 1.8-5.1 s for the whole preflight against 0.36-0.41 s without
    it.  The spread is page-cache warmth and file count, not noise in the check.
    """
    known = set(default_cache_paths())
    parents: dict[Path, None] = {}
    for pattern in DEFAULT_CACHE_GLOBS:
        raw = Path(pattern).expanduser()
        parents.setdefault(raw.parent if any(ch in str(raw) for ch in "*?[") else raw.parent, None)

    found: list[Path] = []
    for parent in parents:
        if not parent.is_dir():
            continue
        try:
            children = sorted(parent.iterdir())
        except OSError:
            continue
        for child in children:
            if not child.is_dir() or child in known or child in found:
                continue
            if any(child.is_relative_to(path) for path in known):
                continue
            if cache_state(child)["gib"] >= min_gib:
                found.append(child)
    return found


def parse_worktree_list(text: str | None) -> list[str]:
    return [line[len("worktree "):].strip() for line in (text or "").splitlines()
            if line.startswith("worktree ")]


def worktree_report(repo: str | Path = ".") -> dict[str, Any]:
    repo_path = Path(repo).expanduser()
    out = _command(["git", "-C", str(repo_path), "worktree", "list", "--porcelain"])
    if out is None:
        return {"count": None, "paths": [], "error": f"git worktree list failed in {repo_path}"}
    paths = parse_worktree_list(out)
    return {"count": len(paths), "paths": paths, "error": None}


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _window(command: str, start: int, before: int = 24, span: int = 140) -> str:
    """The slice of a command around the match, so a human recognises their own loop.

    A wrapped shell puts a long boilerplate prefix (sourced snapshot, `setopt`,
    `unalias`) ahead of the interesting part, so a head-truncated command line can
    be 160 characters of preamble with the `until ... sleep` loop cut off.  The
    warning is only useful if the matched fragment is in it.
    """
    head = max(0, start - before)
    fragment = command[head:head + span]
    return ("..." if head else "") + fragment + ("..." if head + span < len(command) else "")


def parse_etime(text: str | None) -> float | None:
    """Seconds from one ``ps`` ELAPSED field: ``[[DD-]HH:]MM:SS``.

    All three widths occur on a live host at once (a 2026-11-13 sample of this
    Mac mini: 239 rows ``DD-HH:MM:SS``, 124 ``HH:MM:SS``, 36 ``MM:SS``), so a
    parser that only understands the long form silently scores a two-day process
    as unparseable and the check reports nothing.
    """
    match = _ETIME.match((text or "").strip())
    if not match:
        return None
    days, hours, minutes, seconds = (int(part) if part else 0 for part in match.groups())
    return days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds


def parse_process_table(text: str | None) -> list[dict[str, Any]]:
    """Parse ``ps -Ao pid,ppid,etime,command`` into rows; unreadable lines are dropped."""
    rows: list[dict[str, Any]] = []
    for line in (text or "").splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4:
            continue
        pid, ppid, etime, command = parts
        elapsed = parse_etime(etime)
        if elapsed is None or not pid.isdigit() or not ppid.isdigit():
            continue
        rows.append({"pid": int(pid), "ppid": int(ppid), "etime": etime,
                     "elapsed_seconds": elapsed, "command": command})
    return rows


def _ancestor_pids(rows: Sequence[Mapping[str, Any]], pid: int) -> set[int]:
    """``pid`` and every parent above it, so the scan never reports itself."""
    parents = {int(row["pid"]): int(row["ppid"]) for row in rows}
    chain = {pid}
    current = pid
    for _ in range(64):
        parent = parents.get(current)
        if parent is None or parent in chain or parent <= 0:
            break
        chain.add(parent)
        current = parent
    return chain


def orphan_processes(
    *,
    min_hours: float = DEFAULT_ORPHAN_MIN_HOURS,
    table: str | None = None,
    self_pid: int | None = None,
) -> dict[str, Any]:
    """Long-lived processes that look like a leftover experiment.  Read-only.

    Advisory by design: the result feeds ``warnings``, never ``failures``.  A
    stale wait loop is a thing to kill and re-measure, not grounds to refuse a
    run, and a false positive must never block a lane.
    """
    text = table if table is not None else _command(
        ["/bin/ps", "-Ao", "pid,ppid,etime,command"], timeout=20.0)
    if text is None:
        text = _command(["ps", "-Ao", "pid,ppid,etime,command"], timeout=20.0)
    if text is None:
        return {"error": "process table is unavailable", "min_hours": min_hours,
                "scanned": 0, "suspects": []}

    rows = parse_process_table(text)
    skip = _ancestor_pids(rows, self_pid if self_pid is not None else os.getpid())
    floor = max(0.0, min_hours) * 3600.0
    suspects: list[dict[str, Any]] = []
    for row in rows:
        if row["pid"] in skip or row["elapsed_seconds"] < floor:
            continue
        command = row["command"]
        shapes, hits = [], []
        for name, pattern in _ORPHAN_SHAPES:
            found = pattern.search(command)
            if found:
                shapes.append(name)
                hits.append(found.start())
        if not shapes:
            continue
        suspects.append({
            "pid": row["pid"],
            "ppid": row["ppid"],
            "etime": row["etime"],
            "elapsed_hours": round(row["elapsed_seconds"] / 3600.0, 2),
            "shapes": shapes,
            "command": _clip(command, 160),
            "matched": _window(command, min(hits)),
        })
    suspects.sort(key=lambda row: row["elapsed_hours"], reverse=True)
    return {"error": None, "min_hours": min_hours, "scanned": len(rows), "suspects": suspects}


def preflight(
    *,
    repo: str | Path = ".",
    disk_path: str | Path = ".",
    thresholds: HostThresholds | None = None,
    caches: Iterable[str | Path] = (),
    scan_default_caches: bool = True,
    cache_sweep: bool = False,
    lock_paths: Iterable[str | Path] = DEFAULT_LOCK_PATHS,
    load: float | None = None,
    scan_processes: bool = True,
    process_table: str | None = None,
) -> dict[str, Any]:
    """Read-only host gate.  Never loads a model and never takes a device lock."""
    limits = thresholds or HostThresholds()
    failures: list[str] = []
    warnings: list[str] = []

    disk_root = _nearest_existing(disk_path)
    disk = disk_free_gib(disk_root)
    if disk is None:
        failures.append(f"cannot read free disk for {disk_root}")
    elif disk < limits.min_disk_gib:
        failures.append(
            f"free disk {disk:.2f} GiB < {limits.min_disk_gib:.2f} GiB at {disk_root}. "
            + _CACHE_SWEEP_HINT
        )

    swap = swap_used_mib()
    if swap is None:
        warnings.append("swap usage is unavailable")
    elif swap > limits.max_swap_mib:
        failures.append(f"swap used {swap:.0f} MiB > {limits.max_swap_mib:.0f} MiB")

    current_load = load if load is not None else load1()
    if current_load is None:
        warnings.append("1-min load is unavailable")
    elif current_load >= limits.max_load:
        failures.append(f"1-min load {current_load:.2f} >= {limits.max_load:.2f}")

    thermal = thermal_pressure()
    if thermal is None:
        if sys.platform == "darwin":
            warnings.append("thermal pressure is unavailable")
    elif thermal > limits.thermal_max:
        failures.append(f"thermal pressure {thermal} > {limits.thermal_max}")

    locks = lock_holders(lock_paths)
    for row in locks:
        if row["holder_pids"]:
            failures.append(
                f"Metal lock {row['path']} is held by pid(s) {row['holder_pids']}"
            )
        elif row["exists"] and row["holder_pids"] is None:
            warnings.append(f"cannot determine holders of {row['path']}")

    explicit_caches = [Path(cache).expanduser() for cache in caches]
    cache_paths: list[Path] = list(explicit_caches)
    # The known roots are a property of the host, not of this invocation, so
    # `--cache` must not be able to remove one.  Round 60 measured the old
    # suppression: `--cache ~/Library/Caches` (a path this tool's own docs
    # recommend) dropped 20 lane roots from the rows entirely, taking their
    # per-root warnings and the whole known-roots total with them.  Dedup is
    # therefore on the exact path only -- an explicit ancestor is an extra row,
    # not a replacement.  It costs one extra walk of a directory the caller
    # asked for by name.
    known_roots: set[Path] = set()
    if scan_default_caches:
        for path in default_cache_paths():
            known_roots.add(path)
            if path not in cache_paths:
                cache_paths.append(path)
    # D3, round 64: `--cache` used to delete sweep rows.  Any swept path under an
    # explicit one was dropped with `continue`, so `--cache ~/.cache` -- a path
    # this tool's own docs recommend -- took 2 of 3 sweep rows off the report
    # (5.84 GiB of attribution) and moved the sweep's own total from 7.32 to
    # 1.48 GiB on this host, while a `--cache` to an unrelated path changed
    # nothing.  The bytes were still reported inside the 12.74 GiB ancestor row;
    # what vanished was any statement of what they are called.
    #
    # Same rule rounds 59/60 settled for the criterion, applied to the sweep's
    # own output: what a row IS decides what it belongs to, not how it got here.
    # "Found by the sweep, outside the known globs" is a property of the host, so
    # it survives whatever `--cache` happens to name.  An absorbed row therefore
    # stays, and says `absorbed_by` so a reader never adds it to the ancestor's
    # size by accident -- a row that is covered twice is reported twice and
    # labelled, never dropped once.
    swept: set[Path] = set()
    absorbed_by: dict[Path, Path] = {}
    if cache_sweep:
        for path in cache_sweep_paths(limits.cache_sweep_min_gib):
            for seen in explicit_caches:
                if path != seen and path.is_relative_to(seen):
                    absorbed_by[path] = seen
                    break
            swept.add(path)
            if path not in cache_paths:
                cache_paths.append(path)

    cache_rows: list[dict[str, Any]] = []
    cache_oversize = False
    extra_oversize = False
    for index, cache in enumerate(cache_paths):
        row = dict(cache_state(cache))
        if index < len(explicit_caches):
            row["source"] = "explicit"
        else:
            row["source"] = "sweep" if Path(cache) in swept else "default"
        # `source` is where the row came from; `known_root` is whether it counts
        # toward the criterion.  They are not the same question: `--cache` may
        # name a known root (counts, deduped to one row) or anything else at all
        # (reported, never folded into the known-roots total).
        row["known_root"] = cache in known_roots
        # `source` is where the row entered; `swept` is whether the sweep found
        # it.  They used to be the same answer, which is why naming a path on the
        # command line could erase the sweep's view of it.  A row can now be both
        # (`--cache` naming exactly what the sweep found): one row, both facts.
        row["swept"] = cache in swept
        row["absorbed_by"] = str(absorbed_by[cache]) if cache in absorbed_by else None
        cache_rows.append(row)
        if row["source"] == "explicit":
            if not row["exists"]:
                failures.append(f"cache path is missing: {row['path']}")
                continue
            if limits.min_cache_gib > 0 and row["gib"] < limits.min_cache_gib:
                failures.append(
                    f"cache {row['path']} is {row['gib']:.2f} GiB < {limits.min_cache_gib:.2f} GiB"
                )
            if limits.min_cache_packages > 0 and row["packages"] < limits.min_cache_packages:
                failures.append(
                    f"cache {row['path']} has {row['packages']} package(s) < "
                    f"{limits.min_cache_packages} required"
                )
            if row["packages"] == 0:
                warnings.append(f"cache {row['path']} contains no .mlpackage/.mlmodelc bundles")
        if not row["exists"]:
            continue
        if limits.max_cache_gib > 0 and row["gib"] >= limits.max_cache_gib:
            note = ""
            if row["source"] == "explicit" and not row["known_root"]:
                note = (" -- not a known cache root, so it is reported on its own "
                        "and not counted in the known cache roots total")
            warnings.append(
                f"cache {row['path']} is {row['gib']:.2f} GiB ({row['files']} files) "
                f">= max_cache_gib {limits.max_cache_gib:.2f} GiB{note}"
            )
            # Only a known root may set the flag the known-roots total is judged
            # by.  Round 59 fixed this for swept rows; round 60 measured the same
            # hole through `--cache`: an oversize explicit path silenced the
            # criterion line for rows it does not even cover.
            if row["known_root"]:
                cache_oversize = True
            else:
                extra_oversize = True

    for row in cache_rows:
        if row["swept"] and row["exists"]:
            note = ""
            if row["absorbed_by"]:
                note = (f"; it also sits inside {row['absorbed_by']}, which you named "
                        "with --cache, so these bytes appear in that row too -- "
                        "do not add the two together")
            warnings.append(
                f"cache {row['path']} is {row['gib']:.2f} GiB ({row['files']} files) "
                f"and is not named by the known cache globs{note}"
            )

    # "known cache roots total" has to be the total of the known roots.  Round 59
    # measured it counting the swept rows too (18.16 GiB against 15.26 GiB on this
    # host), which made the name false and, worse, made --cache-sweep move the
    # criterion rather than only add information: the same host could pass
    # max_cache_gib by default and fail it with the diagnostic switch on.  A
    # criterion that moves with how you measured it is not a criterion.  A swept
    # root over the limit also suppressed this warning through the shared oversize
    # flag, silencing the total for rows the switch does not even cover.
    #
    # Round 60 found `--cache` doing the same thing through a different door, so
    # membership is now decided by `known_root` rather than by how the row was
    # produced: a `--cache` path that is a known root counts (deduped to one
    # row), and one that is not is reported without ever entering this total.
    #
    # Round 62 (D2): a switch that turned the scan off is not a measurement of
    # zero.  `--no-default-cache-scan` used to report this total as 0.00, which
    # reads exactly like "the default roots were scanned and really hold
    # nothing", so an auditor could conclude "the caches are clean" when nothing
    # had been measured.  The total is `None` (JSON null) whenever the default
    # scan did not run; `cache_default_scan: false` stays as the side-evidence,
    # and an explicit `--cache` row still carries its own size in
    # `facts.caches`.  The criterion below must skip a null total explicitly:
    # `None >= x` raises, and coercing it to 0 would forge an "under the limit"
    # verdict -- "not measured" and "did not exceed" have to stay distinct.
    named_rows = [row for row in cache_rows if row["known_root"]]
    sweep_rows = [row for row in cache_rows if row["swept"] and row["exists"]]
    if scan_default_caches:
        named_total_gib: float | None = sum(row["gib"] for row in named_rows)
        named_total_files: int | None = sum(row["files"] for row in named_rows)
    else:
        named_total_gib = None
        named_total_files = None
    named_existing_dirs = sum(1 for row in named_rows if row["exists"])
    # Round 63: the third door into the hole round 62 closed for the known-roots
    # total.  `--cache-sweep` is off by default, and these two reported 0 when it
    # was off -- the same reading as a sweep that ran and found nothing outside
    # the globs.  It was worse than D2 was: `named_total_*` at least had
    # `cache_default_scan` beside it, while `facts` carried no field at all that
    # said whether the sweep had run, so there was nothing to decode the 0 with.
    # Same rule as D2, not a new one: unmeasured is None, and a sweep that ran
    # and found nothing still reports 0.0, because that is a measurement.
    if cache_sweep:
        sweep_extra_gib: float | None = sum(row["gib"] for row in sweep_rows)
        sweep_extra_files: int | None = sum(row["files"] for row in sweep_rows)
    else:
        sweep_extra_gib = None
        sweep_extra_files = None
    if (named_total_gib is not None and limits.max_cache_gib > 0
            and named_total_gib >= limits.max_cache_gib and not cache_oversize):
        warnings.append(
            f"known cache roots total {named_total_gib:.2f} GiB "
            f"({named_total_files} files, {named_existing_dirs} existing dir(s)) "
            f">= max_cache_gib {limits.max_cache_gib:.2f} GiB"
        )
        cache_oversize = True
    # `sweep_rows` is non-empty only when the sweep ran, so the totals are not
    # None here; the assert states that rather than leaving the reader to prove
    # it, because a format of None raises at the worst possible moment.
    if sweep_rows:
        assert sweep_extra_gib is not None and sweep_extra_files is not None
        warnings.append(
            f"caches outside the known globs total {sweep_extra_gib:.2f} GiB "
            f"({sweep_extra_files} files, {len(sweep_rows)} dir(s)); "
            "information only -- not counted in the known cache roots total "
            "and not judged against max_cache_gib"
        )
    if cache_oversize or extra_oversize:
        warnings.append(_CACHE_ADVICE)

    worktrees = worktree_report(repo)
    if worktrees["count"] is None:
        warnings.append(worktrees["error"] or "worktree count is unavailable")
    elif limits.max_worktrees is not None and worktrees["count"] > limits.max_worktrees:
        failures.append(
            f"{worktrees['count']} worktrees > {limits.max_worktrees}; prune with "
            "`bash scripts/prune-merged-worktrees.sh --older-than=2` (dry-run first, "
            "then --apply)"
        )
    elif worktrees["count"] > limits.worktree_warn:
        warnings.append(
            f"{worktrees['count']} worktrees on disk; `git worktree add` can hang when this "
            "grows. Next: `bash scripts/prune-merged-worktrees.sh --older-than=2` "
            "(dry-run; review, then add --apply). A clean merged worktree is safe to "
            "remove; a dirty one holds unarchived dev evidence and must be kept."
        )

    orphans: dict[str, Any] = {"error": "not scanned", "min_hours": limits.orphan_min_hours,
                               "scanned": 0, "suspects": []}
    if scan_processes:
        orphans = orphan_processes(min_hours=limits.orphan_min_hours, table=process_table)
        if orphans["error"]:
            warnings.append(orphans["error"])
        elif orphans["suspects"]:
            for row in orphans["suspects"]:
                warnings.append(
                    f"pid {row['pid']} has been alive {row['etime']} "
                    f"({row['elapsed_hours']:.1f} h, shape: {', '.join(row['shapes'])}): "
                    f"{row['matched']}"
                )
            warnings.append(_ORPHAN_ADVICE)

    return {
        "ok": not failures,
        "schema": SCHEMA,
        "checked_at": _iso(),
        "failures": failures,
        "warnings": warnings,
        "facts": {
            "repo": str(Path(repo).expanduser().resolve()),
            "disk_path": str(disk_root),
            "disk_free_gib": disk,
            "swap_used_mib": swap,
            "load1": current_load,
            "thermal_pressure": thermal,
            "metal_locks": locks,
            "caches": cache_rows,
            # Named one way each: `named_*` is what max_cache_gib judges,
            # `sweep_extra_*` is information.  The old `cache_total_*` keys are
            # gone rather than kept as aliases -- a stale reader should break
            # loudly, not quietly read a number that changed meaning.
            #
            # Both pairs are null when their scan did not run and a number
            # (possibly 0.0) when it did: `named_total_*` keys off
            # `cache_default_scan`, `sweep_extra_*` off `cache_sweep`.  Readers
            # branch on null rather than coerce it; see the criterion above.
            "named_total_gib": named_total_gib,
            "named_total_files": named_total_files,
            "sweep_extra_gib": sweep_extra_gib,
            "sweep_extra_files": sweep_extra_files,
            "cache_default_scan": scan_default_caches,
            # Each scan declares itself next to the totals it feeds, so a reader
            # never has to infer from a number whether it is a measurement.
            "cache_sweep": cache_sweep,
            "worktrees": worktrees,
            "orphan_processes": orphans,
        },
        "thresholds": asdict(limits),
    }


# --------------------------------------------------------------------------- #
# 4. criteria: make "what decides this run?" a file the guard checks
# --------------------------------------------------------------------------- #


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict, set)):
        return bool(value)
    return True


def validate_criteria(path: str | Path) -> dict[str, Any]:
    """Check that a run has a machine-locatable decision rule, not a memory.

    JSON: requires non-empty ``metric`` and ``decision_rule`` keys.
    Markdown/text: requires a non-empty section under a 判据 / criteria /
    acceptance / decision heading.  This is a presence and shape check, not a
    semantic match against the driver's arguments.
    """
    target = Path(path).expanduser().resolve()
    result: dict[str, Any] = {
        "ok": False,
        "path": str(target),
        "exists": target.exists(),
        "format": None,
        "sha256": None,
        "bytes": 0,
        "sections": [],
        "errors": [],
    }
    if not target.exists():
        result["errors"].append(f"criteria file is missing: {target}")
        return result
    if not target.is_file():
        result["errors"].append(f"criteria path is not a file: {target}")
        return result
    try:
        data = target.read_bytes()
    except OSError as exc:
        result["errors"].append(f"cannot read criteria file: {exc}")
        return result
    result["bytes"] = len(data)
    result["sha256"] = hashlib.sha256(data).hexdigest()
    if not data.strip():
        result["errors"].append("criteria file is empty")
        return result
    text = data.decode("utf-8", errors="replace")

    if target.suffix.lower() == ".json":
        try:
            payload = json.loads(text)
        except ValueError as exc:
            result["errors"].append(f"criteria JSON is invalid: {exc}")
            return result
        if not isinstance(payload, dict):
            result["errors"].append("criteria JSON must be an object")
            return result
        for key in ("metric", "decision_rule"):
            if not _nonempty(payload.get(key)):
                result["errors"].append(f"criteria JSON needs a non-empty {key!r}")
        if not result["errors"]:
            result["ok"] = True
            result["format"] = "json"
        return result

    sections: list[str] = []
    for match in _CRITERIA_HEADING.finditer(text):
        start = match.end()
        following = re.search(r"(?m)^#{1,6}\s+", text[start:])
        body = text[start:start + following.start()] if following else text[start:]
        if body.strip():
            sections.append(match.group(0).strip())
    result["sections"] = sections
    if not sections:
        result["errors"].append(
            "no non-empty 判据/criteria/acceptance/decision section; "
            "write the run's decision rule before launching"
        )
        return result
    result["ok"] = True
    result["format"] = "markdown"
    return result


# --------------------------------------------------------------------------- #
# 5. launch: substitute the resolved values, gate, then exec the unchanged driver
# --------------------------------------------------------------------------- #


def _strip_remainder(command: Sequence[str]) -> list[str]:
    tokens = list(command)
    if tokens[:1] == ["--"]:
        tokens = tokens[1:]
    return tokens


def _substitute(tokens: Sequence[str], values: Mapping[str, str]) -> list[str]:
    result: list[str] = []
    for token in tokens:
        rendered = token
        for key, value in values.items():
            rendered = rendered.replace(key, value)
        left = _PLACEHOLDER.search(rendered)
        if left:
            raise GuardError(f"unresolved placeholder {left.group(0)} in argument {token!r}")
        result.append(rendered)
    return result


def _preflight_from_args(args: argparse.Namespace) -> dict[str, Any] | None:
    if getattr(args, "skip_preflight", False):
        return None
    thresholds = HostThresholds(
        min_disk_gib=args.min_disk_gib,
        max_swap_mib=args.max_swap_mib,
        max_load=args.max_load,
        thermal_max=args.thermal_max,
        min_cache_gib=args.min_cache_gib,
        min_cache_packages=args.min_cache_packages,
        max_cache_gib=args.max_cache_gib,
        cache_sweep_min_gib=args.cache_sweep_min_gib,
        max_worktrees=args.max_worktrees,
        worktree_warn=args.worktree_warn,
        orphan_min_hours=args.orphan_min_hours,
    )
    return preflight(
        repo=args.repo,
        disk_path=args.disk_path,
        thresholds=thresholds,
        caches=args.cache or (),
        scan_default_caches=not args.no_default_cache_scan,
        cache_sweep=args.cache_sweep,
        lock_paths=args.metal_lock or DEFAULT_LOCK_PATHS,
        scan_processes=not args.no_process_scan,
    )


def _refuse(payload: Mapping[str, Any]) -> int:
    merged = {"ok": False, "refused": True, "schema": SCHEMA}
    merged.update(payload)
    print(json.dumps(merged, indent=2, sort_keys=True, ensure_ascii=False))
    return 3


def run_launch(args: argparse.Namespace) -> int:
    repo = Path(args.repo).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    try:
        arms = check_arms(repo, args.baseline, args.candidate,
                          require_distinct=not args.allow_same_arm)
    except GuardError as exc:
        return _refuse({"stage": "arms", "errors": [str(exc)]})
    if not arms["ok"]:
        return _refuse({"stage": "arms", "arms": arms})

    criteria: dict[str, Any] | None = None
    if args.skip_criteria:
        criteria = {"ok": True, "skipped": True, "path": None, "sha256": None}
    else:
        if not args.criteria:
            return _refuse(
                {
                    "stage": "criteria",
                    "errors": [
                        "launch requires --criteria FILE (the run's decision rule) or "
                        "--skip-criteria.  There is no implicit default: 'what decides this "
                        "run' must be a file, not a memory."
                    ],
                }
            )
        criteria = validate_criteria(args.criteria)
        if not criteria["ok"]:
            return _refuse({"stage": "criteria", "criteria": criteria})

    guarded = _preflight_from_args(args)
    if guarded is not None and not guarded["ok"] and not args.dry_run:
        return _refuse({"stage": "preflight", "preflight": guarded})

    raw = _strip_remainder(args.driver)
    if not raw:
        return _refuse({"stage": "command", "errors": ["no driver command after --"]})
    joined = " ".join(raw)
    if "{out}" not in joined:
        return _refuse(
            {"stage": "command", "errors": ["the command must contain {out} so the out-dir policy applies"]}
        )
    if "{baseline}" not in joined:
        return _refuse(
            {"stage": "command", "errors": ["the command must contain {baseline} so the resolved SHA is used"]}
        )
    if "{criteria}" in joined and not criteria.get("path"):
        return _refuse(
            {"stage": "command", "errors": ["{criteria} was used but --skip-criteria was passed"]}
        )

    values = {
        "{baseline}": arms["baseline"]["commit"],
        "{candidate}": arms["candidate"]["commit"],
        "{out}": str(out),
        "{criteria}": str(criteria.get("path") or ""),
    }
    try:
        command = _substitute(raw, values)
    except GuardError as exc:
        return _refuse({"stage": "command", "errors": [str(exc)]})

    if args.dry_run:
        try:
            _guard_out_path(out, repo)
        except GuardError as exc:
            return _refuse({"stage": "out", "errors": [str(exc)]})
    out_plan = classify_out(out)
    if args.dry_run:
        plan = {
            "ok": True,
            "dry_run": True,
            "arms": arms,
            "criteria": criteria,
            "preflight": guarded if guarded is not None else {"skipped": True},
            "out": out_plan,
            "command": command,
            "sidecar": str(out_sidecar(out)),
        }
        if out_plan["kind"] == "complete" and not args.replace_complete:
            return _refuse({"stage": "out", "out": out_plan})
        if out_plan["kind"] == "blocked":
            return _refuse({"stage": "out", "out": out_plan})
        print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False))
        return 0

    try:
        prepared = prepare_out(out, repo=repo, replace_complete=args.replace_complete)
    except GuardError as exc:
        return _refuse({"stage": "out", "errors": [str(exc)], "out": out_plan})

    resolved_out = Path(prepared["out"])
    sidecar = out_sidecar(resolved_out)
    try:
        sidecar.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        return _refuse({"stage": "out", "errors": [f"guard sidecar already exists: {sidecar}"]})
    except OSError as exc:
        return _refuse({"stage": "out", "errors": [f"cannot create sidecar {sidecar}: {exc}"]})

    if criteria.get("path"):
        source = Path(criteria["path"])
        suffix = source.suffix or ".txt"
        try:
            shutil.copy2(source, sidecar / f"criteria{suffix}")
        except OSError as exc:
            return _refuse({"stage": "criteria", "errors": [f"cannot copy criteria: {exc}"]})
    if guarded is not None:
        write_json(sidecar / "preflight.json", guarded)

    receipt: dict[str, Any] = {
        "schema": SCHEMA,
        "state": "running",
        "started_at": _iso(),
        "finished_at": None,
        "repo": str(repo),
        "out": str(resolved_out),
        "sidecar": str(sidecar),
        "command": command,
        "arms": arms,
        "criteria": criteria,
        "preflight": guarded if guarded is not None else {"skipped": True},
        "out_prepare": prepared,
        "exit_code": None,
        "report_present": False,
    }
    guard_path = sidecar / "guard.json"
    write_json(guard_path, receipt)

    started = time.time()
    raw_code: int
    try:
        raw_code = subprocess.run(command).returncode
        state = "completed" if raw_code == 0 else "failed"
    except FileNotFoundError:
        raw_code = 127
        state = "failed"
    except KeyboardInterrupt:
        raw_code = 130
        state = "aborted"
    except OSError:
        raw_code = 126
        state = "failed"

    exit_code = raw_code if raw_code >= 0 else 128 + abs(raw_code)
    report = resolved_out / "report.json"
    receipt.update(
        {
            "state": state,
            "finished_at": _iso(),
            "elapsed_s": round(time.time() - started, 3),
            "exit_code": exit_code,
            "report_present": report.is_file(),
        }
    )
    write_json(guard_path, receipt)
    print(
        json.dumps(
            {
                "ok": exit_code == 0,
                "schema": SCHEMA,
                "state": state,
                "exit_code": exit_code,
                "out": str(resolved_out),
                "guard": str(guard_path),
                "report_present": receipt["report_present"],
                "command": command,
            },
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
    )
    return exit_code


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _add_preflight_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--disk-path", default=".", help="path whose filesystem is gated (default: .)")
    # E1, round 65.  These four decide whether preflight returns ok: false, and
    # until now --help said nothing at all about them.  Round 61 put the same
    # numbers into facts.thresholds, so a machine reading the JSON could see
    # them; a person reading --help still could not.  That is the lighter half
    # of D1 -- not answering, rather than answering wrongly -- but it is the
    # same question: what is judging this run?
    #
    # Each line states the comparison in the direction the code uses, because
    # the four are not the same: disk fails strictly below, swap and thermal
    # fail strictly above, and load fails at the limit as well (>=).  A help
    # text that rounded all four to "limit" would be the wrong kind of right.
    parser.add_argument(
        "--min-disk-gib",
        type=float,
        default=DEFAULT_MIN_DISK_GIB,
        help="refuse when free disk on --disk-path is below this many GiB "
             "(default: %(default)s). Reported as facts.disk_free_gib",
    )
    parser.add_argument(
        "--max-swap-mib",
        type=float,
        default=DEFAULT_MAX_SWAP_MIB,
        help="refuse when swap in use exceeds this many MiB (default: "
             "%(default)s). Swap means the box is already paging, so a "
             "measurement taken now is not the machine you meant to measure",
    )
    parser.add_argument(
        "--max-load",
        type=float,
        default=DEFAULT_MAX_LOAD,
        help="refuse when the 1-minute load average reaches this value "
             "(default: %(default)s; at the limit refuses, not just above it)",
    )
    parser.add_argument(
        "--thermal-max",
        type=int,
        default=DEFAULT_THERMAL_MAX,
        help="refuse when macOS thermal pressure exceeds this level "
             "(0 nominal, 1 fair, 2 serious, 3 critical; default: %(default)s). "
             "A throttled chip measures a different machine than a cool one",
    )
    parser.add_argument(
        "--cache",
        action="append",
        default=[],
        metavar="PATH",
        help="extra CoreML/ANE cache directory to require and size (repeatable; "
             "lower-bound checks). Added to the known roots, never instead of them, "
             "and counted in the known-roots total only if it IS a known root. "
             "It never removes a sweep row: a swept path inside one you name is "
             "still reported, carrying absorbed_by. "
             "--no-default-cache-scan is the only way to turn that scan off",
    )
    # D4: these two were the only cache flags with no help at all, and their
    # scope was written down nowhere.  Measured, not assumed: `--min-cache-gib
    # 999` with no `--cache` passes (18 known roots, no failure), and the same
    # bound with `--cache ~/.cache` fails.  They are lower bounds on the paths
    # you name, never on the known roots -- `--max-cache-gib` is the one that
    # judges those.  Behaviour unchanged this round; only the text is new.
    parser.add_argument(
        "--min-cache-gib",
        type=float,
        default=0.0,
        help="refuse when a --cache path holds less than this many GiB (0 disables; "
             "default: %(default)s). Applies only to paths named with --cache, never "
             "to the known cache roots -- the roots are judged by --max-cache-gib",
    )
    parser.add_argument(
        "--min-cache-packages",
        type=int,
        default=0,
        help="refuse when a --cache path holds fewer than this many .mlpackage/"
             ".mlmodelc bundles (0 disables; default: %(default)s). Applies only to "
             "paths named with --cache, never to the known cache roots",
    )
    parser.add_argument(
        "--max-cache-gib",
        type=float,
        default=DEFAULT_MAX_CACHE_GIB,
        help=(
            "warn when one default/explicit cache root, or the total of all scanned "
            "roots, reaches this many GiB (0 disables; default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--no-default-cache-scan",
        action="store_true",
        help="inspect only --cache paths; skip the known CoreML/ANE cache roots",
    )
    parser.add_argument(
        "--cache-sweep",
        action="store_true",
        help="also look one level under the cache roots for directories the globs "
             "do not name (slower: 1.8-5.1 s against 0.4 s here); use when disk space is the complaint. "
             "Without it sweep_extra_gib/_files report null -- the sweep did not run, "
             "which is not the same fact as sweeping and finding nothing",
    )
    parser.add_argument(
        "--cache-sweep-min-gib",
        type=float,
        default=DEFAULT_CACHE_SWEEP_MIN_GIB,
        help="smallest swept directory worth reporting (default: %(default)s)",
    )
    parser.add_argument(
        "--max-worktrees",
        type=int,
        default=None,
        help="refuse when more worktrees exist (default: report a warning only)",
    )
    parser.add_argument(
        "--worktree-warn",
        type=int,
        default=DEFAULT_WORKTREE_WARN,
        help=f"warn above this many worktrees (default: {DEFAULT_WORKTREE_WARN}); "
             "a warning never refuses -- use --max-worktrees for that",
    )
    parser.add_argument(
        "--orphan-min-hours",
        type=float,
        default=DEFAULT_ORPHAN_MIN_HOURS,
        help="warn about experiment-shaped processes alive longer than this (default: 6)",
    )
    parser.add_argument(
        "--no-process-scan",
        action="store_true",
        help="skip the leftover-process scan",
    )
    parser.add_argument(
        "--metal-lock",
        action="append",
        default=None,
        metavar="PATH",
        help="Metal lock file to check (repeatable; default: the three canonical paths)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m enginetailor.tools.measure_guard",
        description="Guard a measurement run: full-SHA arms, re-entrant out dirs, host preflight, criteria.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    arms = sub.add_parser("check-arms", help="resolve --baseline/--candidate to full commit SHAs")
    arms.add_argument("--repo", default=".", help="git repository the run is measured against (default: %(default)s)")
    arms.add_argument("--baseline", required=True,
                      help="the baseline arm, as a ref or a short or full SHA; resolved to the full SHA a driver will record")
    arms.add_argument("--candidate", default=None, help="default: HEAD")
    arms.add_argument("--allow-same-arm", action="store_true", help="allow an A/A calibration")
    arms.set_defaults(handler=_cmd_check_arms)

    out = sub.add_parser("check-out", help="classify (and optionally quarantine) an output directory")
    out.add_argument("--out", required=True,
                     help="output directory to classify as empty, rerunnable or complete")
    out.add_argument("--repo", default=".", help="git repository the run is measured against (default: %(default)s)")
    out.add_argument("--quarantine", action="store_true", help="rename a rerunnable dir aside")
    out.add_argument("--replace-complete", action="store_true", help="also quarantine a completed run")
    out.set_defaults(handler=_cmd_check_out)

    host = sub.add_parser("preflight", help="read-only host/cache/worktree gate")
    host.add_argument("--repo", default=".",
                      help="git repository to inspect; its worktrees are counted "
                           "against --max-worktrees and --worktree-warn "
                           "(default: %(default)s)")
    _add_preflight_arguments(host)
    host.set_defaults(handler=_cmd_preflight)

    launch = sub.add_parser("launch", help="gate, prepare, then exec the unchanged driver")
    launch.add_argument("--repo", default=".", help="git repository the run is measured against (default: %(default)s)")
    launch.add_argument("--out", required=True,
                        help="output directory for this run; every run needs a new one")
    launch.add_argument("--baseline", required=True,
                        help="the baseline arm; the full SHA is passed to the driver, not the string you typed")
    launch.add_argument("--candidate", default=None, help="default: HEAD")
    launch.add_argument("--allow-same-arm", action="store_true", help="allow an A/A calibration")
    launch.add_argument("--criteria", default=None, help="file carrying this run's decision rule")
    launch.add_argument("--skip-criteria", action="store_true", help="explicitly record that criteria are absent")
    launch.add_argument("--replace-complete", action="store_true", help="quarantine a completed --out")
    launch.add_argument("--dry-run", action="store_true", help="print the plan; create nothing")
    _add_preflight_arguments(launch)
    launch.add_argument("--skip-preflight", action="store_true", help="record that the host gate was skipped")
    launch.add_argument("driver", nargs=argparse.REMAINDER, help="-- <driver command>")
    launch.set_defaults(handler=run_launch)
    return parser


def _cmd_check_arms(args: argparse.Namespace) -> int:
    try:
        result = check_arms(args.repo, args.baseline, args.candidate,
                        require_distinct=not args.allow_same_arm)
    except GuardError as exc:
        return _refuse({"stage": "arms", "errors": [str(exc)]})
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if result["ok"] else 3


def _cmd_check_out(args: argparse.Namespace) -> int:
    out = Path(args.out).expanduser()
    info = classify_out(out)
    if not args.quarantine:
        print(json.dumps({"ok": info["kind"] != "blocked", "out": info}, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if info["kind"] != "blocked" else 3
    try:
        plan = prepare_out(out, repo=args.repo, replace_complete=args.replace_complete)
    except GuardError as exc:
        return _refuse({"stage": "out", "errors": [str(exc)], "out": info})
    print(json.dumps(plan, indent=2, sort_keys=True, ensure_ascii=False))
    return 0


def _cmd_preflight(args: argparse.Namespace) -> int:
    result = _preflight_from_args(args)
    assert result is not None  # --skip-preflight is a launch-only convenience
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
    return 0 if result["ok"] else 3


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
