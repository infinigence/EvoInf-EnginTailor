"""GPU leasing over the box's ``/tmp/enginetailor-sm100-gpu-{0..3}.lock`` files.

A campaign owns a slice of the box's GPUs.  A GPU is *free* when:

  1. no active task in this campaign's state is assigned to it, AND
  2. its ``/tmp/enginetailor-sm100-gpu-<i>.lock`` is not currently held by an external
     ``flock`` holder (we probe non-blocking so we never steal a GPU another
     process is genuinely using).

Selection is serialized across campaigns and claimed with an atomic sidecar
reservation. ``spawn.sh`` additionally holds the per-GPU flock for the whole
tmux shell lifetime. Campaign state is an audit ledger, not the lock itself.

If ``fcntl`` is unavailable (non-POSIX), leasing degrades to state-only
accounting, which is still correct within a single campaign.
"""

from __future__ import annotations

import contextlib
from contextlib import ExitStack
import os
import subprocess
from pathlib import Path

try:
    import fcntl  # POSIX only
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore

LOCK_TMPL = "/tmp/enginetailor-sm100-gpu-{i}.lock"
RESERVE_TMPL = "/tmp/enginetailor-sm100-gpu-{i}.reserve"
SELECT_LOCK = "/tmp/enginetailor-campaign-gpu-select.lock"
DEFAULT_GPUS = (0, 1, 2, 3)


def broker_managed() -> bool:
    """The broker owns physical GPU selection; campaign state owns only a slot."""
    return os.environ.get("ENGINETAILOR_GPU_ALLOCATOR", "local") == "broker"


def is_lock_queued(state) -> bool:
    """True when logical worker slots share one accelerator via ENGINETAILOR_ACCELERATOR_LOCK."""
    return getattr(state, "gpu_sharing", "exclusive") == "lock-queued"


def lock_queued_slots(state) -> tuple[int, ...]:
    """Logical worker slots available under lock-queued single-accelerator sharing."""
    budget = getattr(state, "budget", None) or {}
    count = max(1, int(budget.get("max_parallel_workers", 1)))
    return tuple(range(count))


def campaign_gpus() -> tuple[int, ...]:
    """GPU indices this campaign may lease.

    Override with ``ENGINETAILOR_CAMPAIGN_GPUS=0`` (or ``0,1``) on single-GPU boxes.
    When unset, probe ``nvidia-smi`` and fall back to ``DEFAULT_GPUS``.
    """
    if broker_managed():
        return (0,)  # logical worker slot; never a physical GPU index
    raw = os.environ.get("ENGINETAILOR_CAMPAIGN_GPUS", "").strip()
    if raw:
        return tuple(int(x.strip()) for x in raw.split(",") if x.strip() != "")
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r.returncode == 0:
            idxs = tuple(
                int(line.strip())
                for line in r.stdout.splitlines()
                if line.strip().isdigit()
            )
            if idxs:
                return idxs
    except (OSError, subprocess.TimeoutExpired, ValueError):
        pass
    return DEFAULT_GPUS


class NoFreeGPU(RuntimeError):
    pass


class GPUExclusiveLockError(RuntimeError):
    pass


@contextlib.contextmanager
def exclusive_lock(i: int):
    """Hold the same per-device flock used by worker tmux sessions.

    Verification uses a non-blocking acquisition after stopping its worker.
    Failure means another process owns the device, so the gate must not run.
    """
    if fcntl is None:  # pragma: no cover - campaigns run on POSIX GPU hosts
        raise GPUExclusiveLockError("fcntl unavailable; cannot prove exclusive GPU use")
    path = LOCK_TMPL.format(i=int(i))
    try:
        lock_file = open(path, "a+")
    except OSError as exc:
        raise GPUExclusiveLockError(f"cannot open GPU lock {path}: {exc}") from exc
    try:
        try:
            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise GPUExclusiveLockError(
                f"GPU {i} flock is held by another process"
            ) from exc
        yield
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()


@contextlib.contextmanager
def exclusive_locks(indices: tuple[int, ...] | list[int]):
    """Acquire an ordered accelerator set or release the partial set on error."""

    normalized = tuple(int(index) for index in indices)
    if broker_managed():
        # A verifier must obtain a fresh broker lease, not a local flock.
        yield
        return
    if not normalized:
        yield
        return
    if len(set(normalized)) != len(normalized):
        raise GPUExclusiveLockError("GPU lock set contains duplicates")
    with ExitStack() as stack:
        for index in sorted(normalized):
            stack.enter_context(exclusive_lock(index))
        yield


@contextlib.contextmanager
def _select_lock():
    """Serialize GPU selection across concurrent dispatch calls."""
    if fcntl is None:
        yield
        return
    f = open(SELECT_LOCK, "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield
    finally:
        with contextlib.suppress(Exception):
            fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _externally_held(i: int) -> bool:
    """True if GPU lock <i> is held by another flock right now (non-blocking)."""
    if fcntl is None:
        return False
    path = LOCK_TMPL.format(i=i)
    try:
        f = open(path, "a+")
    except OSError:
        return False
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(f, fcntl.LOCK_UN)
        return False
    except OSError:
        return True  # someone else holds it
    finally:
        f.close()


def _hardware_busy(i: int) -> bool:
    """Catch legacy/unmanaged GPU users that do not participate in our locks.

    Thresholds default to 1024 MiB / 5% util. Laptop display compositors often
    park ~1 GiB with util≈0 — override with ``ENGINETAILOR_GPU_BUSY_MEM_MIB`` /
    ``ENGINETAILOR_GPU_BUSY_UTIL_PCT`` (e.g. ``2048`` / ``15`` on 8GB WSL laptops).
    """
    try:
        mem_thresh = int(os.environ.get("ENGINETAILOR_GPU_BUSY_MEM_MIB", "1024"))
        util_thresh = int(os.environ.get("ENGINETAILOR_GPU_BUSY_UTIL_PCT", "5"))
    except ValueError:
        mem_thresh, util_thresh = 1024, 5
    try:
        r = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(i),
                "--query-gpu=index,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if r.returncode != 0:
        return False
    for line in r.stdout.splitlines():
        try:
            idx, memory_mib, util_pct = (int(x.strip()) for x in line.split(","))
        except (ValueError, TypeError):
            continue
        if idx == i:
            return memory_mib >= mem_thresh or util_pct >= util_thresh
    return False


def _reserved(i: int) -> bool:
    return Path(RESERVE_TMPL.format(i=i)).exists()


def _reserve(i: int, owner: str) -> bool:
    """Atomically reserve a GPU across independent campaign state files."""
    path = RESERVE_TMPL.format(i=i)
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    except FileExistsError:
        return False
    try:
        os.write(fd, f"{owner}\n".encode())
    finally:
        os.close(fd)
    return True


def assigned_gpus(state) -> set[int]:
    """GPUs currently assigned to non-terminal tasks in this campaign."""
    from . import state as _state

    busy = set()
    for t in state.tasks.values():
        if t.get("status") not in _state.TERMINAL_STATES:
            busy.update(task_gpus(t))
    return busy


def task_gpus(task: object) -> tuple[int, ...]:
    """Return a task's ordered lease, accepting historical single-GPU state."""

    if not isinstance(task, dict):
        return ()
    raw = task.get("gpus")
    if isinstance(raw, list) and raw:
        try:
            values = tuple(int(index) for index in raw)
        except (TypeError, ValueError):
            return ()
        if len(set(values)) != len(values) or any(index < 0 for index in values):
            return ()
        return values
    legacy = task.get("gpu")
    if legacy is None:
        return ()
    try:
        value = int(legacy)
    except (TypeError, ValueError):
        return ()
    return (value,) if value >= 0 else ()


def lease(
    state,
    gpus: tuple[int, ...] | None = None,
    prefer: int | None = None,
    *,
    exclude: set[int] | None = None,
) -> int:
    """Pick and record a free GPU. Caller is responsible for state.save().

    ``prefer`` (if free) wins; otherwise lowest free index.  Raises NoFreeGPU.
    ``gpus`` defaults to :func:`campaign_gpus` (honors ``ENGINETAILOR_CAMPAIGN_GPUS``).
    """
    return lease_many(state, count=1, gpus=gpus, prefer=prefer, exclude=exclude)[0]


def lease_many(
    state,
    *,
    count: int,
    gpus: tuple[int, ...] | None = None,
    prefer: int | None = None,
    exclude: set[int] | None = None,
) -> tuple[int, ...]:
    """Atomically reserve ``count`` physical GPUs (or logical slots) for one task.

    The preferred device, when supplied, is the first visible rank. Remaining
    devices follow the campaign allowlist order. A shortfall rolls back every
    reservation acquired by this call before raising ``NoFreeGPU``.
    """

    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("GPU lease count must be a positive integer")
    excluded = set(exclude or ())
    if broker_managed():
        if count != 1 or prefer not in (None, 0):
            raise NoFreeGPU("broker mode currently supports one logical GPU slot")
        if assigned_gpus(state) or 0 in excluded:
            raise NoFreeGPU("broker worker slot is occupied")
        return (0,)
    if is_lock_queued(state):
        if count != 1:
            raise NoFreeGPU("lock-queued mode currently supports single-accelerator tasks")
        slots = lock_queued_slots(state)
        if prefer is not None and int(prefer) not in slots:
            raise NoFreeGPU(
                f"preferred worker slot {prefer} is outside lock-queued slots {list(slots)}"
            )
        busy = assigned_gpus(state) | excluded
        order = ([int(prefer)] if prefer is not None else []) + [
            slot for slot in slots if slot != prefer
        ]
        for slot in order:
            if slot not in busy:
                return (slot,)
        raise NoFreeGPU(
            f"all {len(slots)} lock-queued worker slots are occupied; assigned={sorted(busy)}"
        )
    if gpus is None:
        gpus = campaign_gpus()
    normalized = tuple(int(index) for index in gpus)
    if len(set(normalized)) != len(normalized) or any(index < 0 for index in normalized):
        raise ValueError("campaign GPU allowlist must contain unique non-negative ids")
    if prefer is not None and int(prefer) not in normalized:
        raise NoFreeGPU(
            f"preferred GPU {prefer} is outside campaign allowlist {list(normalized)}"
        )
    with _select_lock():
        busy = assigned_gpus(state) | excluded
        order = ([int(prefer)] if prefer is not None else []) + [
            index for index in normalized if index != prefer
        ]
        leased: list[int] = []
        try:
            for index in order:
                if index in busy:
                    continue
                if _externally_held(index) or _hardware_busy(index):
                    continue
                if not _reserve(index, state.name):
                    continue
                leased.append(index)
                if len(leased) == count:
                    for leased_index in leased:
                        _stamp(leased_index, f"campaign={state.name}")
                    return tuple(leased)
        except Exception:
            release_many(leased, owner=state.name)
            raise
        release_many(leased, owner=state.name)
    raise NoFreeGPU(
        f"need {count} free GPUs among {list(normalized)}; "
        f"assigned={sorted(assigned_gpus(state))}"
    )


def _stamp(i: int, note: str) -> None:
    path = Path(LOCK_TMPL.format(i=i))
    with contextlib.suppress(OSError):
        path.write_text(f"{note}\n")


def release(i: int | None, owner: str | None = None, *, lock_queued: bool = False) -> None:
    if broker_managed() or lock_queued:
        return
    if i is None:
        return
    reservation = Path(RESERVE_TMPL.format(i=int(i)))
    if reservation.exists() and owner is not None:
        with contextlib.suppress(OSError):
            actual = reservation.read_text().strip()
            if actual != owner:
                return
    with contextlib.suppress(OSError):
        reservation.unlink()
    path = Path(LOCK_TMPL.format(i=int(i)))
    with contextlib.suppress(OSError):
        path.write_text("")


def release_many(
    indices: tuple[int, ...] | list[int],
    owner: str | None = None,
    *,
    lock_queued: bool = False,
) -> None:
    """Release every member of a task lease; safe for an empty collection."""
    if lock_queued:
        return
    for index in indices:
        release(int(index), owner=owner)


def free_count(state, gpus: tuple[int, ...] | None = None) -> int:
    """Count leaseable devices inside the campaign GPU allowlist.

    Resolve the default at call time so ``ENGINETAILOR_CAMPAIGN_GPUS`` applies to
    status/JSON views as well as dispatch.  Besides accurate accounting, this
    prevents a forbidden or unhealthy device outside the allowlist from being
    queried merely to render campaign status.
    """
    if broker_managed():
        return 0 if assigned_gpus(state) else 1
    if is_lock_queued(state):
        busy = assigned_gpus(state)
        return sum(1 for slot in lock_queued_slots(state) if slot not in busy)
    if gpus is None:
        gpus = campaign_gpus()
    busy = assigned_gpus(state)
    return sum(
        1
        for i in gpus
        if i not in busy
        and not _reserved(i)
        and not _externally_held(i)
        and not _hardware_busy(i)
    )
