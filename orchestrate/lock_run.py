"""Run one command under POSIX advisory locks on Linux and macOS.

The supervising process keeps each lock until its child exits, including when
the supervisor receives a termination signal. Lock descriptors also survive
the child's exec, so killing only the supervisor cannot release a live job's
lock. An interactive child retains its controlling terminal and job control.
There is no environment-based claim that a lock is already held.

Three acquisition modes, each kept because a measured incident needs it:

* **Sorted and blocking** (the default). Every holder takes the same canonical
  order, so no two holders can deadlock. A blocking `flock` queues in the
  kernel's own order, so a co-tenant lane cannot be starved.
* **Bounded** (`deadline=` absolute Unix, or `--deadline`). The same sorted
  order, but each wait stops at the bound and the partial set is released, so
  a job whose budget has run out never starts the command. A bounded wait has
  to poll `LOCK_NB`, and polling is not queued: EXPERIENCE.md records seven
  consecutive steals by blocking waiters on 2026-11-07. A bound buys a
  deadline at the price of fairness, so ask for one only when the caller
  really must give up.
* **Ordered all-or-release** (`ordered=True` with a bound, or
  `--acquire-order=argument --acquire-timeout=`). Takes the locks in the
  caller's order and never waits while holding a partial set, so a legacy
  holder that took the same locks in the opposite order can still finish.
  This is the ABBA deadlock of 2026-11-10, where five processes sat at 0.0%
  CPU for about 25 minutes.

Any mode adopts a real inherited descriptor when one is present, because
`flock` binds to the open file description: a nested trusted job that opens
the lock file itself would be blocked by its own ancestor's lock (probe:
`CHILD: BLOCKED on its own open()`). Adoption is by device and inode of an
actually-inherited descriptor, never by an environment variable's say-so.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Sequence

MAX_BACKOFF = 1.0


class LockTimeout(TimeoutError):
    """The lock set was not acquired before its bound; no command ran."""


def canonical_paths(paths: Sequence[str], *, ordered: bool) -> list[str]:
    """Resolved lock paths: sorted and unique by default, or in argument order with duplicates dropped."""
    resolved = [str(Path(path).expanduser().resolve()) for path in paths]
    return list(dict.fromkeys(resolved)) if ordered else sorted(set(resolved))


def inherited_lock_fds(paths: Sequence[str] | None = None) -> tuple[int, ...]:
    """Select real inherited descriptors by lock identity, never by an env claim.

    The optional environment value names paths to forward through a trusted
    child boundary. A path without an actual matching descriptor grants nothing.
    Returned descriptors remain owned by the caller; do not close them here.
    """
    if paths is None:
        paths = json.loads(os.environ.get('ENGINETAILOR_MEASUREMENT_LOCKS', '[]'))
    if not isinstance(paths, (list, tuple)) or any(not isinstance(path, str) for path in paths):
        raise ValueError('measurement lock paths must be a string list')
    identities = set()
    for path in paths:
        try:
            identity = Path(path).expanduser().resolve().stat()
            identities.add((identity.st_dev, identity.st_ino))
        except FileNotFoundError:
            continue
    found = []
    for descriptor in range(3, 256):
        try:
            current = os.fstat(descriptor)
            if os.get_inheritable(descriptor) and (current.st_dev, current.st_ino) in identities:
                found.append(descriptor)
        except OSError:
            pass
    return tuple(found)


def _adopt_or_open(path: str) -> int:
    """Duplicate this lock's inherited descriptor when one exists, else open the file.

    Opening a fresh descriptor for a lock an ancestor already holds would block
    against that ancestor forever; duplicating its open file description makes
    the later `flock` a no-op re-lock instead.
    """
    inherited = inherited_lock_fds([path])
    return os.dup(inherited[0]) if inherited else os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


def _release(descriptors: list[int]) -> None:
    # Closing instead of LOCK_UN preserves a live descendant's inherited lock
    # if the command unexpectedly leaves a child behind.
    for descriptor in reversed(descriptors):
        os.close(descriptor)


def _acquire_in_turn(paths: Sequence[str], expiry: float | None, *, backoff: float,
                     clock, sleep, message: str) -> list[int]:
    """Take each lock in the given order, holding the ones already taken while waiting."""
    held: list[int] = []
    try:
        for path in paths:
            descriptor = _adopt_or_open(path)
            held.append(descriptor)
            if expiry is None:
                fcntl.flock(descriptor, fcntl.LOCK_EX)
            else:
                delay = backoff
                while True:
                    if clock() >= expiry:
                        raise LockTimeout(message)
                    try:
                        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        sleep(min(delay, max(expiry - clock(), 0)))
                        delay = min(delay * 2, MAX_BACKOFF)
            os.set_inheritable(descriptor, True)
        return held
    except BaseException:
        _release(held)
        raise


def _acquire_all_or_release(paths: Sequence[str], expiry: float, *, backoff: float,
                            clock, sleep, message: str) -> list[int]:
    """Nonblocking tries in the given order, releasing the whole set on any contention."""
    delay = backoff
    while True:
        held: list[int] = []
        try:
            for path in paths:
                descriptor = _adopt_or_open(path)
                held.append(descriptor)
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                os.set_inheritable(descriptor, True)
            return held
        except BlockingIOError:
            _release(held)
        except BaseException:
            _release(held)
            raise
        if clock() >= expiry:
            raise LockTimeout(message)
        sleep(min(delay, max(expiry - clock(), 0)))
        delay = min(delay * 2, MAX_BACKOFF)


def _plan(paths: Sequence[str], *, deadline: float | None, timeout: float | None,
          ordered: bool) -> tuple[list[str], float | None, object, str]:
    """Validate one acquisition request and resolve it to (order, expiry, clock, message)."""
    if not paths:
        raise ValueError('at least one lock is required')
    if deadline is not None and timeout is not None:
        raise ValueError('give an absolute deadline or a relative timeout, not both')
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError('lock deadline must be finite')
    if timeout is not None and not timeout > 0:
        raise ValueError('the acquisition timeout must be positive')
    if ordered and deadline is None and timeout is None:
        raise ValueError('ordered acquisition requires a deadline or a timeout')
    order = canonical_paths(paths, ordered=ordered)
    if deadline is not None:
        # An absolute Unix deadline is a budget granted by another process, so
        # it has to be read on the same wall clock that process used.
        return order, deadline, time.time, f'deadline reached waiting for {len(order)} accelerator locks'
    if timeout is not None:
        return (order, time.monotonic() + timeout, time.monotonic,
                f'could not acquire {len(order)} locks in order within {timeout:g} s')
    return order, None, time.monotonic, ''


@contextmanager
def acquired_locks(paths: Sequence[str], *, deadline: float | None = None,
                   timeout: float | None = None, ordered: bool = False, backoff: float = 0.05):
    """Hold a lock set for the body, adopting matching real descriptors when present."""
    order, expiry, clock, message = _plan(paths, deadline=deadline, timeout=timeout, ordered=ordered)
    acquire = _acquire_all_or_release if ordered else _acquire_in_turn
    descriptors = acquire(order, expiry, backoff=backoff, clock=clock, sleep=time.sleep, message=message)
    try:
        yield tuple(descriptors)
    finally:
        _release(descriptors)


def acquire_ordered(paths: Sequence[str], timeout: float, *, backoff: float = 0.05,
                    clock=time.monotonic, sleep=time.sleep) -> list[int]:
    """All-or-release acquisition in the given order: nonblocking tries, full release on contention, bounded."""
    message = f'could not acquire {len(paths)} locks in order within {timeout:g} s'
    return _acquire_all_or_release(paths, clock() + timeout, backoff=backoff,
                                   clock=clock, sleep=sleep, message=message)


def run_locked(paths: Sequence[str], command: Sequence[str], *, ordered: bool = False,
               timeout: float | None = None, deadline: float | None = None) -> int:
    """Acquire the lock set, then supervise the command until it exits."""
    if not paths or not command:
        raise ValueError("at least one lock and a command are required")
    if ordered != (timeout is not None):
        raise ValueError("ordered acquisition requires a timeout, and a timeout requires ordered acquisition")
    child: subprocess.Popen | None = None
    pending_signals: list[int] = []
    previous_handlers = {}
    separate_group = not sys.stdin.isatty()

    def forward(signum, _frame):
        if child is None:
            pending_signals.append(signum)
            return
        try:
            if separate_group:
                os.killpg(child.pid, signum)
            else:
                child.send_signal(signum)
        except ProcessLookupError:
            pass

    with acquired_locks(paths, deadline=deadline, timeout=timeout, ordered=ordered) as descriptors:
        try:
            for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP, signal.SIGQUIT):
                previous_handlers[signum] = signal.signal(signum, forward)
            child = subprocess.Popen(
                list(command),
                pass_fds=tuple(descriptors),
                start_new_session=separate_group,
            )
            for signum in pending_signals:
                forward(signum, None)
            returncode = child.wait()
            return returncode if returncode >= 0 else 128 - returncode
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", action="append", required=True, help="lock file; repeat for a set")
    parser.add_argument("--acquire-order", choices=("sorted", "argument"), default="sorted",
                        help="sorted blocking acquisition (default) or argument-order all-or-release")
    parser.add_argument("--acquire-timeout", type=float,
                        help="seconds to keep retrying the ordered set; required with --acquire-order=argument")
    parser.add_argument('--deadline', type=float,
                        help='absolute Unix deadline for acquiring the sorted lock set')
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    command = args.command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("a command after -- is required")
    ordered = args.acquire_order == "argument"
    if ordered != (args.acquire_timeout is not None):
        parser.error("--acquire-order=argument and --acquire-timeout must be given together")
    if args.deadline is not None and args.acquire_timeout is not None:
        parser.error("--deadline and --acquire-timeout are alternatives")
    try:
        return run_locked(args.lock, command, ordered=ordered,
                          timeout=args.acquire_timeout, deadline=args.deadline)
    except LockTimeout as exc:
        print(f"lock-run: {exc}", file=sys.stderr)
        return 75
    except OSError as exc:
        print(f"lock-run: {exc}", file=sys.stderr)
        return 127 if isinstance(exc, FileNotFoundError) else 1


if __name__ == "__main__":
    raise SystemExit(main())
