---
id:          device-lease-wrapper-inverts-lock-order
op:          e2e.pipeline
technique:   scheduling
bottleneck:  lock-contention
hardware:    any multi-lane host; observed on Apple M4 16 GiB, macOS 27.0.1
regime:      any measurement or collection run that shares a device lease across worktrees
verdict:     ANTI
effect:      ABBA deadlock, five processes at 0.0% CPU for ~25 min, four lanes blocked; cleared only by killing the inverting run
evidence:    incident 2026-11-10 in #244, lsof fd map + lock_run source + empirical nesting probe
source:      runs/minicpm5-244-dspark-admission-20261110
date:        2026-11-10
preconditions: the tool acquires its own device lease internally, and the caller also wants a second shared lock
failure-modes: silent stall that looks exactly like a long queue — no error, no timeout, output directory stays empty
---

## MECHANISM

A tool that takes its **own** device lease cannot also have that lease held for
it by a wrapper, and trying to hold "the other lock" instead silently inverts
the global acquisition order.

Two facts combine:

1. **`flock` attaches to the open file description, not to the process.** A
   child that calls `open()` on a path its parent has already flocked gets a
   *new* description and blocks — even though the child also inherited the
   parent's descriptor. Measured directly:

   ```
   PARENT: holds flock on <lock>
   CHILD:  BLOCKED on its own open() -- parent's flock excludes it
   ```

   So a wrapper cannot pre-hold the lease the tool acquires itself. The tool
   would hang forever on its own acquisition.

2. **`lock_run` acquires its lock set in SORTED path order**
   (`lock_run.py:36,96`), and it must finish acquiring before it can spawn the
   child. So if the wrapper holds any lock that sorts *after* the tool's
   internal lease, the real acquisition order becomes
   `wrapper-lock -> internal-lease`, which is the reverse of the sorted order
   every other lane uses.

Fact 1 forces the wrapper onto the *other* lock. Fact 2 makes that choice an
order inversion. A concurrent lane holding the canonical pair then holds the
lease and waits on the wrapper's lock, while the wrapped run holds the
wrapper's lock and waits on the lease. Classic ABBA.

On this host the canonical sorted pair is
`~/.cache/enginetailor/metal-measure.lock` then `/tmp/enginetailor-metal.lock`
(`/U` < `/p`), so a wrapper holding `/tmp` always inverts.

## WHAT IT LOOKS LIKE

Not an error. The run sits with an empty output directory and 0.0% CPU, which
is indistinguishable from waiting politely in a queue. The tell is the fd map:

```
lsof -p <pid> | grep lock
  fd 3u  /private/tmp/enginetailor-metal.lock      <- held (inherited)
  fd 4w  ~/.cache/enginetailor/metal-measure.lock  <- waiting
```

and a peer process with the two lines reversed. If every lock holder on the
box is at 0.0% CPU, it is a deadlock, not a queue.

## PROCEDURE

- When a tool documents that it owns the device lease, **invoke it directly**.
  Its own blocking `flock` already *is* the queue: it waits and starts the
  moment the lease frees, which is what a wrapper was wanted for anyway.
- If a second lock is genuinely needed, take it in the **same sorted order as
  every other lane**, which with an internally-acquired lease is not possible
  from a parent wrapper. Change the tool or drop the second lock; do not
  reorder locally.
- `lock_run --acquire-order=argument --acquire-timeout=S` only protects locks
  `lock_run` itself takes. It cannot bound a lease the child acquires, so it
  does not rescue this shape.
- Before blaming contention for a slow run, check whether **every** holder is
  at 0% CPU.

## SCOPE OF THE RELAXATION

Dropping to the single internal lease weakens exclusion: lanes taking the
canonical pair are still fully excluded (they acquire the lease first), but a
lane taking only the *other* lock is not. That is acceptable only for
deterministic work whose verdict cannot move under contention — teacher-forced
greedy agreement, bit-exactness checks — and only when the run claims no
timing. **Timing draws still need the full sorted pair.** Do not generalize
the relaxation from a correctness check to a measurement.

## GOTCHA

The repository already said this in prose
(`targets/qwen3-06b-m4-bf16-realqa-v1/DELIVERY.md:105-108`: *"do not wrap them
in another `lock_run`, `flock` or independently acquired Metal lease"*). The
incident came from accepting the "not both locks" half of that sentence while
keeping a one-lock wrapper as a compromise. The compromise is the bug: it
trades an in-process self-deadlock for a cross-process ABBA that also stalls
everyone else's lanes.
