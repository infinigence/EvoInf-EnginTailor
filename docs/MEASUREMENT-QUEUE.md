# Parallel authors and serialized device jobs

A reviewed schema-2 lock-mode target can set
`experiment.resources.device_access` to `queue`. Its worker count then controls
CPU authors, rather than physical device leases. Native spawn and both Humanize
executors use the same dispatch path. Each author has its own task branch and
worktree. Authors hold no session accelerator lock and receive
`CUDA_VISIBLE_DEVICES=-1`.

Every worker model load, correctness check, timing run, end-to-end collection and
profile uses a named queue job. Workers must not load a model or run a device
command outside that queue. This follows the existing worker trust boundary;
it does not impose an OS restriction on same-user tools or prevent direct MLX
loads by itself. Workers must obey the queue contract. Broker-managed hosts retain
`gpu-run` authority and cannot select this local lock-mode queue.

Queue waiting and cleanup consume the original task deadline; a job that waits
for the accelerator does not earn more time. The queue holds the real accelerator
locks until each job and its descendants have stopped, so a worker cannot shorten
its own wait by exiting early.

Initial controller device preflight and frozen-original generation retain their
existing exclusive-lock boundary. They finish before queued authors start. An
attempt to run preparation beside active authors fails; resume the existing
campaign loop instead. Missing frozen originals after dispatch require recovery
of the evidence, rather than a redraw.

## Prospective task plan

A queued v2/v3 TASK declares `measurement_plan: <repository-relative JSON>`.
The immutable dispatch base must contain that exact plan. The compiler embeds
its contents in `policy.measurement_queue`. Absent declarations preserve old
compiled bytes; all v3 quantization requirements still apply. Targets without
queue access retain their existing one-worker lock-mode restriction and leases.

The plan has schema version 1 and these fields:

| Object | Required fields |
| --- | --- |
| `worker` | `request_limit`, `model_request_limit` |
| `verification` | `request_limit`, `model_request_limit`, `model_requests`, `timeout_seconds` |
| Each entry in `jobs` | `kind`, `argv`, `request_limit`, `model_requests`, `timeout_seconds` |

`kind` is `correctness`, `timing`, `end_to_end` or `profiling`. Each named job has
one fixed argv. It may use complete-argument substitutions `{candidate}`,
`{round}`, `{workspace}` and `{output}`. The controller supplies the interpreter
and those values; requests cannot supply commands, environment patches, locks,
limits or deadlines. A named job can encode its fixed case selection.

Request limits are positive integers. Model-request charges are nonnegative
integers and must be validated worst-case costs for the fixed trusted job.
Zero is for jobs without target model draws. The queue reserves the full charge
before launching. These charges are allowances, not a claim about completed
model draws. Target evaluators retain their own actual draw ledgers, source
claims, final reserves and stricter limits. A queue plan cannot reset them.
Unknown-cost jobs must not be declared as zero-cost jobs.

Each job may also set `source_policy`:

- `frozen`, the default, measures an exact detached candidate checkout. The
  author may continue work on its branch without changing that measurement.
- `task` preserves the task's canonical paths for existing semantic and gate
  receipts. The author commits first and waits without editing its worktree
  until the request returns. Other authors remain independent. HEAD, TASK,
  compiled inputs and source cleanliness are checked before and after the job.

Use `task` when an existing evaluator binds its evidence to the task worktree's
absolute paths. This preserves that evaluator's evidence semantics.

## Request a device job

Dispatch publishes the controller-owned binding and supplies its reference to
the worker. Use the controller entry printed in the worker directive:

```sh
python /path/to/controller/orchestrate/measurement_queue.py request \
  --id timing-01 --job <declared-job> --candidate <exact-commit>
```

The command waits for a terminal transport receipt. Reusing the same ID and
bytes returns the existing outcome, including after the deadline. Changed bytes
under that ID fail. A failed or interrupted reservation stays spent. A returned
job or a zero process exit is never a gate PASS or source-promotion authority.

Queue waiting, job startup and cleanup consume the dispatch-pinned worker clock.
Jobs also have their declared runtime cap. The controller-only verification
allowance is separate and retains the original campaign window. A recovery
attempt needs remaining prospective verification allowance; it cannot extend
that window or replenish spent requests.

## Ownership and evidence

One CPU coordinator per canonical lock set reads per-task inboxes and writes
receipts. It acquires no model residency. Each job runs in a fresh guardian and
command process. Real lock descriptors protect the accelerator through process
exit and descendant cleanup. Nested trusted tools adopt matching device/inode
descriptors and forward them explicitly. Environment metadata cannot assert
that a lock is held.

Controller bindings and spent charges live under
`campaigns/<name>/measurement-queue/<slug>/`. The temporary host registration
index points to that durable authority. Job logs, frozen checkouts and execution
evidence live under `runs/<slug>/measurements/` in the task worktree. Receipts bind
the task/contract, candidate, exact request bytes and sealed log/job record.
Preserve these through the existing run archive; do not commit generated queue
state or logs.

The coordinator can restart without repeating a model draw. It reconciles the
recorded guardian or terminal execution and retains the spent request. A job
also has a one-time execution claim. Uncertain live process ownership blocks
further admission. Restarting transport never dispatches a new experiment.

Before independent verification, the supervisor stops the author, seals its
worker requests and cancels outstanding work. Its private verification request
uses the same device serialization and rechecks the exact task, candidate and
clean source under the lock. It invokes the unchanged `verify.sh` protocol,
including registered gate and negative control, then checks the source again.
Recipe outcomes, direction coverage, archived results, memory hooks and merge/archive
rules remain unchanged.
