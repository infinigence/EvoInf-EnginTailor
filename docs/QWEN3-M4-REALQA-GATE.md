# Trusted M4 real-question acceptance adapter

`enginetailor.models.mlx.gate_realqa` is controller-owned preparation for the
separately identified Qwen3-0.6B / M4 / BF16 real-question workload. It makes no
optimization or hardware qualification claim by itself. The registered gate
executes trusted controller bytes through `acceptance_runner` and imports
committed runtime bytes from its explicit candidate worktree. The existing
`gate_m4.py`, reference, support, snapshot and semantic collector remain unchanged.

The fixed suite is the original sixteen-question fixture with eight Chinese and
eight English questions, four equally weighted categories, the original no-think
template, greedy generation, fresh request state, context2048 and checkpoint EOS
or160 raw output tokens. Every arm runs in a fresh process, warms the complete
ordered suite, measures the complete ordered suite over loopback HTTP, and then
records a complete native suite as a diagnostic. The HTTP/1.0 bridge follows the
framework comparison's token-per-SSE-event delivery. Client timestamps occur on
receipt of each complete event before JSON parsing. Complete-answer latency runs
from client request start through terminal event, `[DONE]` and response closure;
TTFT/TPOT exclude the terminal EOS from visible tokens.

Ten quartets alternate ABBA and BAAB. Each arm's primary score is the geometric
mean within each category followed by the geometric mean of the four categories.
Each quartet's log ratio is the mean log of its two candidate scores minus the
mean log of its two base scores. Gain requires a negative mean log ratio and a
negative one-sided95% Student-t upper bound with df9 and critical1.8331129326536335.
The per-case guard is the median of ten quartet ratios formed in the same way
from that case's two candidate and two base observations; each must be<=1.03.
Aggregate TTFT/TPOT compare equal-category geometric means of per-case medians and
must be<=1.03 when defined. Single-visible-token TPOT is unavailable; availability
must agree across sources. No effect-size floor, trimming, optional stopping,
partial-suite acceptance or redraw of a failed unchanged candidate is permitted.

`calibrate` uses A/A and requires that the lower and upper one-sided95% bounds
contain1, plus the case/TTFT/TPOT guards. These two bounds form a central90%
interval; it is not labeled a two-sided95% interval. `qualify` records an exact-tip
A/A set and quality without requiring a positive gain. Candidate tasks can invoke
only `gain`; compiled calibration/qualification tasks must be read-only and
archive-only. Without a compiled task, only public/controller `qualify` is allowed;
its record explicitly grants no speed admission.

The unchanged gate_m4 oracle and scorer are required overall and per language.
The same frozen PyTorch/MPS trajectories additionally exercise the actual selected
generation stream and retain the same >=98% scorer. Both paths must convict the
trusted +1-mod-vocabulary corrupt control. The old P512/O128 timing remains a
diagnostic. Every arm checks actual M4/16GiB, BF16/fusion, MLX0.31.2/MLX-LM0.31.3,
lifecycle allocator peak<=16GiB, and unchanged system swap counters. These allocator
numbers are not a claim about whole-system resident memory.

The current default is the existing `Session.prefill_top1/decode_top1` schedule.
A future `runner.stream_tokens(prompt, max_new_tokens, eos_token_ids,
teacher_tokens=None)` may own scheduling. It must be a closeable iterator yielding
individual raw greedy IDs, including terminal EOS, with fresh request state.
With `teacher_tokens`, it consumes the previous reference ID instead of its own
prediction and yields exactly one argmax prediction per reference step, ignoring
predicted EOS. The normal and forced modes must share selected forward, arithmetic
and KV ownership. `close()` drains the generator's owned execution stream before
releasing KV. Source review must establish these properties and reject stored
answers or a separate teacher arithmetic path. Missing teacher support fails
closed. The protected original runtime is not opened for worker edits.

One registered candidate source is allowed per task. Exploratory filters may
precede committing that source; deleting a receipt to resample it is forbidden.
The worker collects its full40 draw using the trusted controller benchmark:

```bash
"$PYTHON" "$CONTROL/enginetailor/models/mlx/bench_realqa.py" \
  --runtime-worktree "$PWD" --snapshot "$MODEL" --mode gain
```

This standalone benchmark owns the common Metal lock; do not wrap it in another
lease. It writes `runs/<slug>/realqa/worker` once, preserving complete raw arm
files, inputs, source/tool/protocol hashes and a recomputable receipt. Successful
partial observations and the anomaly survive a failed arm. There are no resident
models between arms/jobs. The worker must then run the registered gate, obtain
its actual `GATE PASS`, run its control, and complete semantic review. Invoke
`gate_semantic_realqa.py` against the experiment's frozen
originals to populate `runs/<slug>/semantic`; every review requires reviewer
identity even when every answer is identical. This adapter cannot regenerate the
originals and byte-pins the unchanged historical collector.

The canonical `gate_realqa --mode=gain` recomputes and requires the worker40 PASS,
then independently collects a fresh full40 against the SAME immutable source pair.
Every warmup, measured and native answer in both draws must exactly join to the
full answers already reviewed for that source. For the first base, those are the
experiment's frozen originals. After an accepted round changes baseline outputs,
prepare and review `runs/<slug>/realqa/base-semantic` from a detached exact-base
checkout against the SAME frozen originals; never replace the originals. Variable
outputs require additional full-output review and cannot pass this fixed join.
Confirmation admission status remains running/failed until all quality, source,
environment, timing and answer joins pass; a failed/incomplete invocation blocks
another draw of that candidate.

The canonical verifier already owns the common lock through `lock_run.py`, so the
registered gate must not acquire a nested lease. Direct gate invocations must use
that same wrapper. Running the canonical gate in the worker as well as the
supervisor produces three40 draws: worker benchmark, worker registered gate and
supervisor independent registered gate. The task must budget all three; an unrun
registered gate cannot count as `GATE PASS`. Every draw has its own raw files and
receipt. Read-only gate qualification/calibration also use
unique durable evidence directories so independent verification preserves all
invocations. Keep these bounded evidence directories in the task archive.

The adapter and its tests are excluded by the existing family/test projection
rules. The shared registry stays in base. `reports/` is explicitly excluded as
experiment evidence. No base or campaign seed ref is changed by this adaptation.

Delivery obligation: the current `orchestrate/target_m4.py` inference adapter
uses the original session generation schedule. If a later candidate selects
`stream_tokens`, its public inference/benchmark entry must receive a separate
controller-reviewed adaptation to consume that same selected Interface before
delivery qualification. This change does not certify a stream candidate through
the old public session-only delivery path.

Resource failures retain a `REALQA_RESOURCE_JSON` observation before rejection.
The whole-host swapin/swapout equality rule, full numerical quality lifetime and
16GiB cap remain fixed. Stage observations distinguish oracle completion,
candidate preparation, numerical completion and candidate close; they do not
assign paging to a process. The reported peak retains the maximum before and
after the fixed-shape diagnostic resets MLX's peak counter. No primary HTTP
timing, pairing, quality threshold, oracle or frozen answer is changed. A
resource rejection cannot be converted to acceptance by this logging update.

Lease descriptors passed by `lock_run` remain inheritable through the canonical
acceptance runner, gate, arm and owned server. A forced intermediate-parent death
therefore cannot release the common Metal lease while a descendant lives. The
standalone benchmark acquires the same common path once, marks its descriptor
inheritable and closes its own descriptor on exit; it does not explicitly unlock
live inherited copies. The canonical gate and its arms never acquire another
lock. No environment variable is treated as proof that a lease is held.

Each arm owns a separate server process group, forwards termination, gives it
0.2 seconds to close, then kills/reaps and rejects a surviving group. Repeated
termination signals cannot interrupt that cleanup. The server keeps the earliest
inherited absolute acceptance deadline, with a bounded1200-second fallback for
direct internal invocation; its idle HTTP loop expires and closes the runner
without waiting for a client. Cleanup reserves0.3 seconds. This cooperative
idle deadline does not preempt a blocked native operation: inherited lease
ownership still prevents concurrent admission until that process exits, and
outer group termination remains the enforced active-command bound. Server logs
and partial observations remain retained on failures. None of this changes the
oracle, selected token loop, client timestamp boundaries, primary protocol,
forty arms, statistical rule, source binding or no-redraw policy.
