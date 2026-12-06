---
name: enginetailor2apxinf
description: >-
  Port a pinned EngineTailor model or optimization into a production APXinf
  checkout, audit production serving-reality gaps (multi-turn prefix-cache
  state integrity, long-context memory walls, non-greedy sampling coverage,
  continuous batching), and hand off residual serving-only headroom to
  enginetailor-serving-opt. Use for cross-project handoff, native integration,
  parity validation, and dependency-aware PR preparation. Backend-neutral
  workflow with Metal/MLX migration notes.
  Chinese asks: "迁移到 apxinf", "转成 apxinf", "2apxinf", "迁移推理引擎",
  "从最小基座迁到生产引擎".
---

# EngineTailor2ApxInf

Turn an EngineTailor candidate into a maintainable, APXinf-native
implementation. Transfer **mechanisms**, not qualification claims: cite
EngineTailor measurements only as labelled provenance (device, baseline,
statistic); APXinf claims come strictly from re-measurement inside APXinf.

## Authority and scope

- Locate both worktrees and read their applicable `AGENTS.md`. Inspect the
  target APXinf `main`, existing model families, and related PRs. Distinguish
  merged support from proposed support; do not silently overwrite branches.
- Follow the target APXinf checkout's porting, lifecycle, execution, and kernel
  guides. Follow moved documentation rather than copying its rules here.
- Perform only the requested stage. A planning request does not authorize
  implementation, device benchmarks, or PR publication.
- Open a model-port review only after device replay passes (or explicitly mark
  it Draft with pending gates when requested).

## Workflow

1. **Pin the target and the executed reference.** Record model, backend,
   hardware architecture (Metal: MLX `architecture` string such as
   `applegpu_g17d`; CUDA: SM version and SM count), precision, workload, and
   public API. Pin the original reference, EngineTailor candidate commit,
   APXinf base commit, weights, and runtime environments. Read the frozen
   contract and trial runner flags (low-memory modes, parity seams, compile
   scopes, SDK versions), not just summaries.
2. **Identify the actual delta and its equivalence class.** For an existing
   APXinf model, port only missing mechanisms. For a new model, establish a
   replayable complete reference; kernel/block evidence is not model evidence.
   Classify the candidate against the reference: bitwise identical, reordered
   arithmetic, or decision-changing. Port the reference path first and keep it
   selectable whenever the fast path changes reduction order or precision.
3. **Map native execution and the checkpoint.** Map computation regions,
   state/weight lifetimes, safe backend calls, and gaps. Families own
   mathematics, schedules, and request state; backends own device mechanisms
   and safe fused kernels. Account for every stored tensor (consumed,
   explicitly skipped, or rejected) and reproduce weight preparation order.
   Do not wrap an external Python engine or invent a monolithic universal
   Engine.
4. **Implement by dependency.** Separate SDK/backend prerequisites, complete
   model integration, and performance changes when helpful. Dependencies must
   be merged or verified in the stack. Remember that a process-wide change in a
   lower branch (allocator cache limit, shared kernel or bridge) reaches
   branches above — re-run upper-branch gates after rebasing/merging upward.
5. **Revalidate in APXinf — parity gates plus 5-Axis Serving-Reality Audit.**
   Register gates and the timing baseline before the port produces output; do
   not widen tolerances afterwards. Compare the port against the candidate
   while retaining the original quality bar, and report functionality and
   performance separately.
   Before signing off on a production serving port, run the **5-Axis
   Serving-Reality Audit** (canonical protocol in
   `skills/enginetailor-serving-opt/references/serving-audit-matrix.md`) to
   catch failures invisible in EngineTailor's minimal single-turn harness:
   - *Multi-turn stateful prefix reuse:* inventory every non-KV mutable state
     (ShortConv, SSM/GDN, SWA ring cursors) and pass a warm-vs-cold identity
     test after non-zero decode tokens and after cache compaction.
   - *Long-context memory wall & KV bandwidth slope:* run a context ladder up
     to `>=80%` device RAM; verify windowed/SWA layers remain $O(W)$ rather
     than growing $O(N)$ into swap, and measure effective global KV bandwidth.
   - *Production sampling coverage:* verify `T>0`, `top_k`, `top_p`, and `seed`
     do not silently fall back to un-accelerated 1-token sync decode when
     speculative acceleration is claimed.
   - *Multi-request ragged batching:* check whether concurrent unequal-length
     requests share weights/MoE deduplication with per-slot parity.
   - *Host/API & cold-start graph envelope:* measure real server/tokenizer
     overhead and ensure variable-width compiled paths do not regress default
     cold-start TTFT.
6. **Deliver, link back, and hand off post-migration optimization.** Bind
   results to the final commit and binary. Commit only maintained code, tests,
   documentation, and attribution; keep weights, captures, logs, and agent
   state out of product PRs. Follow [Contribute the implementation, not its
   history](#contribute-the-implementation-not-its-history). If the Step 5
   audit uncovers substantial serving-only headroom (e.g., SWA Ring-KV,
   long-context TG-staged attention, tree verification, quantized Global KV, or
   ragged continuous batching), hand off to **`enginetailor-serving-opt`**
   rather than bloating the minimal EngineTailor harness to emulate a serving
   engine.

Missing references, required native execution, or acceptance evidence are
explicit blockers. Do not hide them by loosening gates, silently falling back,
or truncating outputs.

## Hardware coverage

An EngineTailor candidate is evidence only for the architectures where it was
measured and qualified; the fastest kernel or precision can differ across
chips.

- On a measured architecture, port the candidate and rerun APXinf gates there.
- On an unmeasured architecture, rerun the same gates before listing it as
  supported, or keep the existing default path and report it as unqualified. A
  load-time equality probe proves numerical equality, not speed.
- Key architecture-dependent choices (tile/threadgroup geometry, split factors,
  compile boundaries, tensor-core/NAX use, GPU/ANE placement) by device
  capabilities beside the kernel, with the existing default elsewhere.

## Contribute the implementation, not its history

APXinf receives the cleanest maintained implementation for each device, not the
internal search trace that found it. In APXinf code, variant names, kernel
headers, docs, commit messages, and PR text:

- Name compositions by what they do and select them by device facts (for
  example `auto` per architecture plus `reference`). Never expose internal
  campaign or candidate IDs as variant names.
- Describe the comparison target as "the reference implementation" and name
  branches by function.
- Keep the mapping from APXinf compositions back to EngineTailor candidates on
  the EngineTailor side (or in git-ignored local notes).
- Before pushing or editing a PR, grep added lines (`git diff <base>..HEAD`),
  commit messages, and PR text for leaked internal candidate IDs or machine
  paths.

## Device jobs & macOS notes

- Take the host's shared device lock before timing, and keep builds low
  priority while measurements run.
- Give each attempt a fresh run directory and key completion/failure checks to
  that directory so earlier logs cannot trigger false matches.
- On macOS, SIP strips `DYLD_*` when launching protected binaries including
  `/usr/bin/time`, `/usr/bin/python3`, `caffeinate`, `nice`, and `env`. Wrap
  memory-footprint measurements as `/usr/bin/time -l sh -c "DYLD_LIBRARY_PATH=... <bin>"`.

## Backend notes

- **Metal:** Read [Metal migration notes](references/metal.md) and the target
  checkout's MLX/Metal guide.
- **CUDA and others:** Apply this workflow with the target checkout's backend
  guides. Do not transfer Metal compilation, memory, or numerical assumptions
  across backends.
