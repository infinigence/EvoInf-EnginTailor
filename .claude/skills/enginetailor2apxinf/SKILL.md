---
name: enginetailor2apxinf
description: Port a pinned EngineTailor model or optimization into APXinf, audit production serving-reality gaps (multi-turn prefix-cache state integrity, long-context memory walls, non-greedy sampling coverage, continuous batching), and hand off residual serving-only headroom for post-migration optimization. Use for cross-project handoff, native integration, validation, and dependency-aware PR preparation. The workflow is backend-neutral; Metal migration notes are currently available.
---

# EngineTailor2ApxInf

Turn an EngineTailor candidate into a maintainable APXinf-native implementation.
Transfer mechanisms, not qualification claims. Cite EngineTailor measurements only
as labelled provenance (device, baseline, statistic); APXinf results come from
re-measurement in APXinf.

## Authority and scope

- Locate both worktrees and read their applicable `AGENTS.md`. Check APXinf main, existing implementations, and related PRs. Distinguish merged support from proposed support; do not automatically switch or overwrite branches.
- Follow the target checkout's `skills/model-port-workflow/SKILL.md` and its linked architecture, lifecycle, execution, and kernel guides. Follow moved documentation rather than copying its rules here.
- If guides disagree, inspect the maintained implementation and recent changes. Report unresolved ownership conflicts rather than choosing an outdated backend by habit.
- Perform only the requested stage. A planning request does not authorize implementation, device experiments, or publication. When invoked in a continuous execution session (for example `/goal` or a direct migration run), drive the vertical transfer loop end-to-end (`short-window reference parity -> proven bit-exact EngineTailor kernels -> full-matrix parity closure -> opt-in quantized lane -> 5-axis serving audit`) instead of stalling on an orthogonal long-context defect while exact decode kernels remain unported.
- APXinf opens a model-port review only after replay passes. Open an earlier draft only when the user asks; mark it Draft, say it has not run on the device, and list the pending gates and queued jobs.

## Workflow

1. **Pin the target and the executed reference.** Record model, backend, hardware, precision, workload, and public API. Identify hardware by the backend's architecture facts (Metal: the MLX `architecture` string; CUDA: SM version and SM count) for the reference run, the EngineTailor campaign, and every intended APXinf device, and check [hardware coverage](#hardware-coverage). Pin the original reference, EngineTailor candidate, APXinf base, weights, and environments. Read the frozen contract, final result, and supporting evidence. A recent directory or worker claim is not acceptance. Read the trial runner that produced the evidence: its flags (for example low-memory modes), parity seams, compile scopes, and installed package revisions can differ from library defaults. When several candidates exist or a campaign is still running, choose the target by a stated rule over existing complete-model evidence, and freeze it before the port produces output. Recheck the campaign's maintained engine before each publication step. If a later merge replaces the target there, stop porting the retired candidate. With the owner's approval, refreeze on the maintained engine, keep only compositions that are the reference or still maintained, void gates that compare against the retired candidate, and record the change as a deviation. Ask only for missing choices that affect the contract.
2. **Identify the actual delta, its equivalence class, and the transfer order.** For an existing APXinf model, port only missing mechanisms. For a new model, establish a replayable complete reference; kernel/block evidence is not model evidence. Classify every EngineTailor mechanism against the reference: bitwise identical, reordered arithmetic, or decision-changing, and list each mechanism's measured EngineTailor share (Default-Lossless fused kernels and Opt-In quantized lanes separately).
   - **Do not serialize exact kernel transfer behind orthogonal long-context bugs.** Port the reference path first until short/medium-window parity (for example 1K/4K) is green. Once short-window reference parity holds, **do not block porting proven, bit-exact EngineTailor decode/layer kernels** behind an orthogonal long-context prefill or sparse-boundary parity defect: port and verify those bit-exact kernels in descending order of measured share on the green windows and unit fixtures, while closing the remaining long-context defect in parallel or next. Keep decision-changing / quantized opt-in lanes and final release qualification gated on full-matrix parity.
   - **Transfer proven EngineTailor kernels verbatim before inventing APXinf-only rewrites.** When the APXinf reference is >1.3× slower than the pinned EngineTailor engine, port the EngineTailor candidate's already-verified fused kernels first instead of spending budget on new operator reformulations or host-graph micro-tuning.
   - **Fast inner loop:** debug parity seams and verify fused kernels on 2-layer or single-op unit fixtures first; treat full multi-ten-GB checkpoint reloads as confirmation, not as the debugging loop.
   - A bitwise-identical fast path may be enabled by a load-time equality probe with a fallback; any other candidate keeps the reference composition selectable. Reuse weights and datasets in place. Preserve failed runs and approved exceptions.
3. **Map native execution and the checkpoint.** Map computation regions, state/weight lifetimes, safe backend calls, and gaps. Choose the task's public contract; review missing interfaces instead of forcing image/audio into text generation. Families own mathematics and schedules; backends own device mechanisms. Reuse registration and public entry points. Do not wrap an external Python engine or invent a universal Engine. Account for every stored tensor: consumed, explicitly skipped as unused, or rejected. Reproduce the reference's weight preparation order (for example casts before derived tensors) and check any layout heuristic tensor by tensor. Handle missing files, such as a tokenizer or top-level config, explicitly. If the reference deviates from the official model, keep its behaviour for parity, report the deviation, and fix it in a separate gated change.
4. **Implement by dependency.** Separate SDK/backend prerequisites, complete model integration, and performance changes when useful. Small changes need not become multiple PRs. Dependencies must be merged or actually integrated and verified. Migrate callers with public-contract changes. Share implementations only when their semantics match. For stacked work:
   - Stack branches that extend the same registration point (operator tables, result enums) in order.
   - A branch's SDK pin fixes the SDK of its tests and device jobs. Equal signatures across versions do not imply equal behaviour.
   - Fetch and compare remote heads before stacking; others may repair dependencies concurrently. Reuse one conflict resolution across sibling branches.
   - Keep dependency merges below the reviewed commits, and name the commits to review. State conflicts with sibling PRs and central prerequisites such as option admission.
   - A change in a lower branch that acts on the whole process or on shared paths (an allocator cache limit set at load, a shared kernel or bridge) reaches the branches above. After merging it upward, rerun the upper branch's gates on its own device; its earlier timing evidence no longer describes the merged code. Clef's 1 GiB cache cap (#147) applies to every composition; in #148's local merge it reaches the M4 composition, whose latency gate had not completed on 2026-10-20.
5. **Revalidate in APXinf — parity gates plus serving-reality audit.** Register gates and the timing baseline before the port produces output; do not change them afterwards. Compare the port against the candidate while retaining the original quality requirements. Record reference fixtures with the reference's library versions. Follow repository gates for operators, complete models, resources/state, and supported public interfaces. Name the measured baseline and timing scope; do not compound unrelated gains. Report functionality and performance separately, while enforcing explicit release gates.
   - **Bind gate metrics and A/A drift checks to the phase under test.** Judge decode optimizations on warm decode TPOT and its own A/A noise floor—never reject a decode win because prefill TTFT has higher host drift. Report prefill TTFT separately as a no-regression guardrail. When the host's A/A noise floor exceeds the default drift ceiling, re-calibrate the tolerance from the measured A/A distribution rather than discarding valid measurements.
   Before signing off on a production serving port, run the **5-Axis Serving-Reality Audit** (defined canonically in `skills/enginetailor-e2e-pipeline/references/post-migration-serving-stage.md`) to catch issues invisible in EngineTailor's minimal single-turn harness:
   - *Multi-turn prefix-cache state integrity:* inventory every non-KV mutable state (ShortConv, SSM/GDN, SWA ring cursors) and pass a warm-vs-cold identity test after non-zero decode tokens and after cache compaction.
   - *Long-context memory wall & KV bandwidth slope:* run a context ladder up to `≥80%` device RAM; verify windowed/SWA layers stay $O(W)$ rather than growing $O(N)$ into swap, and record effective global KV bandwidth.
   - *Production sampling coverage:* verify `T>0`, `top_k`, `top_p`, `seed` do not silently fall back to un-accelerated 1-token decode when speculative acceleration is claimed.
   - *Multi-request ragged batching & cold-start envelope:* check whether concurrent unequal-length requests share weights with per-slot parity, and verify variable-width compiled paths do not regress default cold-start TTFT.
6. **Deliver, link back, and hand off post-migration optimization.** Bind results to the final source and binary. Recheck affected behavior after code/environment changes. Commit only maintained code, tests, documentation, and attribution. Check weight and reference licenses; ship no restricted weights, and credit adapted code in NOTICE in one neutral line ("Portions adapted from EngineTailor (MIT), Copyright ..."), keeping third-party notices. [Contribute the implementation, not its history](#contribute-the-implementation-not-its-history). Record the downstream PR/commit, validation scope, and limitations where the EngineTailor owner directs; if no location is defined, report the links and ask instead of inventing a record. Preserve frozen results; do not maintain a second production copy. If the Step 5 serving-reality audit exposes substantial serving-only headroom (e.g., SWA Ring-KV, long-context TG-staged attention, tree verification, quantized Global KV, or ragged continuous batching), hand off to Stage 8 of `enginetailor-e2e-pipeline` rather than expanding the minimal EngineTailor harness to emulate the serving engine.

Missing references, required native execution, or acceptance evidence are explicit blockers.
Do not hide them by changing gates, silently falling back, or shortening outputs.

## Hardware coverage

An EngineTailor candidate is evidence only for the architectures where it was searched and qualified; the fastest implementation can differ between devices. Before porting, list each target architecture and whether the candidate was measured there.

- On a measured architecture, port the candidate and rerun the APXinf gates there.
- On an unmeasured architecture, run the same gates before listing it as supported, or keep the existing default path there and report the device as unqualified. A load-time equality probe does not establish speed.
- Do not carry architecture-dependent choices to another architecture without measurement: tile and threadgroup shapes, split factors, compile boundaries, MPP or tensor-core use, and GPU/ANE placement. Express each as a policy beside its kernel, keyed by the backend's device facts, with the measured value per architecture and the existing default elsewhere. Metal facts are `MetalDeviceCaps` ([#143](https://github.com/infinigence/ApxInf/pull/143), proposed); CUDA facts are `CudaDeviceCaps`.
- A choice that keeps reduction order and rounding needs the timing gate on each architecture; one that changes them also needs numerical qualification there.
- Record references per device; stock outputs can differ between devices.

## Contribute the implementation, not its history

APXinf receives the best implementation for each device, not the research that found it (owner rule, 2026-10-18). In APXinf code, `model_variant` names, type and constant names, kernel headers, docs, NOTICE, commit messages and PR titles, bodies and comments:

- Name compositions by what they do and select them by device facts (for example `Gpu`, `GpuAneNeurons`; `auto` per architecture, plus `reference`). Do not expose candidate IDs as variants.
- Do not write EngineTailor campaign, candidate or kernel-tag identifiers (for example `g20`, `C14`, `A04`, `m4a012`, `stk011`, `s28`), branch names, candidate SHA-256s or the word "frontier". Describe the comparison target as "the reference implementation".
- Name new APXinf branches by function too (for example `metal-clef-gpu-ane-m4`).
- Keep the mapping from APXinf compositions to EngineTailor candidates on the EngineTailor side (its issue or PR) and in git-ignored `devlocal/` notes. Keep the identifiers in `devlocal/` scripts and logs there, too.
- Before every push and PR edit, search the branch's own added lines (`git diff <base>..HEAD`, added lines only), new commit messages and the PR text for these identifiers. Pre-existing upstream text is not this rule's scope.

If published branches or PRs already carry such identifiers:

1. Fix each branch bottom-up in the stack with a cleanup commit, then merge it into the branches above. Keep outputs unchanged and rerun the affected unit tests; build each branch against its own SDK pin.
2. Edit PR titles and bodies, and your own PR comments. Keep the measured numbers and conclusions; replace only the names.
3. Do not rewrite or force-push shared branches. Squash merge takes its message from the PR text. Rewrite commit messages only on a branch nobody else has fetched or pushed, and compare the remote head first.
4. Recheck on GitHub after editing, not only locally.

## One handoff record

Use the artifact location prescribed by the target's `AGENTS.md`, currently `devlocal/<feature>/`.
Reuse the existing record; otherwise a single `PORT.md` is sufficient:

| Field | Contents |
| --- | --- |
| Target | Model, backend, hardware architecture, precision, shapes, public input/output |
| Hardware coverage | Per target architecture: where the candidate was measured, which APXinf gates passed, and the path used elsewhere |
| Sources | Reference/candidate/base identities, executed flags and seams, weights/data locations, licenses |
| Target freeze | Chosen candidate, selection rule, rejected alternatives, date |
| Public naming | The APXinf composition name and `auto` architectures for each candidate (this mapping stays out of APXinf) |
| Contract | Quality rules, performance metric, resource limits, exclusions; registration date before any port output |
| Mapping | Existing capabilities, gaps, PR dependencies, blockers |
| Deviations | Each departure from the plan or the reference, with its reason |
| Evidence | Replay commands, results, matching source/binary and device |

Keep weights, captures, experiment logs, temporary adapters, and agent state out of product PRs.
Link later handoffs to this record instead of duplicating status files.

## Device jobs

- Queue behind running measurements, take the host's shared device lock, and keep builds at low priority while timing campaigns run.
- In each job, wait on done files or process IDs rather than process-name patterns, check the SDK version, record the head SHA, and write outputs under a `devlocal/` run directory.
- Give every attempt a fresh run directory and key completion and failure checks to it. A check that searches a shared log also matches an earlier attempt's lines: on 2026-10-20 one waiter matched the previous attempt's `Traceback` and one monitor its `FAILED`, and both returned at once (seen in the session; not saved).
- Before Core ML device jobs, check free disk, local Time Machine snapshots and purges since the last E5 cache reset (apple-ane lessons L51; measurement-design `scripts/host_check.py`). Do not run disk-wide scans on a host while it times.
- Do not edit a running job script; stop it and restart it.
- Check that copies reached the device host. In zsh, write `${host}:path`; `$host:A...` applies the `:A` path modifier and copies locally. On macOS, SIP strips `DYLD_*` variables when a protected program starts, including `/usr/bin/python3`, `time`, `caffeinate`, `nice` and `env` itself; everything that program launches loses them. Launch helpers from another interpreter, or pass the variable as an argument after the protected program. Test binaries without an MLX rpath then fail with `Library not loaded`.
- Capture CPU-only reference fixtures in the reference environment.

## Backend notes

- **Metal:** Read [Metal migration notes](references/metal.md) and the target checkout's MLX/Metal guide.
- **NVIDIA and others:** Use this workflow and the corresponding APXinf backend guides. No dedicated experience notes exist here yet. Do not transfer Metal compilation, resource, or numerical rules. Add a backend reference after actual migration work supports it.

## Completion report

Briefly state the migrated scope, verified revision, the architecture of each verified device, unqualified target devices, performance metric, remaining gates, queued jobs, and PR dependencies. Confirm that the published code and PR text carry no EngineTailor candidate identifiers, and say where the composition-to-candidate mapping is recorded.
Distinguish implemented capability, instance readiness, hardware qualification, and publication. CPU/mock tests do not qualify devices or complete models.
Invoking this skill does not authorize commits, pushes, PR merges, or new optimization campaigns.
