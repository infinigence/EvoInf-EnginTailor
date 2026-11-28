---
id: torch-compile-fusion-reopens-graph-replay-stop
op: e2e.pipeline
technique: torch-compile-inductor-fusion
bottleneck: compute-bound
hardware: sm_87 (Jetson Orin), torch 2.11+cu130
regime: frozen HF transformer stage (large-M prefill / dense forward), batch=1, fixed shape
verdict: WIN
effect: Pi05 L-prefix inductor fusion 277->237 ms; full e2e 450.8->414.4 (L-only) then owner bar 8e-3 unlocks STAGES=LA -> 383.9 ms (≈ mizar cold-compile 383)
evidence: gate_pi05 relerr 7.812e-3 PASS @ bar 8e-3; L-only was 3.906e-3 @ 5e-3; kill-switch STAGES=L / COMPILE=0 retained
source: task/pi05-enginetailor-orin-torch-compile + owner compiled-a-accept 2026-07-24
date: 2026-07-24
model-scope: any frozen HF-transformer stage run through inductor (Gemma/SigLIP/Llama prefill); the reopen logic generalizes to any compute-bound stage a graph-replay STOP rejected
preconditions: a prior graph-replay/CUDA-graph attempt STOPPED the stage as "compute-bound" (replay ~1.0x); the stage has fusible non-GEMM work (RMSNorm, activation, residual, RoPE) inductor can merge into GEMM epilogues / fewer kernels; torch.compile must run under torch.no_grad() with NORMAL tensors (inference_mode tensors raise "cannot be saved for backward"); a relerr acceptance bar loose enough to absorb fusion's fp32-intermediate drift (bit-exact bars reject it; VLA bar may need owner raise twice — SDPA then compiled-A)
failure-modes: reduce-overhead cannot cudagraph a stage that mutates a captured input in place (a shared KV `.copy_`) -> "skipping cudagraphs due to mutated inputs", so default==reduce-overhead (fusion only) there; per-stage fusion drift STACKS against a tight razor (compiled-L over sdpa = 5.9e-3; over EAGER = 3.9e-3; compiled-A adds ~7.8e-3 — needs bar ≥8e-3); compiling a 10x-unrolled loop (denoise_all_steps) hangs inductor lowering -> compile the single step and reuse it in the loop
transfer: sm_100/Wall-OSS-0.5 fixed-shape action postfix 2026-07-29 HELD (52.438213->47.158296 ms, 10.068835%; 1,503 graph-child launches removed); Apple M4/MiniCPM5-2B BF16 2026-10-04 PARTIAL ADAPTATION of compiler-boundary hypothesis (worker2.059548%/manager2.004731%, separate40-arm sets; no prior MiniCPM replay STOP or Inductor API transfer)
---

A **graph-replay STOP that concluded "compute-bound" is not a torch.compile STOP.**
Capturing a stage as a CUDA graph and replaying the *identical* eager kernels
recovers only the launch/host-idle gap; if that gap is already hidden behind
large-M GEMMs the replay is ~1.0x and the stage looks "compute-bound." But
`torch.compile`/inductor attacks a *different axis*: it **fuses** the norm /
activation / residual / RoPE pointwise work into GEMM epilogues and emits fewer,
cheaper kernels — cutting the compute/memory traffic the replay left untouched.
On Jetson Orin (sm_87) the Pi05 L-prefix (Gemma-2B, M=968) that the
`graph-lprefix` STOP measured at **1.03x** under graph replay drops **12-15%**
(277 → 243/237 ms) under inductor fusion. **Before dismissing a stage as
compute-bound, separate the two mechanisms: graph replay tests launch overhead,
compile tests fusion. A 1.0x on the first says nothing about the second.**

**Prove inductor actually fires — do not trust a silent eager fallback.** On a CC
the torch build does not target (Orin sm_87, "not built for sm_87: JIT/fallback"),
`torch.compile` can silently graph-break to eager. Check
`torch._inductor.metrics.generated_kernel_count > 0` (here 130-147 fused triton
kernels) and `torch._dynamo.utils.counters["graph_break"]` (here 0). "Not enough
SMs to use max_autotune_gemm mode" is inductor *running* (it just declines GEMM
autotuning), not a fallback.

**Mechanics that bite on this box:**
- `torch.compile` raises *"Inference tensors cannot be saved for backward"* on an
  HF stack under `torch.inference_mode()`. Run the compiled region under
  `torch.no_grad()` with **normal** tensors — re-enter `inference_mode(False)` and
  `.clone()` the inference-mode inputs; allocate persistent buffers (shared KV,
  denoise cache) as normal tensors too.
- `mode="reduce-overhead"` (built-in CUDA graph) is **skipped** for a stage that
  mutates a captured input in place — the shared-`_KVBuffer.copy_` KV write logs
  *"skipping cudagraphs due to mutated inputs"* — so for the L-prefix
  `reduce-overhead` ≡ `default` (fusion, no cudagraph). A stage that reads its KV
  read-only (`use_cache=False`, the denoise step) *does* get cudagraphs.
- Compile the **single** repeated step, not a 10x-unrolled loop
  (`denoise_all_steps`) — the unrolled 180-layer graph hangs inductor lowering.

**The razor is per-stage and stacks — pick the attention backend to protect it.**
Fusion keeps fp32 intermediates, so it drifts from the reference's per-op bf16
rounding. Here compiled-L over **sdpa** attention (whose mem-efficient reorder is
already 4.4e-3) stacks to **5.9e-3 > the 5e-3 gate bar**; compiled-L over **eager**
attention (the oracle math, 0 reorder base) carries only fusion drift and lands at
**3.9e-3 < bar** — *below the tip's own 4.4e-3*, and eager is even faster than sdpa
under compile on this box. Keep the razor-breaching stage on its bit-identical path:
the A denoise stays the manual CUDA-graph replay (relerr contribution 0, sdpa for
speed), and compiled-A (7.8e-3) is wired but **default-OFF** (a bar-relaxation is an
owner call). Net default-ON WIN: **compiled-L(eager) + graph-A(sdpa) = 414.4 ms**.

## Transfer update — Qwen3.5 TP2 on SM100 (2026-08-11)

P14 tested the public SGLang whole-service compile switch on the pinned
Qwen3.5-122B-A10B FP8 TP2 service. Compilation capped at batch 8 failed during
decode CUDA Graph capture with an illegal memory access. Limiting the graph
ladder itself to batches through 8 reproduced the same failure. The unchanged
controls passed 18 frozen outputs across the two valid attempts.

This narrows the recipe: stage-local fusion remains a measured mechanism, but
it must not be generalized into a whole hybrid serving stack until the exact
compiled region is capture-safe. Reducing only the batch ceiling is not a
sufficient safety repair. Evidence:
`runs/qwen35-tp2-p14-torch-compile/RESULT.md`.

## Partial transfer: MiniCPM5-2B on Apple M4, 2026-10-04

MLX complete decoder-block compilation is independently admitted: two separate
counterbalanced40-arm sets give2.059548% worker and2.004731% fresh manager gains,
with432/433 registered quality, corrupt conviction and all16 full frozen-answer
reviews passing. The reusable distinction is compiler optimization versus replay
amortization; there is no measured MiniCPM replay STOP to reopen, no Inductor API
or CUDA launch attribution, and no transferred tolerance. Residual Add/cast/
square/reduction remain separate in the selected compiled graph. This result
supports the bounded compiler-body hypothesis, not every original precondition.

Complete independent evidence (`../campaigns/minicpm5-m4-agent-18h/measurement-review/BLOCK-ADMISSION-REVIEW.md`, not distributed),
archived result (`../runs/minicpm-decoder-block-compile/RESULT.md`, not distributed).
