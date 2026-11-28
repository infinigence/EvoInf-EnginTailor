---
id: flashinfer-lprefill-attn-sm87-graph-coverage-not-kernel
op: attention.prefill
technique: kernel-substitution / backend-swap
bottleneck: graph-coverage (fusion), not the attention kernel
hardware: sm_87 (Jetson Orin, Ampere)
regime: prefill, B=1, M=968, GQA 8:1, head_dim 256, bf16, 18 L layers
verdict: CONDITIONAL
effect: FlashInfer ragged prefill (mask packed at plan) 13.3 ms/×18 = 1.497× mem-eff SDPA (20.0 ms) on the REAL L shape — a genuine attn-kernel win at head_dim 256 on sm_87 — BUT wiring it forces the L-prefix EAGER (FlashInfer is opaque to torch.compile), losing whole-prefix inductor fusion; net e2e 421.9 ms vs tip 365.2 ms = 0.866× (−56.7 ms REGRESSION). ⚠ FOLLOW-UP FALSIFIED the graph-coverage attribution: the full-step-graph consumer captured L+A+FlashInfer in ONE graph (PhyAI's exact mechanism) → 360.5 ms, still ~27 ms above PhyAI 332.8 → the residual is NEITHER graph-coverage NOR the attn kernel, it is a lower-level engine/scheduler/GEMM diff. Whole-step graph proven worth ~0 on enginetailor (per-step A-graph already captures the launch gap). See recipe `.../fullstep-graph` STOP + memory pi05-enginetailor-orin-fullstep-graph.
evidence: GATE PASS relerr 5.859e-3 @ 8e-3 (flashinfer fired 18× verified, no silent fallback); attn-only relerr vs eager 2.977e-3; microbench runs/pi05-enginetailor-orin-flashinfer-attn/{fi_microbench3.py}; e2e ab_e2e.log
source: runs/pi05-enginetailor-orin-flashinfer-attn, task/pi05-enginetailor-orin-flashinfer-attn
date: 2026-07-25
model-scope: gqa
preconditions: head_dim 256 + sm_87 (FlashInfer JIT builds a bf16 batch_prefill_...head_dim_qk_256... kernel for arch 87 — supported, NOT dead-on-arrival); the incumbent L attention is inductor-FUSED into the surrounding L-prefix (so a faster standalone attn kernel that graph-breaks the fusion loses more than it gains); attention is a small (<win-bar, ~15-20 ms) share of e2e wall
failure-modes: FlashInfer single_prefill with a dense custom_mask re-packs the mask PER CALL → 0.35× (a trap); use the ragged/paged WRAPPER and pack the mask once at plan() to reach 1.5×. Selecting flashinfer drops "L" from ENGINETAILOR_PI05_COMPILE_STAGES (opaque op cannot be traced) → the eager L-prefix costs ~56 ms of lost fusion. The real lever for the residual is a WHOLE-STEP CUDA graph over the L-prefill (PhyAI graphs the full step; enginetailor compiles L + graphs A separately), not a better attention kernel.
---

FlashInfer paged/ragged attention was landed on this sm_87 Orin box as the P1
consumer of the fair-anchor ENABLE (+31.9 ms enginetailor-vs-PhyAI flashinfer-only
residual at matched M=968). The screening gate (TASK §0) and the microbench (§2)
both **cleared**, but the e2e wiring (§3) is a **regression** — and that outcome
is the finding.

**§0 head_dim 256 on sm_87 — SUPPORTED.** The prior
`triton-flash-headdim256-sm87-shared-mem-floor` ANTI showed a *hand* Triton flash
overflows the 164 KiB shared budget at head_dim 256. FlashInfer's tuned FA2-class
kernel is a *different mechanism*: its JIT cache already holds a compiled
`batch_prefill_with_kv_cache_..._head_dim_qk_256_head_dim_vo_256_...` module for
arch `87`. head_dim 256 is not dead-on-arrival.

**§1 env — zero mutation of the shared `.venv-gr00t`.** FlashInfer 0.6.12 is
absent from the tip env. We make it importable by APPENDING a pinned build's
site-packages at the TAIL of `sys.path` (default: the on-box PhyAI reference
`.venv`, identical torch 2.11.0+cu130 / py3.12 stack; override via
`ENGINETAILOR_FLASHINFER_SITE`). The active env's own torch always wins; no pip
install/upgrade of any tip package. See `enginetailor/backends/pi05_flashinfer_attn.py`.

**§2 microbench — 1.497× ≥ 1.2× (clears).** Real L shape (M=968, hd256, 1 KV
head, GQA 8:1, enginetailor block-causal mask). `single_prefill` with a dense
`custom_mask` re-packs per call → 0.347× (a trap). The
`BatchPrefillWithRaggedKVCacheWrapper` packs the mask once at `plan()` → **13.3
ms/×18 vs mem-eff SDPA 20.0 ms/×18 = 1.497×**, relerr 1.47e-3.

**§3 e2e — 0.866× (REGRESSION, −56.7 ms).** The tip `torch.compile`s the WHOLE
L-prefix over *eager* attention (inductor fuses attention into the surrounding
GEMMs/norms). FlashInfer is opaque to `torch.compile`, so selecting it drops "L"
from the compiled stages and runs the L-prefix eager. Buying a 1.5× on ~15-20 ms
of attention while losing whole-prefix fusion nets **+56.7 ms** (tip 365.2 → 421.9
ms gpu). GATE PASS @ 5.859e-3; FlashInfer verified firing 18× (no silent
fallback).

**Conclusion.** FlashInfer landed as wired, gate-safe, default-OFF substrate. The
attn *kernel* clears 1.5× at hd256 on sm_87, but the standalone-kernel angle only
pays if the L-prefix stops being inductor-fused. **⚠ The original hypothesis here —
"the +31.9 ms residual is graph-coverage; the durable lever is a full-step CUDA
graph over the L-prefill" — was FALSIFIED by the `fullstep-graph` consumer:** an
L+A+FlashInfer whole-step graph (PhyAI's *exact* mechanism, FI verified in-graph)
reached only 360.5 ms, still ~27 ms above PhyAI's 332.8 ms, while the graph itself
bought ~0 ms (the merged per-step A-graph already captures the launch gap). So the
residual is **neither graph-coverage nor the attention kernel** — it is a
lower-level engine/scheduler/GEMM difference, outside bf16-cold-graph scope. Do NOT
reopen whole-step-graph or FlashInfer-in-graph for this target; both are proven ~0.
**Transferable lesson: don't attribute a residual to a mechanism until you
reproduce that mechanism and measure** (see recipe `fullstep-graph` STOP + memory
`pi05-enginetailor-orin-fullstep-graph`).
