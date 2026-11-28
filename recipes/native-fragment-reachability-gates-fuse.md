---
id:          native-fragment-reachability-gates-fuse
op:          e2e.pipeline
technique:   op-fusion
bottleneck:  launch-bound
hardware:    sm_100 (SM100), sm_103 (SM103)
regime:      decode, batched B=16, any context (metric = graph-decode ms/step, prefill excluded)
verdict:     ANTI
effect:      of six merged env-gated native C-ABI ops (add-RMSNorm A/B, q/k-norm, RoPE+KV-store, bare KV-store, SwiGLU), ONLY native-swiglu is baked into the decode graph; the other five fire only in batched prefill (measured graph-decode calls: swiglu 144, others 0). A qknorm+rope_store fuse removes a real 160 KB/layer q,k write+reread (rope_store is the hottest native op, 22.5% of the fragment) but has ~0% ceiling on the decode metric because neither op is on that path.
evidence:    python -m enginetailor.tools.native_fragment --reachability (per-op regime-split call counts); gate 128 PASS all-native-OFF and all-native-ON, negative control convicts both; runs/qwen3-sm100-native-partial-assembly-claude-r2
source:      runs/qwen3-sm100-native-partial-assembly-claude-r2 (task/qwen3-sm100-native-partial-assembly-claude-r2)
date:        2026-07-25
model-scope: dense-transformer, gqa
transfer:    sm_103/GLM-5.2 2026-08-03 HELD (W13 M16/M32 leaf WIN, but actual TP8/DP8/EP8 serving routed local M1/M2 and emitted zero candidate hits; diagnostic throughput 518.5175 -> 517.9349 tok/s was not candidate evidence), sm_100/flux1-vae-sm100 RE-VERIFIED (matched the full 228-launch production trace to generated symbols and upstream decoder regions before nominating the seven reachable up3 GroupNorm/SiLU/residual chains; source availability alone was not treated as metric reachability); Apple M4/MiniCPM5-2B BF16 B1 2026-10-05 HELD as regime/source measurement discipline at1603e11f (415/417 full-step decode hits/four reused traces,zero selected block hits,native prefill/growth fallback; eager M1 decomposition was not assigned to the selected compiler's removable cost). Evidence runs/minicpm-final-profile and campaigns/minicpm5-m4-agent-18h/measurement-review/FINAL-PROFILE-REVIEW.md; logical counters are not physical shader counts,no transferred numeric ceiling or new gain. | MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) HELD as regime/source observation method at95f6019: full16 warmup/measured counters preserve four complete-step traces, ON hits142->284 normal and494->988 fixed without measured retracing; block alternative remains shadowed. Synchronized verify82.099505percent/90.079919percent is not physical shader reachability or removable ceiling. Evidence runs/minicpm-dspark-block-parity; residual attribution still pending. | MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-08) HELD as complete-consumer discipline: replacing 11844 logical prefix-view constructions with full-cache eval roots preserves all5680 census invocations but complete20-arm ratio1.006274517/upper95 1.019664449 fails nomination, with exact-capacity median1.032968864 above1.03. Logical source counts establish neither physical copies nor removable cost. No model gate/source admission or causal hardware ceiling; runs/minicpm-astra-target-eval-roots-prepared/evidence/final-audit.json.
preconditions: native ops wired through a backend seam that only ONE regime calls (here forward_prefill_batched); a primary metric that excludes the reaching regime (graph-decode ms/step excludes prefill); a partial-fragment harness able to split per-op dispatch counts by regime (capture vs prefill)
failure-modes: a set env flag is NOT execution — the megakernel prelude (ENGINETAILOR_BP_SGL_QK_FUSE=1) bypasses the native qknorm/rope_store seams even with the flags ON; native-swiglu's seam falls back to flashinfer SILENTLY (no AOT twin), visible only as a zero CALL_COUNT; CUDA-graph replay does not re-enter Python, so count dispatches during CAPTURE, not replay
---

# Reachability, not flag state, gates an op-fusion's ceiling on a metric

**The transferable move.** Before nominating an adjacent-op fusion for a target
metric, prove — by *regime-split per-op call counts*, not by which env flags are
set — that both ops actually execute on that metric's path. The fusion's
zero-cost ceiling on a metric equals *(removable native↔native boundary time on
that metric's path) / metric*. If either op is reached only by a different
regime, that boundary time on the metric's path is **0**, and the ceiling is 0%
no matter how expensive the op is standalone.

## Why it works (mechanism)

A partial-fragment harness (`enginetailor/tools/native_fragment.py`) assembles the six
merged torch-free native C-ABI ops on real B=16 decode-shaped rows and, with all
flags ON, counts each op's dispatches during (a) graph-decode **capture** and
(b) batched **prefill**. On current Qwen3-4B tip:

| native op | graph-decode calls | prefill-seam calls |
|---|---|---|
| swiglu | 144 | 0 |
| qknorm / rope_store / kvstore | 0 | 144 |
| add-RMSNorm A / B | 0 | 288 |

The decode graph body (`forward_static_batched`) does q/k-norm via the SGL-fused
megakernel or `self._norm`, RoPE via `apply_rope`, and KV-append via
`index_copy_` — **none** routes through the `sgl_jit_ops.*` seams the native
qknorm/rope_store/kvstore adapters intercept. Those seams live only in
`forward_prefill_batched`. So the native ops are prefill substrate; only
`native-swiglu` (via the MLP registry at the decode `self._swiglu` call) is on
the graph-decode metric path — and its neighbors there are the gate_up and down
GEMMs (external, non-native), so it has no native↔native boundary to fuse.

The historical −13.7% B16-decode headroom that motivated a native fuse
(EXPERIENCE 2026-07-17) came from *decode-path* fusions of the SGL-fused
megakernel + combined-KV buffer + flashinfer-swiglu ([[qk-norm-rope-fusion-under-graph]],
[[kv-write-fusion-combined-buffer]]) — a **different substrate**. The native
C-ABI ops never inherited that decode reachability.

## Steps

1. Build/point a fragment harness at the merged ops; run it with all flags ON.
2. Split call counts by regime (snapshot counters before/after capture vs before/
   after prefill). Capture-time counts = baked into the graph = on the decode
   metric; prefill-only counts = off it.
3. Compute the fuse ceiling as removable native↔native boundary time **on the
   metric's path** ÷ metric. Nominate the fuse only if ≥ the task bar.

## Gotchas

- **Flag ≠ execution.** Prove with counts. The megakernel selector
  (`ENGINETAILOR_BP_SGL_QK_FUSE`) and the mode selector (`ENGINETAILOR_BP_SGL_MODE`) decide whether
  the separate native seams fire at all; only `mode=store` reaches bare kvstore,
  only `qk_fuse=0` reaches separate qknorm+rope_store.
- **Priority shadowing.** With both add-RMSNorm A and B ON, A wins (seam checks A
  first) so B shows 0 in-model — not a fallback; isolate B with A OFF.
- **Reopen evidence.** This ANTI flips if a tip change routes the native
  qknorm/rope_store into the *decode* graph (a native decode prelude replacing
  the megakernel), or if the campaign retargets its primary metric to
  prefill/TTFT latency — where the measured ~0.06 ms/layer qknorm→rope_store
  boundary at B=16 (and larger at prefill token counts) IS exposed.

## Transfer: GLM-5.2 on SM103

The same mechanism held on a different model, architecture, and integration
seam. A DeepGEMM W13 BM128→BM32 candidate passed production-ABI correctness
and won its isolated M16/M32 portfolio: W13 p50 improved 8.2501%, the graph
containing region improved 5.8934%, and NCU duration improved 13.9235%.

The checkpoint-backed TP8/DP8/EP8 server did not execute that portfolio. Its
actual per-rank local token bucket was M1/M2, while the candidate registry and
ABI admitted only M16/M32. Server logs emitted `moe_no_spec` for M1/M2 and
zero `moe_masked/block_m32` hits. The near-flat diagnostic throughput is not a
candidate A/B because candidate code never ran. The result strengthens the
recipe: **record actual distributed local shapes and path hits before treating
global batch as the kernel's M or spending a profiler budget on the leaf.**

Evidence: `runs/glm52-sm103-local-retrospective-20260809/RESULT.md`.

The 2026-10-08 full-cache-root screen (`../runs/minicpm-astra-target-eval-roots-prepared/RESULT.md`, not distributed)
counted 11,844 source-level view constructions before changing one eval-root
expression. All 5,680 warm/measured invocations retained complete content and
state. The complete twenty-arm audit (`../runs/minicpm-astra-target-eval-roots-prepared/evidence/final-audit.json`, not distributed)
rejected nomination: ratio 1.006274516712, upper95 1.019664448618, and the
exact-capacity guard also failed. Those logical views were never proved to be
physical copies or additive removable cost. The screen gives a bounded
counterexample to counting source operations as savings; it does not establish
that every cache/state optimization is impossible.
