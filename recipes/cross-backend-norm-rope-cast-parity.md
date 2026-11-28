---
id: cross-backend-norm-rope-cast-parity
op: rmsnorm+rope
technique: operation-order-matching
bottleneck: numerics-acceptance
hardware: applegpu_g13s (Apple M1 Pro, Metal 4)
regime: BF16 prefill+decode, B=1 and sequential B4
verdict: WIN
effect: public B4 62/64 FAIL -> 63/64 PASS; main stayed 126/128 and boundary counts stayed unchanged
evidence: exact enginetailor.models.mlx.gate GATE PASS plus evidence/{first_divergence.md,boundary_matrix.jsonl,final_gate.log}
source: task/qwen3-06b-m1pro-mlx-norm-cache-parity
date: 2026-07-24
transfer: Qwen3-0.6B / Apple M4 / BF16 (2026-10-02), runs/m4-compile-parity-seams: explicit cast/order retained during compiled-seam reuse, 220/222 bilingual real-question agreement unchanged and 16 frozen answers identical; supervisor independently verified; does not qualify previously failing short/long synthetic prompt scopes | MiniCPM5-2B / Apple M4 / BF16 / agent-v1 B1 ctx4096 o256 (2026-10-04), runs/minicpm-local-parity-compile; combined ordered local compilation plus instance-owned position tables HELD, worker2.498540% and fresh manager3.494724% request gains in separate40-arm v2 sets, upper95%0.979815/0.972367;430/433 EN262/262 ZH168/171, corrupt0/433, all16 complete frozen answers identical; independent quality green, integration b2b69a71, peak+47201228bytes; no separate seam/table gain attribution, no larger-graph or public-delivery qualification claim; MiniCPM retains its original cast-before-BF16-weight-multiply norm boundary | MiniCPM5-2B official BF16 DSpark / Apple M4 / agent-v1 (2026-10-06) HELD as same-input dtype/cast diagnostic discipline; OFF and tapped T1 both430/433 and ordered/original/per-row norm arrays equal, while first divergence is Q projection row geometry. Uniform M1 projections restore block429->430/433; this does not attribute repair to RMSNorm or transfer Qwen multiply order. Source95f6019, runs/minicpm-dspark-block-parity and fresh independent event122. | MiniCPM5-2B official BF16 DSpark / Apple M4 / macOS27.0.1 (2026-10-08) HELD for staged native casts in query-only RMSNorm128/RoPE MSL at ee7c2575: OFF/T1/block430/433, EN262/262, ZH168/171, 22 edges and complete semantic review pass. Worker40 ratio1.001584014/upper95 1.004486708 and independent40 ratio0.998293063/upper1.003965550 both reject source gain. Correctness transfer only; no isolated speedup or hardware ceiling. Evidence runs/minicpm-astra-msl-query-qualification and independent receipt486253bb.
model-scope: dense-transformer with RMSNorm and NeoX RoPE
preconditions: cross-backend BF16 comparison, formula-equivalent fused primitives, first divergence before attention/cache
failure-modes: changing only RMSNorm can move a different razor-thin logit tie; changing only RoPE may not repair the judged stage; re-run a held-out length matrix before composing
---

Two backends can implement the same written RMSNorm or RoPE formula while
placing BF16 casts at different points. That is enough to move a razor-thin
top-1 result even when epsilon, shapes, offsets, and masks are all correct.

On MLX 0.31.2, the stock fused RMSNorm normalized in FP32, cast the normalized
activation to BF16, and then multiplied the BF16 weight. The frozen oracle
multiplied the weight in FP32 and cast once at the end. At the first mismatching
decode layer this changed 254-255 of 1024 BF16 input-norm values. The stock
fused RoPE likewise differed from the oracle's explicit BF16 rotate-half order,
while an explicit MLX expression was exact on identical inputs.

The reliable procedure is:

1. Replay the frozen mismatch and compare identical BF16 inputs at each seam.
2. Match epsilon, reduction dtype, weight-multiply dtype, final cast, RoPE
   frequency construction, offset, and multiply/add order explicitly.
3. Keep the remedy uniform across layers, positions, prompt lengths, and cache
   states; never select it by a judged row or context.
4. Check attention and cache separately on identical inputs before rewriting
   them. Here 4-D native-GQA attention was exact/nearly exact and a fresh cache
   returned K/V exactly, so neither was touched.
5. Run a held-out prompt-length matrix and then the unchanged full gate.

The two operation-order fixes had to be judged as a composition. RMSNorm alone
made B4 64/64 but moved the held-out 512x16 slice from 15/16 to 14/16. RoPE
alone left B4 at 62/64. Together they preserved every public boundary count and
raised B4 to 63/64, clearing the unchanged 98% gate. This is correctness
substrate, not a latency claim; each new backend and model still needs its own
teacher-forced gate.

The 2026-10-08 query-only Metal trial (`../runs/minicpm-astra-msl-query-qualification/RESULT.md`, not distributed)
retained MiniCPM's own staged casts and native RoPE order. Its full model quality
and state checks passed, but both complete forty-arm studies failed the stable
gain rule. The independent receipt (`../campaigns/minicpm5-m4-astra-12h-20261008/independent-verification/minicpm-astra-msl-query-qualification/20261008T063020.932442Z-486253bb/receipt.json`, not distributed)
retains that failed performance result. This extends correctness evidence; it
does not convert the primitive timing improvement into an admitted source win.
