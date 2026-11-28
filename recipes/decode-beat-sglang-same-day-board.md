---
id: decode-beat-sglang-same-day-board
op: gemm.decode
technique: measurement-pack
bottleneck: memory-bandwidth
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: decode, batch=1, graph gen@4k, same-day vs SGLang
verdict: CONDITIONAL
effect: 2026-07-26 tip 4c652e8 — RESIDUAL CLOSED ON DEFAULT PATH: enginetailor tip gen@4k warm-steady ~91.4 t/s vs same-day SGLang fp8 88.73 t/s = ~1.03x (cold first-triad 89.2 = 1.005x); up from C9's 0.912x on fc2db11 with NO new lever — tip evolution alone closed it. flashinfer-cudnn-tail REGRESSED same-session (93.7->85.5, -8.7%) — the +2.9% from 07-25 did NOT reproduce; do not widen it. (2026-07-25 tip fc2db11: enginetailor 78.3 vs SGL fp8 85.86 = 0.912x; cudnn-tail +2.9% that day.)
evidence: 2026-07-26 gate_qwen35 128 PASS 127/128=99.2%, Paris PASS, negative-control convicts 111/128=86.7%; enginetailor triad-medians 89.2/89.8/92.9/93.7 vs SGL fp8 tight 88.58/88.73/89.31; runs/sglang-decode-residual-close-r3/. (Prior: runs/decode-beat-sglang/.)
source: task/decode-beat-sglang RESULT.md
date: 2026-07-25
model-scope: Qwen3.5-2B hybrid decoder, graph decode path, 8GB WSL2 fp8 SGLang anchor
preconditions: same-calendar-day unload board, flock /tmp/enginetailor-rtx5070-gpu.lock, SGL fp8 mem-fraction-static=0.5, discard gen<50 thrash
failure-modes: SGL fp8 gen@4k drifts up day-to-day (80.58 on 07-24 -> 85.86 on 07-25) so the residual is a moving target — re-anchor same-day, never cite a stale SGL number; SGL bf16 mem=0.85 OOM-thrashes on this box (17-19 t/s, gen<50, discard) so the fair-bf16 arm falls back to 07-24 parity (enginetailor 71.1 ~ SGL 70.9)
---

The decode half of the beat-SGLang objective. Standing measurement pack + the
one legal, gate-safe lever wired for the next consumer.

## Same-day board (2026-07-26, tip `4c652e8`) — residual closed on default path

| stack | gen t/s @4k | notes |
|---|---:|---|
| enginetailor tip (lm_head fp8 + top4 `dot`), warm-steady | **~91.4** | triad-medians 89.8 / 92.9 / 93.7 (cold first-triad 89.2) |
| SGLang fp8 (`--quantization fp8`, mem=0.5) | **88.73** | process median-of-3, tight (89.31 / 88.73 / 88.58), avail mem 2.96 GB (no thrash) |

enginetailor tip / SGL fp8 = **~1.03×** warm (1.005× on the cold first triad). This is up
from C9's 0.912× on `fc2db11` — **the tip evolution between fc2db11 and 4c652e8
closed the residual with no new decode lever.** Fair basis: SGL's reported number
is its warm decode-loop median (it discards its cold first decode at ~23 t/s), so
match it with enginetailor warm-steady, not the cold first triad. Gate PASS 127/128,
negative control convicts 111/128.

### The preferred lever regressed — do not widen it

`ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail` (attn.v / gdn.a / gdn.b /
gdn.out → cuDNN) same-session A/B: baseline torch median **93.7** → cudnn-tail
**85.5** = **0.912× (−8.7%)**. The +2.9% measured on 07-25 did **not** reproduce.
cuDNN `mm_bf16` cannot beat torch `gemvx` at M=1 on this box/driver today —
reaffirms `decode-m1-gemv-vs-e2e-hbm` ANTI. **Widening the cudnn-tail role map to
byte-heavy roles is dead** (the base map already regresses).

### Attribution (Kineto, eager `forward_static` body @4k, 20 steps, tip 4c652e8)

| bucket | ms/step | share |
|---|---:|---:|
| **gemm/fp8** | 10.621 | **83.7%** |
| elementwise | 1.061 | 8.4% |
| gdn | 0.424 | 3.3% |
| attn (flash-decode) | 0.280 | 2.2% |
| repair/tail | 0.177 | 1.4% |
| norm | 0.113 | 0.9% |

Top leaf: bf16 `gemvx` **8.79 ms/step** (body GEMMs), Cutlass fp8 lm_head 1.64.
No legal non-STOP lever has ≥3% attackable headroom: elementwise (8.4%) is
fragmented copies already launch-fused under the graph (megakernel = STOP); gdn
(CuteDSL = STOP) and attn (split-K flash-decode already merged) are tiny;
lm_head repair/tail is 1.4% (< the 5% trigger, K-tuning already explored).

## Same-day board (2026-07-25, tip `fc2db11`)

| stack | gen t/s @4k | notes |
|---|---:|---|
| enginetailor tip (lm_head fp8 + top4 `dot`) | **78.3** | median-of-3 (78.3/78.2/83.2) |
| SGLang fp8 (`--quantization fp8`, mem=0.5) | **85.86** | benchmark-pass median-of-3 (85.37/85.86/88.60) |
| enginetailor bf16 (`ENGINETAILOR_QWEN35_DECODE_LM_HEAD=bf16`) | 73.9 | median-of-3 (73.8/76.9/73.9) |
| SGLang bf16 (mem=0.85) | *thrash* | 17-19 t/s, avail mem=0.00 GB after capture, gen<50 → discarded |

enginetailor tip / SGL fp8 = **0.912×** (~8.8% behind). lm_head fp8 buys +5.9% over the
bf16 lm_head arm (78.3 vs 73.9), confirming `selective-lm-head-fp8-decode` is
load-bearing on tip.

## The one legal lever measured (Board A, same-session)

`ENGINETAILOR_QWEN35_DECODE_GEMM_BACKEND=flashinfer-cudnn-tail`: 79.7 → **82.0** t/s
(+2.9%), gate PASS 127/128. Consistent with `decode-gemm-flashinfer-tail`
(~2.3% worker, noisy). **Insufficient**: below the ≥5% Board-A WIN threshold and
short of SGL fp8 ×1.01 (86.7). Keep default-OFF / opt-in.

## Why not the other levers

`decode-m1-gemv-vs-e2e-hbm` ANTI **reaffirmed**: the body decode GEMMs are at
the HBM floor under the graph; isolated M=1 GEMV wins do not compose to e2e, and
the flashinfer role-map (attn.v / gdn.a/b/out) touches only a slice of the
byte-bound path → the ~+2.9% e2e is exactly the ceiling the ANTI predicts. Do
not dispatch a bf16 GEMV / megakernel arm (also on the OBJECTIVE STOP list).

## Reopen / next consumer

Residual is bandwidth-bound and > any single legal decode lever on this tip.
Next legal consumer for a future task: expand the flashinfer-cudnn-tail role map
to more byte-heavy roles under same-session gate, or tune the lm_head fp8 repair
(`ENGINETAILOR_QWEN35_DECODE_LM_HEAD_TOPK_BF16` / `_REPAIR`) — only reopen for WIN if a
same-day board shows SGL fp8 back near ~80 t/s AND a role-map stack clears
×1.01 with GATE PASS + negative control.
