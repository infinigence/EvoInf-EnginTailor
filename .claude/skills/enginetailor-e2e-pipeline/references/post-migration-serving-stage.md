# Post-Migration Serving-Engine Optimization Stage

Minimal-substrate optimization (EngineTailor's single-turn, fixed-shape,
short-context, greedy batch-1 harness) is ideal for fast kernel discovery, but
it structurally cannot expose five classes of production bugs and optimization
headroom that appear only after porting into a mature inference engine (APXinf,
SGLang, vLLM).

This reference defines the **5-Axis Serving-Reality Audit**, the **Post-Migration
Test Matrix**, and the **Track Discipline** for Stage 8 of
`enginetailor-e2e-pipeline`.

---

## 1. Evidence: What the minimal harness structurally missed (Inkling-2-Mini, M5 Ultra)

Observed on `thinkingmachines/Inkling-2-Mini` (48-visit looped hybrid 40-SWA /
8-Global Attention + 192 causal `ShortConv(K=4)` + NVFP4/MXFP8 MoE + 3-layer
DSpark MTP) ported to APXinf on Apple M5 Ultra (`applegpu_g17d`, 96 GB unified
memory; APXinf PRs `#255`, `#270`, `#271`, `#274`):

| Serving-only finding | Why the minimal harness missed it | Serving test that caught it | Verified mechanism & impact |
|---|---|---|---|
| **Hybrid `ShortConv` prefix-cache leakage** | Minimal harness runs cold single-turn prompts; never calls `trim_to(LCP)` after decoding $D$ tokens | Multi-turn warm-vs-cold greedy identity (`pelican.svg`, Turn 1 decode → Turn 2 `trim_to`) | Snapshot/restore all 192 `ShortConv` states (`3.83 MB/cp`) at chunk/tail/`n_prompt` boundaries → 0 drift, 99.5% hit, 26K warm TTFT `2.43s → 0.28s` (`8.79×`) |
| **96 GB unified-memory swap cliff at 317K** | Minimal bench runs 1K–4K prompts where 40 SWA layers allocating full-sequence KV cost `<1 GB` | Cold context ladder to `≥80%` RAM with macOS `phys_footprint` (`192 KiB/tok` vs theoretical `32 KiB/tok`) | 40-visit SWA Ring-KV (`cap=8192`, `1056`-tok compaction tail + `SwaKvSnapshot`) → 128K RAM `49.4 → 28.5 GB`, 320K `87 GB+swap (1.0 tok/s) → 35.7 GB (126.6 tok/s)`, 0 swap |
| **Long-context global-KV LSU thrashing (`≥32K`)** | At 1K–8K context, global KV is `<2%` of cycle bytes, masking strided-load inefficiency | 64K–245K TPOT intercept--slope regression (effective KV BW = `454 GB/s`, only `51.8%` of `876 GB/s`) | Adaptive 2-pass `XATTN`: `<32K` zero-barrier contiguous `vec4` (`mode=1`), `≥32K && L≥3` ping-pong `uint4` TG staging (`mode=2`, `TK_STAGE=16`) → 128K `med_cyc 46.59 → 34.57 ms` (`-25.8%`, `266.4 tok/s`, bit-exact) |
| **Non-greedy sampling fallback to 1-token sync** | Minimal harness evaluates greedy (`T=0`) teacher-forced / argmax decode only | Live serving & `--sample-test` parity (`T=0.7`, `top_p=0.95`, `top_k=40`, `seed`) | Counter-based `SplitMix64` Gumbel-Max speculative verify + sparse GPU nucleus compaction → `3/3 exact=true diff=none`, `80 → 152–160 tok/s` |
| **Apple M5 BF16 vs INT8 KV crossover** | Microarchitecture-specific conversion cost only shows up at real long context + wide verify (`L=10`, 30 simdgroups) | Paired 128K/320K BF16 TG-staged vs symmetric Q8 Global KV (`16.5 KiB/tok`) parity + latency | On `applegpu_g17d`, native 1-cycle `bfloat4 -> float4` keeps BF16 TG-staged fastest at 128K; `KV_QUANT=q8` is opt-in capacity champion (`31.89 GB` & `151.1 tok/s` @ 320K, `>3.5M` ctx, 100% token-exact) |
| **Cross-request ragged continuous batching** | Minimal harness is strictly `B=1` single-request | `B=1,2,4,8` unequal-length (7.3K–15.4K) ragged batch benchmark + all-slots `bit_exact` check vs `B=1` | Single-launch `BATCH_IND` ShortConv + shared Dense/LM-Head + cross-request deduplicated `slot_m4` MoE → `B=8: 261.1 tok/s` BF16 (`3.24×`, all slots `bit_exact=true`) / `276.0 tok/s` Dense Q8 |

---

## 2. The 5-Axis Serving-Reality Audit (`serving-audit`)

Run this `diagnostic` + `calibration` task **immediately after** the migrated
model passes parity in the target serving engine, before dispatching any
`serving-opt.*` direction. Every axis must produce either a measured PASS or a
registered headroom/defect direction.

| Axis | What to test in the serving engine | Mandatory falsifier / pass bar | Typical headroom if it fails |
|---|---|---|---|
| **1. Multi-turn stateful prefix reuse** | Prefill prompt $P$, decode $D \ge 64$ tokens (and across ring/eviction compaction if bounded), then send Turn 2 sharing $\ge 90\%$ of $P$. Compare warm vs cold output. | **100% greedy / seeded token identity** warm vs cold; warm TTFT matches tail-only prefill. Any divergence is a P0 defect. | Snapshot/restore all non-KV mutable states (ShortConv, SSM/GDN, SWA ring cursors, RoPE/position offsets) atomically with KV `trim_to`. |
| **2. Long-context memory wall & KV BW slope** | Cold context ladder from 4K up to `≥80%` of target device RAM (e.g., 128K–320K on 96 GB). Measure process `phys_footprint` (RSS/wired/swap) and decode TPOT at each rung; fit $\mathrm{TPOT}(N) = \alpha + \beta (N/1024)$. | `phys_footprint` slope matches theoretical active-window + global KV bytes (windowed/SWA layers must stay $O(W)$, not $O(N)$); swap = 0; effective KV BW = $\Delta B_{\text{KV}} / (\beta \cdot \overline{\mathrm{tpc}})$ reported against measured STREAM BW. | Bounded SWA Ring-KV; contiguous/TG-staged split-K attention with context/row crossover; opt-in quantized Global KV (`q8`/`fp8`) for capacity. |
| **3. Production sampling & speculative coverage** | Run realistic serving configs: `T=0`, `T=0.7`, `T=0.7 + top_p=0.95`, `T=1.0 + top_k=40 + top_p=0.95` with fixed seeds. Verify active execution path (`sequence` mode) and parity against 1-token reference. | Non-greedy requests must not silently fall back to un-accelerated 1-token decode when speculative acceleration is claimed; deterministic seeded sampler achieves `exact=true` vs 1-token reference. | Counter-based Gumbel-Max speculative sampling; fused draft+routing; opt-in tree verification gated by confidence ROI (`p1`, `p2`). |
| **4. Multi-request ragged continuous batching** | Run concurrent unequal-length prompts at `B=1, 2, 4, 8` (real prompt length skew, e.g., 7K–15K) through the serving batch step. Compare every slot's output against its independent `B=1` run. | For deterministic greedy/seeded batching: **all slots `bit_exact=true`** (or calibrated semantic parity if non-deterministic multi-device); measure step latency and aggregate scaling vs `B=1`. | Batched per-request recurrent/ShortConv launch; shared dense/LM-head weight streaming; cross-request MoE expert deduplication; scheduler queue wiring. |
| **5. Host/API & cold-start graph envelope** | Measure real HTTP/Responses/CLI end-to-end latency (first prompt cold + warmed turns), tokenizer/template CPU time, and compile/JIT cost of any dynamic-width or opt-in graph shape. | Host/tokenizer/template overhead is explicitly attributed (no $O(N)$ per-token vocab clones); opt-in variable-width compiled graphs do not regress default cold-start TTFT. | Cache tokenizer/template metadata; keep variable-width speculative graphs opt-in or pre-warmed; fuse small host-dispatch routing/planning kernels. |

---

## 3. Track Discipline: Default-Lossless vs Opt-In Lanes

Post-migration optimization must never inflate default benchmark numbers by
silently degrading accuracy, cold-start latency, or reproducibility. Maintain
two explicitly separated lanes in every `serving-opt.*` direction:

1. **Default Lossless Lane (enabled by default):**
   - Must preserve **100% bit-exact** (or target-registered exact) parity with the
     migrated reference across all 5 audit axes (including warm-vs-cold prefix
     reuse and `B=1..8` batching).
   - Examples: SWA Ring-KV with `SwaKvSnapshot`, adaptive contiguous/TG-staged
     `XATTN` with canonical accumulation, fused SIMD `route_topk_slot_m4`,
     exact Gumbel-Max speculative sampling, bit-exact ragged batching.
2. **Opt-In Trade-Off Lane (explicit env/config flag, default OFF):**
   - Used for changes that alter precision, add cold-start compilation tax, or
     trade latency for capacity on specific hardware architectures.
   - Must still pass its declared parity/quality gate (e.g., 100% token-exact or
     calibrated choice-accuracy + blind judge) and report both its gain and its
     trade-off cost.
   - Examples: runtime Dense Q8/Q4 (`DENSE_QUANT=q8`), symmetric Q8 Global KV
     (`KV_QUANT=q8`, capacity champion on M5), confidence-gated Top-2 Tree
     Verification (`TREE_VERIFY=1`, cold-start `Compiled` cost vs warmed `tpc`
     gain).

---

## 4. Manager Loop and Feedback Back to EngineTailor

Inside Stage 8, the manager obeys the exact same governance laws as Stages 0–7:

- **Frozen ruler in the serving engine:** workers edit serving-engine source;
  only a frozen serving bench + parity harness (never edited during tuning)
  produces admission numbers.
- **Re-profile after each integrated win:** e.g., after SWA Ring-KV removes
  memory pressure, re-measure 128K `XATTN` before setting TG-staging crossover
  thresholds; after fusing `route_topk_slot_m4`, re-measure the `SLOT_M4_MIN_ROWS`
  crossover (which shifted from `6 → 5`).
- **Promote durable lessons back:** once a serving-only mechanism or hardware
  crossover is verified on device, distill it into the owning backend reference
  (`skills/enginetailor2apxinf/references/<backend>.md`) or `recipes/` without
  carrying campaign/candidate IDs into the downstream engine.
