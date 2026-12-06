# 5-Axis Serving-Reality Audit Matrix & Inkling-2-Mini Evidence

This reference supports `enginetailor-serving-opt` and `enginetailor2apxinf`.

---

## 1. Why minimal-substrate campaigns miss serving-only headroom

Observed on `thinkingmachines/Inkling-2-Mini` (48-visit looped hybrid 40-SWA /
8-Global Attention + 192 causal `ShortConv(K=4)` + NVFP4/MXFP8 MoE + 3-layer
DSpark MTP) after porting EngineTailor Stage 4 into APXinf on Apple M5 Ultra
(`applegpu_g17d`, 96 GB unified memory):

| Serving-only finding | Why the minimal harness missed it | Serving test that caught it | Verified mechanism & impact |
|---|---|---|---|
| **Hybrid `ShortConv` prefix-cache leakage** | Minimal harness runs cold single-turn prompts; never calls `trim_to(LCP)` after decoding $D$ tokens | Multi-turn warm-vs-cold greedy identity (Turn 1 decode → Turn 2 `trim_to`) | Snapshot/restore all 192 `ShortConv` states (`3.83 MB/cp`) at chunk/tail/`n_prompt` boundaries → 0 drift, 99.5% hit, 26K warm TTFT `2.43s → 0.28s` (`8.79×`) |
| **96 GB unified-memory swap cliff at 317K** | Minimal bench runs 1K–4K prompts where 40 SWA visits allocating full-sequence KV cost `<1 GB` | Cold context ladder to `>=80%` RAM with macOS `phys_footprint` (`192 KiB/tok` vs `32 KiB/tok` active) | 40-visit SWA Ring-KV (`cap=8192`, `1056`-tok compaction tail + `SwaKvSnapshot`) → 128K RAM `49.4 → 28.5 GB`, 320K `87 GB+swap (1.0 tok/s) → 35.7 GB (126.6 tok/s)`, 0 swap |
| **Long-context global-KV LSU thrashing (`>=32K`)** | At 1K–8K context, global KV is `<2%` of cycle bytes, masking strided-load inefficiency | 64K–245K TPOT intercept--slope regression (effective KV BW = `454 GB/s`, only `51.8%` of `876 GB/s`) | Adaptive 2-pass `XATTN`: `<32K` zero-barrier contiguous `vec4` (`mode=1`), `>=32K && L>=3` ping-pong `uint4` TG staging (`mode=2`, `TK_STAGE=16`) → 128K `med_cyc 46.59 → 34.57 ms` (`-25.8%`, `266.4 tok/s`, bit-exact) |
| **Non-greedy sampling fallback to 1-token sync** | Minimal harness evaluates greedy (`T=0`) teacher-forced / argmax decode only | Live serving & `--sample-test` parity (`T=0.7`, `top_p=0.95`, `top_k=40`, `seed`) | Counter-based `SplitMix64` Gumbel-Max speculative verify + sparse GPU nucleus compaction → `3/3 exact=true diff=none`, `80 → 152–160 tok/s` |
| **Apple M5 BF16 vs INT8 KV crossover** | Microarchitecture conversion cost appears only at long context + wide verify (`L=10`, 30 simdgroups) | Paired 128K/320K BF16 TG-staged vs symmetric Q8 Global KV (`16.5 KiB/tok`) parity + latency | On `applegpu_g17d`, native 1-cycle `bfloat4 -> float4` keeps BF16 TG-staged fastest at 128K; `KV_QUANT=q8` is opt-in capacity champion (`31.89 GB` & `151.1 tok/s` @ 320K, `>3.5M` ctx, 100% token-exact) |
| **Cross-request ragged continuous batching** | Minimal harness is strictly `B=1` single-request | `B=1,2,4,8` unequal-length (7.3K–15.4K) ragged batch benchmark + all-slots `bit_exact` check vs `B=1` | Single-launch `BATCH_IND` ShortConv + shared Dense/LM-Head + cross-request deduplicated `slot_m4` MoE → `B=8: 261.1 tok/s` BF16 (`3.24×`, all slots `bit_exact=true`) / `276.0 tok/s` Dense Q8 |

---

## 2. The 5-Axis Serving-Reality Test Matrix

Execute every row during `serving-audit` and re-execute the full matrix during
`serving-qualify`:

| Axis | Test setup in the serving engine | Mandatory pass / falsifier bar | Typical optimization directions |
|---|---|---|---|
| **1. Multi-turn stateful prefix reuse** | Prefill prompt $P$, decode $D \ge 64$ tokens (plus a case crossing ring/window compaction), then send Turn 2 sharing $\ge 90\%$ of $P$. Compare warm vs cold output. | **100% greedy / seeded token identity** warm vs cold; warm TTFT reflects tail-only prefill. Any divergence is a P0 defect. | Atomic snapshot/restore for all non-KV mutable states (`ShortConv`, SSM/GDN, `SwaKvSnapshot`) at chunk/tail/`n_prompt` boundaries. |
| **2. Long-context memory wall & KV BW slope** | Cold context ladder from 4K to `>=80%` device RAM (e.g., 128K–320K on 96 GB). Record `phys_footprint` (RSS/wired/swap) and decode TPOT; fit $\mathrm{TPOT}(N) = \alpha + \beta(N/1024)$. | `phys_footprint` slope matches theoretical active-window + global KV bytes (windowed/SWA layers stay $O(W)$, not $O(N)$); swap = 0; report effective KV BW vs measured STREAM BW. | Sliding linear SWA Ring-KV; adaptive contiguous / ping-pong TG-staged split-K attention; opt-in quantized Global KV (`q8`/`fp8`) for capacity. |
| **3. Production sampling & speculative coverage** | Evaluate `T=0`, `T=0.7`, `T=0.7 + top_p=0.95`, and `T=1.0 + top_k=40 + top_p=0.95` with fixed seeds. Inspect active serving sequence path and compare against 1-token reference. | Non-greedy configs must stay on the accelerated speculative path; deterministic seeded sampler achieves `exact=true diff=none` vs 1-token reference. | Counter-based Gumbel-Max speculative verify; sparse GPU nucleus compaction; opt-in confidence-gated tree verify (`p1`, `p2`). |
| **4. Multi-request ragged continuous batching** | Run concurrent unequal-length prompts (`B=1, 2, 4, 8`, real prompt length skew) through the serving batch step. Compare each slot's tokens against its standalone `B=1` run. | All slots `bit_exact=true` for deterministic batching (or calibrated semantic parity for non-deterministic multi-device); report step latency and aggregate scaling vs `B=1`. | Batched per-request recurrent/ShortConv launch (`BATCH_IND`); shared dense/LM-head weight streaming; cross-request MoE deduplication; scheduler queue wiring. |
| **5. Host/API & cold-start graph envelope** | Measure real HTTP/Responses/CLI end-to-end latency (cold first prompt + warmed turns), tokenizer/template CPU share, and compile/JIT latency of dynamic-width shapes. | Host/tokenizer overhead is explicitly attributed (no $O(N)$ per-token metadata clones); opt-in variable-width compiled graphs do not regress default cold-start TTFT. | Cache tokenizer/vocab metadata; fuse small routing/planning kernels with hardware SIMD prefix sums; gate variable-width speculative graphs opt-in or pre-warm them. |

---

## 3. Mapping Stage 8 onto EngineTailor Campaign Primitives

| Stage-8 step | EngineTailor manager primitive | `purpose` | Dependency |
|---|---|---|---|
| `migrate` | `enginetailor2apxinf` handoff task (parity receipt pinned in target engine) | `qualification` | minimal-substrate final qualification |
| `serving-audit` | 5-axis diagnostic & frozen serving baseline capture | `diagnostic` / `calibration` | `migrate` |
| `serving-opt.*` | One registered direction per audit axis (`--headroom-citation <audit metric>`), separating Default Lossless vs Opt-In lanes | `optimization` | `serving-audit` |
| `serving-qualify` | Full 5-axis parity + paired A/B serving acceptance + distillation back into `recipes/` & backend references | `qualification` | `serving-opt.*` |
