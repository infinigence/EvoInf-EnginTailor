---
name: enginetailor-serving-opt
description: >-
  Autonomous post-migration optimization stage inside a mature production
  inference engine (APXinf, SGLang, vLLM) after minimal-substrate qualification
  in EngineTailor. Use when designing or running serving-engine continuation
  campaigns, auditing production serving realities that a minimal harness
  cannot see (multi-turn prefix-cache state integrity, long-context memory
  walls and KV bandwidth slopes, non-greedy speculative sampling coverage,
  ragged continuous batching, cold-start graph tax), separating Default
  Lossless vs Opt-In lanes, or feeding serving-side wins back into
  EngineTailor recipes.
  Chinese asks: "推理引擎下继续优化", "迁移后优化", "全自动迁移后阶段",
  "长上下文内存墙", "前缀缓存一致性", "并发批处理优化", "生产引擎测试矩阵".
---

# Post-Migration Serving-Engine Optimization

EngineTailor's minimal-substrate harness (single-turn, fixed-shape,
short-context, greedy batch-1) excels at fast kernel and loop discovery, but it
structurally cannot expose five classes of production bugs and Roofline
headroom that appear only inside a mature serving engine (APXinf, SGLang,
vLLM).

**Core rule:** Do **not** bloat EngineTailor's minimal harness to emulate a
production server. Instead, after minimal-substrate qualification and
migration (`enginetailor2apxinf`), run this explicit **Post-Migration Serving
Stage** directly against the target serving engine under the same frozen-ruler
and independent-verification laws:

```text
minimal-substrate qualification (EngineTailor Stages 0–4)
  ─► migrate (enginetailor2apxinf: native port + parity receipt)
  ─► serving-audit (5-Axis Serving-Reality Audit, diagnostic + calibration)
  ─► serving-opt.* (bounded directions on serving-only headroom; Default vs Opt-In lanes)
  ─► serving-qualify (full 5-axis parity + paired A/B acceptance + recipe feedback)
```

---

## 1. Entry Precondition: Parity First, Then Audit

1. Verify that the migrated serving-engine port passes functional and latency
   parity against the qualified EngineTailor candidate (`enginetailor2apxinf`).
2. Freeze the serving-engine benchmark harness, prompt fixtures, and parity
   checks before dispatching any optimization worker. **Workers edit serving
   engine source only; every admission number comes from the frozen serving
   ruler.**

## 2. Run the 5-Axis Serving-Reality Audit (`serving-audit`)

Dispatch a bounded `diagnostic` + `calibration` task covering all five axes in
[references/serving-audit-matrix.md](references/serving-audit-matrix.md). Every
axis must produce either a measured `PASS` or a registered headroom/defect
direction with a cited metric:

1. **Axis 1 — Multi-turn stateful prefix reuse:** Prefill $P$, decode
   $D \ge 64$ tokens (and cross cache/ring compaction when bounded), then run
   Turn 2 sharing $\ge 90\%$ of $P$. Require warm-vs-cold exact identity and
   tail-only warm TTFT. Any drift is a P0 blocker (common cause: KV-only
   `trim_to` stranding recurrent/ShortConv/SSM/SWA states at $P+D$).
2. **Axis 2 — Long-context memory wall & KV bandwidth slope:** Run a cold
   context ladder up to `>=80%` of target device RAM. Measure process
   `phys_footprint` (RSS/wired/swap) and fit $\mathrm{TPOT}(N) = \alpha + \beta
   (N/1024)$. Verify windowed/SWA layers stay $O(W)$ rather than $O(N)$, swap
   remains `0`, and compute effective global KV bandwidth against measured
   STREAM bandwidth.
3. **Axis 3 — Production sampling & speculative coverage:** Run realistic
   non-greedy configs (`T>0`, `top_p`, `top_k`, fixed `seed`). Verify active
   speculative execution path (no silent fallback to 1-token sync decode) and
   `exact=true` parity vs 1-token reference.
4. **Axis 4 — Multi-request ragged continuous batching:** Run concurrent
   unequal-length prompts (`B=1, 2, 4, 8`) with realistic length skew. Check
   per-slot parity vs `B=1`, step latency, and aggregate scaling.
5. **Axis 5 — Host/API & cold-start graph envelope:** Measure live HTTP/CLI
   end-to-end latency, tokenizer/template CPU cost, and first-prompt compile/JIT
   tax of any dynamic-width or opt-in graph shape.

## 3. Execute Bounded `serving-opt.*` Directions (Dual-Lane Discipline)

Prioritize registered directions strictly by measured serving impact:
1. **P0 correctness & memory-cliff blockers** (e.g., atomic non-KV prefix
   snapshots, bounded SWA Ring-KV eliminating swap cliffs).
2. **Long-context KV bandwidth & launch-overhead cuts** (e.g., adaptive
   contiguous vs cooperative ping-pong TG-staged attention, fused SIMD routing
   + dispatch-floor retuning).
3. **Serving-side speculative, sampling, & batching unlocks** (e.g.,
   deterministic Gumbel-Max speculative sampling, confidence-gated tree verify,
   opt-in quantized Global KV, bit-exact ragged continuous batching).

Maintain two strictly separated lanes (never trade default accuracy or cold
TTFT to inflate headline speed):
- **Default Lossless Lane (enabled by default):** 100% bit-exact (or target-
  registered exact) parity across all 5 axes, zero swap, zero cold-start
  regression.
- **Opt-In Trade-Off Lane (explicit env/config flag, default OFF):** Used for
  precision changes (e.g., Dense Q8, Q8 Global KV capacity mode) or variable-
  width compiled paths with cold-start JIT tax (e.g., tree verification). Each
  opt-in flag must still pass its own parity/quality gate and report both its
  gain and its trade-off.

## 4. Re-Profile, Qualify (`serving-qualify`), and Feed Back

- **Re-profile after every integrated win:** Upstream changes shift downstream
  crossovers (e.g., SWA Ring-KV changes long-context memory pressure before
  attention staging thresholds are set; fusing routing shifts MoE dedup row
  floors from `6 → 5`).
- **Final serving qualification:** Re-run the complete 5-axis parity + paired
  A/B serving suite on the exact final commit before opening or updating the
  serving-engine PR.
- **Distill back to EngineTailor:** Record verified serving-only mechanisms and
  hardware crossovers in `skills/enginetailor2apxinf/references/<backend>.md`
  and `recipes/` so future models inherit them automatically.

## Never

- Never claim serving-engine speedups from minimal-harness benchmarks.
- Never silently relax bit-exact defaults or hide non-greedy fallbacks.
- Never extrapolate lower-bitwidth KV or tile geometry across GPU generations
  without re-measuring on the target architecture.
- Never copy internal campaign/candidate IDs into downstream serving-engine PRs.
