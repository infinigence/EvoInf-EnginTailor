# Optimization Floor Checklist — LLM inference engine campaigns
Related: `docs/METRIC-CONTRACT.md` (L0–L3 e2e ladder + accuracy policy).


**Purpose:** mandatory phased playbook for a manager agent optimizing one
`(model, hardware, workload)` target in EngineTailor.
Distilled from the **Qwen3-4B / 1×SM100** campaign (2026-07-11 → 07-22) and
`recipes/INDEX.md`. Treat as **default order**, not a suggestion list.

**How to use**

1. Human attaches this file + an `OBJECTIVE.md` when starting a campaign.
2. Manager **must** complete earlier phases (or record a measured SKIP with
   evidence) before spending budget on later phases.
3. Every dispatched TASK must cite which floor item it attacks + a measured
   headroom source (profile / nsys / paired A/B).
4. Prefer recipes in `recipes/` (WIN first, ANTI = skip unless preconditions flip).
5. Campaign dispatch enforces this mechanically: TASK `floor_item` must belong
   to the current phase, all earlier phases need `record-floor` evidence, and
   `advance-phase` refuses until the current phase is recorded complete or as
   a measured incompatibility skip.

Related: `docs/TIP-SCOREBOARD-qwen3-4b-sm100.md`, `docs/OPTIMIZATION-LEDGER-qwen3-4b-sm100.md`,
`runs/INDEX.md`, `CAMPAIGNS.md`, `BACKLOG.md`.

## Required common-optimization coverage on every backend

The historical CUDA examples below are backend-specific evidence, not a reason
to skip the corresponding execution-path mechanism on another architecture.
Before custom leaf-kernel work or a saturation claim, the manager maintains
`campaigns/<name>/OPTIMIZATION-COVERAGE.md` with one row per mechanism below.
Each row identifies the selected source/entry, actual backend implementation,
scope, evidence, disposition and next action. Use `enabled_verified`,
`pending`, `tested_rejected`, `blocked` or `out_of_scope`; missing measurements
are `pending`, not proof of incompatibility. Adoption requires the campaign's
unchanged quality and performance gates. Applicable beneficial mechanisms
belong in the selected runtime, not merely in an optional unused variant.

| Mechanism | Required assessment |
|---|---|
| Graph compilation/capture/replay | Assess local operator subgraphs, decoder-block scope and full decode-step scope separately. Identify what is actually compiled/captured, warmed and reused. CUDA Graph and MLX compilation are distinct mechanisms; a profiler trace/capture is not executable replay. Local norm/RoPE compilation alone does not close whole-step graph coverage. |
| Host scheduling and synchronization | Attribute graph construction, launch, scalar readback and waits; preserve the declared timing/streaming contract. Evaluate avoidable overhead without hiding required synchronization outside timing. |
| State and allocation reuse | Check KV capacity, buffer ownership, allocation/copy overhead, offsets, masks, shape buckets and reset behavior. Explain dynamic-state constraints on graph reuse and fallback paths. |
| Constant and weight preparation | Check memoized constants, layout/prepacking and redundant conversion; account for preparation cost and memory. |
| Fusion | Check norm/RoPE, residual+norm, QKV/gate-up, activation and surrounding consumers; reuse archived negative evidence for the same implementation and conditions. |
| Attention and GEMM/GEMV backend | Verify the selected vendor/compiled path, real shapes/dtypes/layouts and silent fallbacks; measure complete consumers before writing replacement kernels. |
| Workload-dependent methods | Explicitly assess prefill, batching, prefix reuse, quantization and speculative decoding against this target's contract. A scope mismatch needs a concrete reason and a separate target when required. |

For a target with substantial host dispatch, graph execution is foundational
work to investigate before leaf-kernel tuning. Use the backend's supported
compiler or replay path and conduct a bounded implementation trial when its
preconditions and measured consumer hold. A failed narrow attention fusion is
not evidence against every decoder-block or whole-step graph implementation.
Conversely, do not rerun an identical failed candidate to fill a checklist.
Record cache/mask/state semantics, compilation/retrace counts, warmup cost,
peak memory, actual execution-path evidence, paired E2E timing and correctness.

Every unenabled applicable mechanism requires a measured rejection or a
specific code/hardware blocker with a reopen condition. Pending or blocked
mandatory coverage prevents a claim that common optimizations are complete;
budget expiry with unresolved coverage is an incomplete campaign. Do not force
on a slower or incorrect path merely because its technique is conventional.
This is a manager review obligation; the existing direction/floor records and
task gates remain the machine-enforced authority. The table alone grants no
dispatch or integration permission.

---

## Global non-negotiables (every phase)

**Current integration rule (owner amendment, 2026-10-03):** there is no 1%,
5%, or absolute-millisecond minimum for adopting a performance improvement.
Any strictly positive improvement that meets its pre-registered paired
stability rule, independent confirmation and all quality/resource guardrails
is eligible as `ENABLE`. The optional 5% major-WIN label and historical
saturation counters do not veto a stable smaller improvement or justify
parking its measured backlog item. Pending stable-gain opportunities must be
resolved within budget before claiming the measured frontier is exhausted.
Record effect sizes at full precision; never round a small gain into a pass.

Default stable-gain protocol: five pre-registered alternating AB/BA pairs
against the immutable dispatch base, with every pair positive and median gain
strictly greater than zero; independently repeat five pairs on that same
source pair in a separate measurement session with the same directional rule.
Keep the target's existing warmups/repeats and resource isolation. Record all
samples, order and environmental anomalies. No optional stopping, dropping
unfavorable blocks or repeating unchanged candidates until a favorable draw.
A failed or inconclusive confirmation is not admission. An alternative
noise/confidence protocol may be specified before measurements; it must test
reproducible positive gain without a fixed minimum effect size. Numerical and
semantic gates, negative control and declared resource constraints remain fixed.

| # | Rule | Why (Qwen3-4B evidence) |
|---|---|---|
| G1 | Never edit oracle / judges (`forward` reference, harness, gate semantics) | Acceptance authority; edited oracle self-passes |
| G2 | Accept wins **only** on `python -m enginetailor.models.qwen3.gate` → GATE PASS (top-1 ≥98%) | Op microbench green ≠ e2e; free-running bit-exact falsely rejects faithful fusions |
| G3 | Same-session A/B for latency claims; warm CUDA graphs before timing | Capture/first-run pollutes medians; cross-day drift ±0.5–1 ms |
| G4 | Distinct prompts for batched decode vs SGLang `one_batch` | Identical-batch fastpath is not a fair anchor |
| G5 | Keep REJECTED/STOP variants with VERDICT; write EXPERIENCE one-liner | Re-score when gate/preconditions flip (FI rmsnorm story) |
| G6 | Under CUDA graph: measure **GPU-time** (CUDA events), not only wall | FA4 looked 1.5× eager; GPU-time tied cuDNN → e2e −0.33 ms only |
| G7 | Launch-count cuts under graph are often **sub-linear** | −72 launches ≈1.03× once GEMM dominates |
| G8 | External anchor (SGLang/vLLM) on **same box, same day** before claiming parity | Tip boards go stale; FP8 SLA flipped only after B28 |
| G9 | fp8 B=1 stage-1 is a **razor** (~0–3 token margin) | Faithful ≤1 ULP fusions that PASS bf16 can FAIL fp8 96.9%; check margin before fuse |
| G10 | Stop / park when 3 consecutive cycles <5% e2e (or SLA met + no ≥1 ms lever) | Avoid infinite idea stream (A4) |
| G11 | **ENABLE merges OK** without immediate ms if gate-safe + no tip regression + durable next step | Fusion scaffolding / vendor hooks are substrate, not wasted work |
| G12 | **Vendor deepen allowed** — patch DeepGEMM / FlashInfer / sgl-kernel / Triton when reuse APIs stall | Prefer editable/vendored pin + RESULT hash; upstream PR optional |
| G13 | HTTP serving claims run `scripts/probe_serve_path.py` after the pinned accuracy checker | A valid response/fast number is insufficient if the request bypassed `BatchedGraphDecoder` or fell back to eager decode |

### Merge verdict classes (campaign auto-merge)

| Verdict | When | Merge? |
|---|---|---|
| **WIN** | Measured e2e clears WIN bar; default path improved | Yes → tip |
| **ENABLE** | Δ≈0 ms but unlocks fuse/vendor path; kill-switch OK | Yes if gate + no regression |
| **STOP** | Hypothesis falsified or razor-blocked; keep OFF | Archive; tip defaults unchanged |
| **FAIL** | Gate/smoke/guard red | No |

After any ENABLE, Manager must dispatch a consumer TASK (or explicitly park with reason).

---

## Phase 0 — Correctness + environment + baseline

**Exit:** gate green on tip path; anchors recorded; env pinned; vendor stack probed.

| Step | Action | Done when |
|---|---|---|
| 0.1 | Pin env (conda, torch/CUDA, model path `ENGINETAILOR_MODEL_DIR`) | smoke PASS |
| 0.1a | **Vendor probe (explicit):** `python scripts/probe_vendor_env.py --require --out runs/<campaign>/vendor-env.md` | tip-critical packages present; A/B/C tiers recorded |
| 0.1b | Shared-env rule: **no** in-worker `pip install` / upgrade of tip packages; missing deps → escalate & fix the pinned env offline | probe green or human escalate |
| 0.1c | Vendor deepen surface: edit **`vendor/`** (or documented editable pin) only — never mutate stock `site-packages`; see `docs/library-source-fusion.md` | policy echoed in PLAN / OBJECTIVE |
| 0.2 | Run `python -m enginetailor.models.qwen3.gate` (+ negative control must convict) | GATE PASS + CONTROL PASS |
| 0.3 | Record B=1 decode ms/tok + short prefill | numbers in campaign baseline file |
| 0.4 | Same-day SGLang (and optional vLLM) one_batch anchors | bf16 + fp8 if claiming quant |
| 0.5 | Confirm teacher-forced top-1 gate (not free-running bit-exact) | documented in PLAN |

**ANTI:** shipping “faster” before gate; loosening atol to pass op filter;
silently editing global `site-packages`; per-task `pip install` that drifts the shared env.

---

## Phase 1 — Execution path bring-up (usually the largest wins)

**Exit:** path is graph-clean; wall ≈ GPU-busy for hot paths; no silent fallback.

| Priority | Lever | Typical gain class | Recipe / note |
|---|---|---|---|
| 1.1 | Close **host-sync** (no per-token CPU sync in hot loop) | can look like 3–4× “mystery” wall | Remeasure: early ledger ~13 ms was partly sync; replay≈step |
| 1.2 | **CUDA-graph decode** maturity | decode to ~2.7–2.8 ms/tok class on SM100 | Foundation for TG lead vs SGLang |
| 1.3 | Fused **RMSNorm** (FlashInfer) on graph path | ~1.3× decode historically | `rmsnorm-fused-kernel-substitution` |
| 1.4 | Fused **RoPE** (FlashInfer) | ~1.2× when rope was top unfused bucket | profile_ops first |
| 1.5 | Fused **add+RMSNorm** | small under graph; still launch hygiene | `residual-add-norm-fusion` CONDITIONAL |
| 1.6 | **Bucketed CUDA-graph prefill** + KV direct into decode buffers | short TTFT ~15→4 ms | `prefill-bucket-graph-capture` **WIN** |
| 1.7 | Prefill attention layout / causal SDPA·GQA (no slow mask path) | long PP 1.25–1.4× | `sdpa-layout-dispatch` |
| 1.8 | Kill silent backend fallbacks (SDPA MATH, wrong layout) | can be 0.87× → 3× op | always print which backend fired |

**ANTI:** decode-attention kernel swap at short B=1 (~2% of wall) — `attention-decode-kernel-swap`.  
**ANTI:** assuming “fewer launches ⇒ proportional e2e” under graph.

---

## Phase 2 — TPOT / B=1 decode ceiling

**Exit:** decode meets SLA vs anchor **or** CLOSED-ROOFLINE / CLOSED-PARITY recorded.

| Priority | Lever | Note |
|---|---|---|
| 2.1 | Profile decode: weight GEMM vs elementwise vs attn share | On SM100 tip, GEMM/HBM dominates; attn often not the lever |
| 2.2 | QK-norm⊕RoPE fuse under graph | Often ~1% at B=1; better at large B — `qk-norm-rope-fusion-under-graph` |
| 2.3 | M=1 GEMM reuse (TinyGEMM / int8 / fp8 act) | Ideal headroom ≠ installed kernel; often STOP |
| 2.4 | Weight-only W8/W4 | Needs owner reopen of decode cell + quality story; don’t sneak in |

**Qwen3-4B outcome:** TG@4k/8k ahead of SGLang ~20–26% after path bring-up; further decode work saturated.

---

## Phase 3 — TTFT / B=1 prefill (absolute + vs SGLang)

**Exit:** PP@4k/8k near/ahead of SGLang **or** measured absolute ceiling.

| Priority | Lever | Note |
|---|---|---|
| 3.1 | After graph prefill: profile busy share (gate_up / attn / GEMM) | explore-8: busy ≥99%, 1 stream |
| 3.2 | lm_head last-token slice + SwiGLU fuse on prefill | Large PP@4k/8k cut toward SGL |
| 3.3 | DeepGEMM / epilogue **SwiGLU** on B=1 if header-JIT available | PP@8k tens of ms class |
| 3.4 | Selective block-scale FP8 by **role** (e.g. `down` only) | B28: clears SGL FP8 SLA; multi-role often razor-FAIL |
| 3.5 | Surround fusion (qknorm⊕RoPE⊕KV-store) on B=1 | Real ms possible; fp8 stage-1 razor often blocks default-ON — `fp8-b1-stage1-razor-rejects-faithful-fusion` **ANTI** until byte-identity or wider margin |

**ANTI:** PDL / multi-stream / graph-topology rewrites when busy≥99% (explore-8 PARK).  
**ANTI:** FA4 swap for e2e win without GPU-time proof — `attn-backend-gputime-under-graph`.

---

## Phase 4 — Batched prefill (B≥16) throughput

**Exit:** B16×512 (and agreed cells) vs SGLang; fair distinct prompts.

| Priority | Lever | Note |
|---|---|---|
| 4.1 | True batched prefill (not per-row Python loop) | First bring-up: tens of × over broken baseline |
| 4.2 | Split-QKV / fix strided norm copies | Non-GEMM roofline closure |
| 4.3 | DeepGEMM SwiGLU epilogue (bf16) default-on | ~54→50 ms B16×512 class |
| 4.4 | FusedQKNormRopeStore (batched) | ~1–3% more |
| 4.5 | Block-scale FP8 DeepGEMM for **large M** only | ~38.9→33.7 ms; ~15% ahead SGL fp8 — `blockscaled-fp8-scope-by-M` |
| 4.6 | Norm→group-128 quant fold | ~0.5–0.8 ms; razor-edge gate sensitive — `norm-quant-fold-blockscale-fp8` |

**ANTI:** enabling block-scale FP8 on short B=1 / lm_head without role scoping.  
**ANTI:** citing identical-prompt batched decode as SGLang win.

---

## Phase 5 — Quantization policy (precision × speed)

**Exit:** documented defaults + kill switches; gate green on recommended path.

| Priority | Rule |
|---|---|
| 5.1 | Prefer **scoped** contracts: batched block-FP8 + B=1 selective roles + rowwise elsewhere |
| 5.2 | Never claim fp8 board without gate on the **recommended** env (`ENGINETAILOR_PREFILL_GEMM=fp8`, …) |
| 5.3 | If stage-1 margin ≤3 tokens, treat fusion as research (env-gated OFF) even if ms look great |
| 5.4 | Quality-eval / ppl (if in protocol queue) before semantic marketing claims |

---

## Phase 6 — Saturation audit + scoreboard

**Exit:** tip scoreboard refreshed; cells CLOSED/PARK with dated argument; manager stops.

| Step | Action |
|---|---|
| 6.1 | Same-day tip remeasure: B=1 PP/TG bf16+fp8; B16×512 bf16+fp8 vs SGLang |
| 6.2 | nsys/profile: confirm no scheduling headroom if claiming ceiling |
| 6.3 | Update `TIP-SCOREBOARD` / ledger; flip CAMPAIGNS cells |
| 6.4 | Propose human stop when SLA met **and** no ≥1 ms gate-safe lever remains |

---

## Decision tree (manager quick path)

```text
New bottleneck report
  ├─ wall >> GPU-busy?     → Phase 1 (sync / graph / fallback)
  ├─ decode, GEMM-bound?   → Phase 2 (quant only with reopen)
  ├─ prefill B=1, busy~100%→ Phase 3 (GEMM/epilogue/selective FP8; avoid sched)
  ├─ prefill B≥16          → Phase 4 (batched DeepGEMM / fuse)
  └─ accuracy FAIL on fuse → check G9 razor; env-gate OFF; do not default-ON
```

---

## Remeasured Qwen3-4B / SM100 landmarks (same-box 2026-07-22)

Use as **order-of-magnitude** intuition, not frozen SLAs:

| Milestone | What moved |
|---|---|
| Path + FI stack | Decode to ~2.7–2.8 ms/tok; beats SGLang TG |
| CUDA-graph prefill | PP@128 ~19→4.25 ms |
| Batched FP8 DeepGEMM | B16×512 fp8 ~38.5→~33–34 ms; tip ~32.5 vs SGL ~40 |
| B28 selective `down` DG | B=1 FP8 PP clears SGLang SLA |
| B32–B34 QK fuse | Real −1.5–2.6 ms but fp8 razor STOP; keep OFF |

Full tables: `runs/enginetailor-vs-sglang-evolution-20260722/REMEASURED.md`.

---

## Manager anti-patterns (from this campaign)

1. **Optimizing the wrong metric** — op speedup with red/unrun gate.  
2. **Scheduling theater** — PDL/multi-stream after busy≥99%.  
3. **Fairness theater** — identical-batch decode vs SGLang.  
4. **Precision blindness** — bf16-safe fuse default-ON under fp8 razor.  
5. **Sequential timing lies** — unpaired “+2.5 ms headroom” without interleaved A/B (B29).  
6. **Infinite backlog** — dispatching <5% ideas without owner reopen.

---

## Checklist footer (copy into each PLAN.md)

```text
Floor progress:
[ ] Phase 0 baseline+anchors
[ ] Phase 1 path bring-up
[ ] Phase 2 TPOT / decode
[ ] Phase 3 B=1 TTFT/PP
[ ] Phase 4 batched prefill
[ ] Phase 5 quant policy
[ ] Phase 6 scoreboard + stop proposal
Open violations of G1–G10: (none | list)
```
