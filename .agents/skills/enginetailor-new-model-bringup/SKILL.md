---
name: enginetailor-new-model-bringup
description: >-
  Zero-base onboarding playbook for a brand-new model with no existing
  EngineTailor lane: Stage-0 read-only scoping (memory-fit arithmetic,
  adopt-vs-build audit, frozen golden capture, A/A twin, cost breakdown) and
  Stage-0.5 substrate/gate bring-up (minimal oracle, family manifest,
  gate_registry, guard, 4-check acceptance calibration, owner sign-off). Use
  when adding a new model family, establishing correctness and performance
  baselines from scratch, or preparing a scoping task before optimization.
  Chinese asks: "新模型接入", "零基础建基线", "怎么建正确性基准", "新模型
  scoping", "建靶", "怎么写 gate 和负对照".
---

# New-Model Bring-Up: From Zero Base to Verified Lane

EngineTailor's optimization loop assumes a **minimal complete engine**, a
**protected correctness gate**, and a **calibrated performance baseline**. When
a brand-new model arrives with none of those, do **not** jump straight into
writing kernels or dispatching optimization workers. Run a two-stage bring-up
with one lightweight human sign-off boundary:

```text
Stage 0 (read-only scoping, archive_only)
  checkpoint arithmetic ─► adopt-vs-build audit ─► frozen golden capture
  ─► A/A twin + swap guard ─► cost-class profile ─► Go / No-Go lane decision
        │
        ▼  [Owner review: approve lane + workload + gate contract]
Stage 0.5 (substrate & gate bring-up)
  minimal model.py + family.py + gate.py + bench.py
  ─► 4-check calibration (faithful PASS / negative control CONVICT /
     positive control DETECT / A/A noise floor)
  ─► register in gate_registry + guard ─► READY for Stage 1 campaign
```

This workflow distills real bring-ups across Qwen3-4B, Llama-3.1-8B, Pi0.5,
Inkling-2-Mini (M5 Ultra), MiniMax-H3 (C/Metal), and large sparse MoE FP8 models.

---

## Stage 0 — Read-Only Scoping (No Kernels, No Source Edits)

Treat scoping as a bounded `change_class: measurement`, `integration_policy:
archive_only` study (typically 1 worker, ≤ 8 h, ≤ 2 measurement rounds). Its
deliverable is a **lane decision and frozen baseline**, not a speedup.

### 1. Memory-fit and checkpoint arithmetic first

Before writing any code, inspect `config.json`, `model.safetensors.index.json`,
and upstream model code (e.g. `transformers` or official repo):

- Compute exact resident bytes per component (routed experts, dense layers,
  embeddings, `lm_head`, vision/audio towers, KV/recurrent states).
- Verify whether the unquantized BF16/FP16 graph fits in device memory with
  room for KV cache and activations, or whether bring-up **must** start from an
  official quantized checkpoint (e.g. a 35B-A3B MoE model where ~114 GB BF16 does not fit
  in 96 GB unified memory, whereas an official ~60 GB block-FP8 checkpoint does).
- Record exact architecture quirks that break generic kernels (hybrid linear +
  sparse attention, data-dependent top-k masks, 1-centered vs 0-centered
  RMSNorm, hyper-connections, MTP heads, dual-die coherency).

### 2. Adopt-first vs Build audit

Scan what already runs this model or its operator families before writing a line
of new runtime code:

1. **Upstream / ecosystem runtimes on this machine** (vLLM, SGLang, oMLX,
   `mlx-lm`, `llama.cpp`, `antirez/h3.c`): if a working path exists, adopt it as
   the initial baseline and external **Peer Anchor**.
2. **In-tree reusable EngineTailor operators** (`enginetailor/ops/`,
   `enginetailor/backends/`, `enginetailor/models/`): check if the exact op
   class already exists (e.g. Gated DeltaNet kernels in `d3lite`, block-128 FP8
   loader/gate in `qwen35`).
3. Record an explicit **Adopt vs Build** table with source paths and commit
   hashes.

### 3. Freeze workload and Golden Trajectory (decouple data from engine code)

You do **not** need a minimal `model.py` before establishing your first
correctness anchor:

- Declare workload coverage upfront (`docs/WORKLOAD-COVERAGE.md`): fix input
  lengths, output lengths, batch/concurrency, cache state (fresh vs prefix),
  and real prompts/media (zlib compression ratio ≥ 0.20, no repeated filler
  lines, enough output budget so reasoning answers are not truncated).
- During Stage 0, mark every case as a zero-weight guard (`aggregation.kind:
  per_case_only`) — scoping never emits a weighted speedup score.
- Run the **unmodified stock/reference runtime** once on the pinned checkpoint
  and archive a **SHA-256-sealed Frozen Golden Capture**:
  - **Text LLM**: greedy tokens + teacher-forced reference logits/top-1 on fixed
    windows (e.g. fixed token slices cut from a tracked corpus).
  - **Video/Audio Diffusion**: exact frames digest + PCM f32le SHA-256 + MP4/PNG
    reference pack.
  - **VLA / Continuous Control**: input observation tensors + reference action
    trajectories.

### 4. Stock A/A twin + cost-class profile

Run two checks on the unmodified stock path:

1. **A/A Twin Calibration**: compare stock vs stock in the same session (≥ 2
   pairs or 5 interleaved blocks), or automate it directly via:
   ```bash
   python -m enginetailor bringup calibrate-aa \
     --command "<unmodified stock bench command>" \
     --metric-regex "latency_ms=([0-9.]+)" \
     --pairs 5 --max-drift-pct 0.5 --out runs/<slug>/aa_calibration.json
   ```
   Record median spread, tail spread, peak memory, and **swap growth** (any swap
   growth on unified memory is a hard resource STOP). If A/A drift exceeds your
   target effect bar, fix host quiescence/clock stability before optimizing.
2. **Coarse 5-class cost breakdown**: separate major model blocks (e.g.
   attention, MoE/FFN, linear/recurrent state, VAE/vision, and **host/dispatch
   unattributed time**) plus本机实测 hardware peaks (`python -m enginetailor.roofline calibrate --backend auto`).
3. **Go / No-Go Decision**: does this model earn an EngineTailor lane? State the
   exact dominant bottleneck class, estimated headroom, and whether a minimal
   engine brings structural leverage over the stock runtime.

---

## Stage 0.5 — Minimal Engine, Protected Gate & 4-Check Calibration

Once the owner approves the lane, land the target substrate through the
**owner-reviewed infrastructure path** (never sneak gate/oracle files inside an
ordinary optimization worker task):

1. **Create `enginetailor/models/<family>/`** (you can generate the starter
   skeleton with `python -m enginetailor bringup scaffold --family <family> --modality llm|diffusion|vla --precision bf16`):
   - `model.py`: minimal readable eager reference (`forward` oracle functions).
   - `family.py`: declarative manifest registering `gates`, `oracles` (AST-frozen
     functions in `guard.py`), `protected_paths`, and `model_family`.
   - `gate.py`: independent acceptance gate supporting `--negative-control`.
   - `bench.py`: paired timing harness matching the **exact** serving kernel set
     and timing boundary.
   - Verify `orchestrate/gate_registry.py` and `orchestrate/guard.py` recognize
     the lane, and run `pytest tests/test_module_layout_is_consistent.py`.
2. **Run the Mandatory 4-Check Calibration** before dispatching the first
   optimization worker (detailed templates in `references/gate-templates.md`):

| Check | What it proves | Pass rule |
|---|---|---|
| **1. Faithful Baseline** | Minimal engine matches Golden Capture / upstream reference | `GATE PASS` inside baseline-derived tolerance |
| **2. Negative Control** | Gate actually convicts broken candidates | Deliberately corrupted candidate (weight noise, RoPE/mask shift, or `h + α·roll(h,1)`) **must FAIL** (`CONTROL PASS`) |
| **3. Positive Control** | Bench measures the real serving path (catches shadow benches) | Inject a known fixed delay into the target segment; both bench and e2e runner must report that exact delta |
| **4. A/A Noise Floor** | Measurement apparatus does not reject the baseline itself | Paired A/A (ABBA/BAAB or twin) passes with measured noise floor (MDE) recorded for future `campaign advise --noise-floor-pct` |

3. **Human Owner Sign-Off** (`references/bringup-checklist.md`):
   - Human verifies only the compact sign-off bundle: checkpoint SHA, frozen
     Golden Capture hashes, 4-check calibration receipts, external Peer Anchor
     table, and `OBJECTIVE.md` budget/constraints.
   - Once approved, initialize the campaign and let the autonomous Manager →
     Supervisor → Worker loop run.

---

## Never

- Never invent a fake gate module name to bypass `orchestrate/task_contract.py`
  during scoping; park scoping contracts honestly until Stage 0.5 lands.
- Never widen a gate tolerance to make a broken candidate pass — derive
  tolerances solely from faithful baseline-vs-oracle drift.
- Never rely exclusively on an LLM/visual judge for negative controls: always
  keep a deterministic check (top-1 / choice accuracy / PSNR / action L∞ /
  byte digest) alongside semantic review.
- Never treat an uncalibrated single-shot timing as a performance baseline.
