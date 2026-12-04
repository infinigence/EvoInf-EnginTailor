# Modality-Specific Gate & Calibration Templates

Choose the gate family that matches your target's modality and precision
contract. Every gate must implement **both** faithful verification and a
deterministic `--negative-control` that proves the gate convicts real defects.

## 1. Autoregressive Text LLM — Faithful Precision (BF16 / FP16)

- **Primary gate**: Teacher-forced per-step **top-1 agreement ≥ 98%** on fixed
  prompt windows (compares candidate logits against frozen eager oracle on the
  exact same trajectory, avoiding free-running butterfly divergence).
- **Deterministic token identity**: For algebraically identical or exact-kernel
  changes (e.g. CUDA-graph capture, MLX dispatch fusion, exact MTP verify), also
  record greedy token identity (`candidate == baseline`) across all workload
  cells.
- **Negative control**: Corrupt one layer output or pre-`lm_head` hidden state
  (e.g. `h + alpha * roll(h, 1)` or swap two attention heads / zero RoPE) → must
  fail top-1 bar decisively (`CONTROL PASS`).
- **Known pitfall**: Never gate batched multi-device decode on byte-identical
  free-running text (batch nondeterminism rejects 100% of faithful baselines).
  Use teacher-forced logits + blind semantic judge + deterministic choice
  accuracy (`orchestrate/semantic_compare.py`).

## 2. Quantized / Semantic-Class LLM (FP8 / INT8 / W4)

- **Why Top-1 alone is fragile**: Under FP8/INT8, 1-ULP boundary flips cause
  *razor-edge false rejections* of faithful fusions (the documented FP8 stage-1
  razor failure mode).
- **Recommended two-tier contract** (see `docs/QUALITY-EVAL.md`):
  - **Tier 1 (sensitive)**: Teacher-forced relative **Δppl ≤ 1.0%** on pinned
    bilingual/code slices + mean KL(oracle ‖ candidate) + worst-window ΔNLL.
  - **Tier 2 (capability)**: Deterministic exact-match / choice-accuracy
    micro-suite (check truncation rate and degenerate repetition separately).
- **Negative control**: Per-tensor 4-bit RTN quantization or heavy weight noise
  → must fail Δppl and deterministic choice accuracy by ≥ 5× margin.

## 3. Video / Audio / Image Diffusion (e.g. MiniMax-H3)

- **Stage 1 (Strict Default Path — Layer E)**:
  - **100% bit-exact** frame digest and PCM f32le SHA-256 against frozen
    baseline capture, plus Layer S sanity (exit 0, dims, footprint ceiling,
    zero swap growth).
  - Ideal for I/O, weight preparation, memory recycling, and algebraically exact
    kernel rewrites.
- **Stage 3 (Opt-In Acceleration + Human-in-the-Loop Review)**:
  - Keep default path (no flags) **100% bit-exact**.
  - Gate opt-in flags on automated coarse guardrails: default-path exactness +
    Layer S sanity + **self-determinism** across paired runs + real speedup
    beyond `-noise` + collapse floor (e.g. bit-exact audio PCM, worst-frame
    PSNR ≥ 30 dB).
  - Emit a `review-pack/` (`baseline.mp4`, `candidate.mp4`, side-by-side
    first/mid/last/worst frame PNGs, `REVIEW-SUMMARY.md`) and require signed
    owner approval (`PENDING_HUMAN_REVIEW` → `ADMITTED_OPTIN`).
- **Lesson from MiniMax-H3 Stage 2**: Over-tight automated MSE separation rules
  (e.g. 100× MSE ratio) falsely kill visually indistinguishable wins (`BF16 VAE`,
  `int8 VAE`). Use coarse automated guardrails + human visual review for
  perceptual opt-ins.

## 4. VLA / World Models / Continuous Control (e.g. Pi0.5, Wall-OSS, Oasis)

- **Primary gate**: Compare continuous action / latent trajectories against the
  frozen eager oracle on fixed real observations: max absolute error ($L_\infty$),
  MSE/RMSE, and cosine similarity per rollout step, with thresholds derived from
  faithful baseline precision drift (never hand-guessed).
- **Negative control**: Perturb action head weights or skip a conditioning
  projection (e.g. AdaRMS / vision tokens) → error must exceed threshold by
  ≥ 5×.

## 5. Positive Control (Mandatory Bench Fidelity Test)

Before trusting any microbench or layer bench:
1. Inject a known synthetic delay (e.g. +2.0 ms sleep/spin kernel) inside the
   exact operator segment under test.
2. Measure both the standalone bench and the end-to-end serving/inference path.
3. Both must report ~+2.0 ms. If the bench sees +2.0 ms and the serving path
   sees 0 ms (or vice versa), the bench is measuring the wrong code path — fix
   it before spending a single hour of tuning budget.
