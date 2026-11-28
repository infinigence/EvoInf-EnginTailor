# QUALITY-EVAL — lightweight quality evidence for semantic-class changes

Pre-registered 2026-07-18 (owner decisions: keep it lightweight; add ollama
Q8_0 as the deployment anchor). Implementation pending:
[tasks/eval-quality-bringup.md (archived)](ARCHIVE.md). Companion to
[CALIBRATION.md](CALIBRATION.md) (which justifies the *gate*; this file covers
what the gate does NOT certify).

---

## 1. Why the gate is not enough, and what this eval gates

The teacher-forced top-1 gate (≥98%) was designed and calibrated for the
**faithful-kernel class**: 1-ULP rounding differences where an argmax flip is
provably isolated. For **semantic-class** changes — quantization (fp8/int8),
math outside the faithful class, sampling changes — trajectory agreement
bounds egregious breakage but does not establish quality parity. The gate is
doing heavier lifting there than it was calibrated for.

**Claim rule.** Any headline number (docs/PROGRESS.md board, paper, anchor
comparison) produced by a semantic-class config must attach a quality-eval
artifact (`runs/eval/<slug>/`). The gate remains the sole **merge** authority;
this eval gates **claims**, not merges. (Semantic configs are opt-in env
flags; merging the code is not the same act as claiming the number.)

**Two-board rule.** Precision-parity board: same byte-class on both sides
(enginetailor-bf16 vs SGLang-bf16 / ollama-F16). Deployment board: each engine's
*best shipping config* at the stated quality bar (enginetailor-fp8 vs SGLang-fp8 /
ollama-Q8_0). A "beats X" claim never crosses boards — the 2026-07-17
fp8-fair-anchors claim-downgrade is the recorded precedent.

---

## 2. Tier 1 — teacher-forced Δppl + KL (the sensitive instrument)

Reuses the substrate's core trick: both paths driven over the same trajectory.

- **Data** (vendored in `eval/data/`, sha256-pinned in every artifact):
  - `EN`: WikiText-2 test, full (~245k tokens) — the quant-literature
    standard, so our deltas are externally comparable.
  - `CODE`: ~64k-token pinned code slice (quant damage surfaces earlier in
    code than in prose).
  - `ZH`: ~64k-token pinned Chinese slice (the target models are bilingual;
    quant damage can be language-skewed).
- **Method**: teacher-force the CONFIG path over the corpus in fixed
  2048-token packs; record per-token NLL for config and bf16 oracle, plus
  KL(oracle ‖ config) from full logits and top-1 disagreement % (same units
  as the gate). Batched/graph prefill makes this minutes-scale (SM100
  ~56 ms / 8k tokens ⇒ EN slice in seconds; 5070 ~26 s/config at measured
  prefill tps).
- **Metrics per slice**: relative Δppl %, mean KL (nats), worst
  2048-token-window ΔNLL, top-1 disagreement %.
- **Pre-registered bar** (amendable, dated): a config is **claim-eligible iff
  relative Δppl ≤ 1.0% on every slice**. KL and worst-window are *reported,
  not gated* until bring-up produces calibration data for honest thresholds.
- **Controls** (the eval must convict, same ethos as the gate's negative
  control):
  - positive: the bf16 graph path vs oracle → expect Δppl ≈ 0 (report exact);
  - negative: per-tensor 4-bit round-to-nearest weights (known damaged) →
    must FAIL the 1% bar by a wide margin, else the eval lacks power and may
    not gate claims.
- **Determinism**: no sampling anywhere; fixed packing; manifest JSON (model
  sha, env flags, corpus sha256, torch/cuda, date) in `runs/eval/<slug>/`.

## 3. Tier 2 — generative micro-suite (cross-engine)

The only instrument that covers external anchors' quant configs end-to-end.

- **Content** (vendored fixed subsets, ids pinned): GSM8K test n=100
  (standard 8-shot, greedy, exact-match); MMLU n=100 (stratified fixed
  sample, letter-choice); optional HumanEval n=50 pass@1 where execution is
  sandboxed.
- **Interface**: runs against any HTTP endpoint (ollama / SGLang / vLLM) and
  the enginetailor run path — one harness, every engine and config.
- **Statistical scope, stated honestly**: n=100 ⇒ 95% CI ≈ ±8–10 pp. Tier 2
  detects *catastrophic* capability damage and provides cross-engine
  comparability; Tier 1 is the sensitive instrument. Never cite Tier-2 deltas
  smaller than the CI.

## 4. Cross-engine perplexity for GGUF anchors

llama.cpp's `llama-perplexity` on the same WikiText-2 slice for the anchor's
F16 vs Q8_0. **Compare deltas within an engine** (Q8_0 − F16), never absolute
ppl across engines (tokenizer and windowing differ). A deployment-board row is
therefore: t/s, same-engine Δppl, Tier-2 scores.

## 5. Placement and integrity

- `enginetailor/eval_ppl.py` (Tier 1, in-process JUDGE) and `scripts/eval_tasks.py`
  (Tier 2, engine-agnostic). Both go into `guard.py` WHOLE_FILE — they decide
  claims; an editable eval could manufacture quality parity, exactly as an
  editable oracle manufactures correctness.
- The orchestrator re-runs the eval independently before any number lands on
  a board (mirror of `verify.sh`).
- Artifacts are committed under `runs/eval/` like all run archives.

## 6. Defaults chosen (flagged for owner amendment)

1. Eval gates claims, not merges — the gate keeps sole merge authority.
2. Δppl bar 1.0% relative; KL / worst-window reported-not-gated until
   calibrated.
3. Slices EN + CODE + ZH; drop ZH if you want the absolute minimum.
4. Tier-2 sizes 100/100(/50) — chosen for minutes-scale runtime, explicitly
not for fine-grained ranking.

## 7. Text-agent workload proposal (2026-10-10)

The [text-agent evaluation design](AGENT-TEXT-EVALUATION.md) audits the current
real-question suites and adds a separate development case library for documents,
retrieval, writing, memory and tool decisions across short/long contexts. It keeps
absolute task quality, engine fidelity and performance as separate reports.
This is a proposal with CPU preparation tools, not a replacement for this historical
plan, the registered gate, or any experiment's frozen original answers.
