---
id: semantic-review-catches-what-numeric-gate-passes
op: campaign.method
technique: acceptance-protocol
bottleneck: numerics-acceptance
hardware: Apple M4 and applegpu_g13s (Apple M1 Pro)
regime: precision- or schedule-changing candidates on long-context agent and document workloads (MiniCPM5-2B, Qwen3-0.6B)
verdict: CONDITIONAL
effect: four candidates passed their registered numerical gate and were rejected by the frozen complete-answer review - M4 ANE K=12 prefill (8.2 % TTFT gain, agent total 85.10 -> 84.10); M4 Qwen3 token-only pipelined generate (TPOT 70.75 -> 67.51 ms, added terminal-station assertion); MiniCPM5 M4 compiled capacity 4096 -> 8448 (3/4 long streams and both agent meanings changed); MiniCPM5 M4 K0/Q0 int8 widen (8K financial values changed)
evidence: EXPERIENCE 2026-10-27 manager-note minicpm-ctx-candidate-admission; runs/m4ctx-pipelined-generate/RESULT.md; runs/minicpm-decode-compiled-capacity/RESULT.md; runs/minicpm-decode-int8-widen/RESULT.md
source: campaigns minicpm5-m4-ane-ctx-20261028, qwen3-m4-ctx-20261025-s02, minicpm5-m4-decode-20261029
date: 2026-10-29
model-scope: any target whose gate scores teacher-forced or short-cell agreement while production generates long free-running answers
preconditions: a frozen set of complete original answers at production lengths, compared by a reviewer that judges meaning and consistency, not token identity
failure-modes: treating a top-1 or RMS budget pass as semantic preservation; running only short gate cells for a change that alters long-offset numerics; judging changed values against the frozen answer alone (the original can be wrong; check consistency with the question)
transfer: generalizes feedback-rollout-gate-length-must-match-production and speculative-attention-arithmetic-changes-cycle-count from rollout length to answer meaning
---

# A green numerical gate does not prove long answers keep their meaning

Four candidates in October passed their registered numerical gate and were
rejected only by the frozen complete-answer review:

| candidate | gate | what the review caught |
|---|---|---|
| M4 MiniCPM5 ANE K=12 prefill | gate_ane agreement 1.0, controls reject | agent answer software 85.10 -> 84.10, total inconsistent with its categories |
| M4 Qwen3 token-only pipelined generate | gate PASS | an added terminal-station assertion |
| M4 MiniCPM5 compiled capacity 4096 -> 8448 | short FP32 cells PASS | 3/4 long streams and both agent meanings changed |
| M4 MiniCPM5 K0/Q0 int8 widen | short gate PASS, lower RMS | 8K financial values changed, unfinished correction appended |

**Mechanism.** The numerical gate scores teacher-forced agreement, or short cells
against an FP32 oracle. Production generates long free-running answers. A change
that moves numerics only at long offsets, or only after the first divergent token,
passes the gate and then compounds in generation. A lower local error, even a
lower cumulative RMS, does not price that.

**How to apply.**

1. Keep a frozen complete-answer review at production lengths in every
   precision-, offset- or schedule-changing protocol. Run it before spending the
   registered benchmark.
2. Judge changed values against the question as well as the frozen original.
   Originals can be wrong; a new value must still be self-consistent.
3. When a review fails, run the off-switch control. It should reproduce the
   frozen original exactly, which isolates the candidate as the cause.
4. Do not redraw an unchanged failed draw. Reopen only with a different fixed
   selection and fresh complete-answer evidence.
