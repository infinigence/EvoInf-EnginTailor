---
id:          tied-embedding-output-only-gptq-misses-input-consumer
op:          embedding+gemm.projection
technique:   weight-only-quantization
bottleneck:  numerics-acceptance
hardware:    applegpu_g13s (Apple M1 Pro, 14-core GPU, Metal 4)
regime:      decode, B=1, tied input embedding and output lm_head
verdict:     ANTI
effect:      output-only GPTQ changed accepted W8 127/128 main and 64/64 B4 to calibrated W6 121/128 and 61/64; no product timing was legal
evidence:    candidate gate FAIL; split-prefill 2/2 and Paris PASS; negative control convicted 0/128 plus 0/64; independent supervisor verify green
source:      runs/mlx-native-w6-gptq-product
date:        2026-07-29
model-scope: dense transformer with tied input/output token table
preconditions: one packed table serves both discrete input gather and dense output projection; GPTQ Hessian/objective observes only output activations; quantization error is gate-sensitive
failure-modes: treating lower lm_head output MSE as whole-model fidelity; ignoring gather error because the same table passed at a wider bit-width; tuning after seeing the gate instead of pre-registering both consumers
---

## Mechanism

A tied token table is not one numerical consumer. It is used in two different
ways:

1. input embedding performs a discrete row gather driven by token ids;
2. output `lm_head.as_linear` multiplies dense final hidden states by the same
   rows.

Their activation distributions and error sensitivities differ. A GPTQ Hessian
built only from final hidden states prices the second consumer. It can move
quantization error among rows or dimensions in a way that lowers output
projection MSE while making the discrete input gathers worse.

That inversion occurred on Qwen3-0.6B at native affine W6, group size 64. With
one frozen 128×512-token calibration set and 16×512 held-out segments:

| diagnostic | plain affine W6 | output-only GPTQ W6 |
|---|---:|---:|
| body aggregate normalized output MSE | 4.212845e-4 | 2.056186e-4 |
| tied `as_linear` normalized output MSE | 4.774208e-4 | 2.391453e-4 |
| tied embedding-gather normalized MSE | 4.453550e-4 | 6.580029e-4 |
| teacher-forced main agreement | 122/128 plain; 127/128 accepted W8 | **121/128** |
| sequential B4 agreement | 62/64 plain; 64/64 accepted W8 | **61/64** |

Every output-MSE diagnostic improved, yet the end-to-end gate became worse
than plain W6. Split-prefill stayed 2/2, Paris passed, and the selected
negative control convicted 0/128 plus 0/64, isolating candidate numerics rather
than a permissive or broken judge.

## Transfer rule

Before applying Hessian/error-feedback quantization to a tied table:

1. enumerate every consumer of the packed storage;
2. pre-register diagnostics/objectives for both the gather and projection
   activation distributions;
3. gate the exact composed model—neither per-role MSE nor an output-only
   objective is an acceptance proxy;
4. if the protocol authorizes only an output objective, keep the tied table
   outside that calibration or treat the direction as numerically unpriced.

An untied `lm_head`, or a tied table whose calibration explicitly prices both
consumers, does not satisfy this ANTI recipe's preconditions and must be
measured separately. Wider W8 success also does not prove W6 safety: the
accepted W8 tied table gated 127/128 and 64/64 on the same target, while this
W6 artifact failed before any speed draw.

## Claim boundary

The calibrated codes used the same public native six-bit execution as plain
W6, so calibration could not change kernel speed. Because quality failed, no
balanced product A/B ran and this recipe makes no latency claim. Its reusable
result is the dual-consumer acceptance mechanism.
