---
id: mlx-foreign-provider-ordering-and-array-lifetime
op: gemm.projection
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: applegpu_g13s (Apple M1 Pro), MLX 0.32.3, macOS 26.0
regime: BF16 B1, fixed linear row counts M=1 or M=2, default GPU stream
verdict: CONDITIONAL
effect: 1560 complete saved-input calls / 3407872 output values exact to MPS; baseline MLX differed at 308 values; no accepted end-to-end result or speedup
evidence: fixed operator/integration audits PASS in scopes15/17; scopes16/18 full-model predictor floors FAIL; campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap
source: main f9df3abe4fec84289857c1c1b0ae52a5496d8a91, 40eb18ac612fff6337e2e9fe703816bb69093ed0, 1ee2b1e84b18a6446515084b0e4be79eabb4c119
date: 2026-10-09
model-scope: fixed MLX consumers calling a foreign Metal provider
preconditions: pinned public APIs and exported ABI, untracked allocations and concurrent encoders, explicit array ownership, fixed supported shape/dtype/layout/stream contract
failure-modes: drained inputs conceal dependency failures; native buffer retention does not establish MLX allocator ownership; header visibility does not prove symbol export; isolated exactness does not establish model parity
---

## Mechanism

An MLX operation can call an Apple GPU provider without Torch compute, but a
shared command buffer alone does not establish dependencies or array lifetime.
Pinned MLX uses untracked Metal buffers and concurrent compute encoders.
Retaining an Objective-C buffer or NDArray wrapper does not establish that the
MLX allocator's `array::Data` owner survives until GPU completion.

The tested construction uses a real tracked input-marker dispatch, closes that
encoder, brackets foreign MPS encoding with fresh same-buffer Metal event
signal/wait operations, and publishes the output with a real tracked dispatch.
A completion handler retains input, output and scratch Data owners plus native
aliases. MLX owns submission and completion. `eval_gpu` neither commits nor
waits on the CPU. The foreign encoder closes on the controlled exception path.
The output is not an MLX temporary, because this version's temporary cleanup
excludes it from the input/output sets used to publish fences.

This is a **sufficient design for the tested cases**. No barrier-removal study
proved minimality. The recipe does not claim every marker or event is necessary
on every MLX version.

## Evidence and transfer boundary

The [scope15 audit](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/native-integration/INDEPENDENT-AUDIT.md)
checks 31 rows, 62 complete array pairs and three negative controls. The
[scope17 audit](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/native-expanded/INDEPENDENT-AUDIT.md)
repeats that matrix, adds 44 rows and 100 pairs plus four stride controls, then
compares all 780 remaining-linear calls twice. Tests cover real lazy producers,
an earlier command-buffer producer, two consumers and a native chain, changed
compiled inputs, positive offsets, reference drops with allocator pressure,
and safe host-error cleanup. The [source plan](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/NATIVE-LINEAR-INTEGRATION-PLAN.md)
and pinned build receipts identify the ownership and synchronization APIs.

Before transfer, check the destination allocator, encoder tracking, public
headers, dynamic exports and framework submission owner. Header visibility was
insufficient for the installed MLX Event constructor; the tested design used
public Metal events. Validate complete producer-to-provider-to-consumer results,
not only a standalone operation on drained inputs.

Only fixed BF16 shapes and the default stream were tested. No arbitrary-shape,
multi-stream, autodiff, general asynchronous or deployment qualification follows.
The [full-model native-linear trial](../campaigns/qwen3-tts-m1pro-mlx-msl-astra-12h-20261009/bootstrap/native-all-model/INDEPENDENT-AUDIT.md)
failed every predictor case's 98% floor. There is no qualified target, accepted
speedup or general private-dispatch claim.

This recipe postdates the campaign's original 101-recipe snapshot and does not
alter that snapshot. The related [native C-ABI recipe](standalone-native-operator-c-abi-seam.md)
has different CUDA/ABI preconditions; this result does not re-verify its gate or
latency claims.
