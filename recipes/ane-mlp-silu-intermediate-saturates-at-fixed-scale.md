---
id: ane-mlp-silu-intermediate-saturates-at-fixed-scale
op: gemm.projection
technique: layout-change
bottleneck: numerics-acceptance
hardware: Apple M4 16 GiB, coremltools 9.0 FP16 ML programs (CPU_AND_NE) beside MLX 0.32.3 GPU
regime: prefill, PAD-1024 tiles, MiniCPM5-2B 42-layer MLP (2048-6144-2048, SiLU)
verdict: WIN
effect: five saturated layers' rel-RMSE vs FP64 oracle 0.073-0.936 -> 0.0002-0.0005 (better than the clean layers' ~0.0007); end-to-end teacher-forced zh 29/33 -> 32/33 (baseline-equal), en 42/42, free-running zh becomes baseline's own text
evidence: runs/minicpm5-wf-probe-8/RESULT.md sections 2-3 (gate not run; prediction at baseline's own 430/433); evidence/attr-fp16.json, evidence/attr-f16rs.json, evidence/config-f16_rs5.json
source: runs/minicpm5-wf-probe-8 (issue #252 round 29)
date: 2026-11-10
model-scope: dense-transformer
preconditions: fused whole-MLP Core ML program whose SiLU(g)*u intermediate is carried at a fixed power-of-two scale; layers whose true intermediate maximum differs by orders of magnitude across the model
failure-modes: fitting the scale on synthetic inputs instead of captured production activations; a fixed five-layer allowlist instead of a compile-time per-layer fit (the saturated set is workload-dependent); assuming IEEE fp16 range (65504) is the usable ceiling - the ANE's effective ceiling for this intermediate is ~2**15
transfer:
---

# Carry the SiLU(g)*u intermediate at a per-layer power-of-two scale, not a fixed one

**Mechanism.** The fused MLP program (gate/up 1x1 convs, SiLU as
x*inverse(1+exp(-x)), down conv) prescale the input by 2**s_in and carries the
SiLU(g)*u product at 2**s_down so the fp16 pipeline keeps precision on small
values. With a fixed s_down=8 fitted on one layer's capture, other layers
whose true act maximum is larger overflow the ANE's *effective* range: the
breaking threshold on M4/coremltools 9.0 sits between 16,945 (clean) and
34,431 (broken) at the 2**8 scale - around 2**15, well below the IEEE fp16
ceiling 65,504. The failure is saturation, not noise: no NaN/Inf, the output
pins at fixed ceilings, and 100% of the squared error concentrates in the few
outlier-activation rows (here mostly the `<s>` attention-sink rows).

**The fix.** `s_down = power_of_two_scale(act_max)` per layer, fitted from
captured production MLP activations (not synthetic): the largest 2**s with
`act_max * 2**s <= 16384`. Powers of two keep the re-scale exact; the I/O
contract (input at 2**s_in, output true-scale) and the compiled size are
unchanged. On MiniCPM5-2B the saturated set {1,7,8,40,41} takes s_down
{6,1,6,4,4}.

**Detection.** Per-layer: run the real captured activations through the
compiled program, score vs an FP64 oracle, and look for rel-RMSE >> 1e-3 with
all of the error in the worst ~1% of rows and no NaN/Inf - that is
saturation, not quantization noise. Offline, `act_max * 2**s_down` vs ~2**15
predicts it before compiling.

**Gotchas.** A workload with different outlier rows saturates different
layers: fit every layer at compile time from a calibration capture. The
re-scaled programs measure *better* than the fixed-scale clean layers
(4e-4 vs 7e-4) because the intermediate keeps more mantissa headroom - the
fixed global scale is leaving precision on the table everywhere, not only at
the saturated layers. The same fixed-scale family on the int8-quantized path
fails differently and worse (27/42 layers, see
`int8-ane-conv-saturation-is-per-layer`).
