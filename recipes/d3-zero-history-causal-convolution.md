---
id: d3-zero-history-causal-convolution
op: gdn.recurrent
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: Apple M2, MLX BF16
regime: Causal depthwise convolution on a fresh prompt
verdict: CONDITIONAL
effect: A zero-history convolution can fuse prefill but cannot replace stateful decode.
evidence: Archived 2026-10-31 observation; recheck on the target as described below.
source: EngineTailor recipe archive, d3-zero-history-causal-convolution
date: 2026-10-31
---

# Causal depthwise convolution on a fresh prompt

A zero-history convolution can fuse prefill but cannot replace stateful decode.

Accumulate taps in the original order in FP32 before the BF16 store. Test sequences shorter than the filter, then compare chunked and continuous execution. Keep a stateful path when prior rows exist.
