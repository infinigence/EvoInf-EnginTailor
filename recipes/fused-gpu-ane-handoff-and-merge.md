---
id: fused-gpu-ane-handoff-and-merge
op: gemm.projection
technique: accelerator-offload
bottleneck: host-sync
hardware: Apple M1 Pro / M4, Core ML FP16 ML Programs beside MLX BF16
regime: decode, GPU/ANE MLP split with fused handoff
verdict: CONDITIONAL
effect: One kernel writes both GPU FP16 padded rows and channels-first ANE tiles; mx.async_eval queues packed/y work; all per-layer tiles predicted in one CoreML batch; merge restores scales in FP32 and sums directly into request-owned BF16 output
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-m4-fused-gpu-ane-handoff-and-merge
date: 2026-10-31
preconditions: One kernel writes GPU FP16 padded rows plus channels-first ANE tiles; queue packed/y work with mx.async_eval, predict all layer tiles in one CoreML batch, then FP32 scale restoration and sum directly to request-owned BF16 output
code: enginetailor/models/clef_flash/m4a012.py:create_mlp,_HANDOFF_SOURCE,_MERGE_OUTPUT_SOURCE; enginetailor/models/clef_flash/ane.py:Async
---

A GPU/ANE MLP split pays only if the handoff is fused: one kernel writes both the GPU FP16 padded rows and the channels-first ANE tiles, mx.async_eval queues the packed/y work, all per-layer tiles are predicted in one CoreML batch, and the merge restores scales in FP32 and sums directly into the request-owned BF16 output. This merge owns shared GPU/ANE synchronization and output lifetime; it is not a standalone elementwise kernel, so preserve submission order and the materialization waits rather than re-deriving them from source order.

Owns shared GPU/ANE synchronization and output lifetime. Not a standalone elementwise kernel; preserve submission order, materialization waits and per-layer batching.
