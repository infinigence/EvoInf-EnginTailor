---
id: error-ranked-neuron-split-across-ane-and-gpu
op: gemm.projection
technique: accelerator-offload
bottleneck: numerics-acceptance
hardware: Apple M1 Pro / M4, Core ML FP16 ML Programs beside MLX BF16
regime: decode, MLP intermediate neurons split across ANE and GPU
verdict: CONDITIONAL
effect: Split a wide MLP's intermediate neurons by error-ranked low-precision encoding: 5632 lowest-error neurons run on ANE as per-channel int8, next 1248 on ANE as FP16, remaining 5408 on GPU; no measured effect recorded in catalog
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-m4-error-ranked-mixed-precision-neurons
date: 2026-10-31
preconditions: Rank neurons by weight-norm-weighted expected int8 error; 5632 lowest int8 ANE, next 1248 FP16 ANE, remaining 5408 GPU; stable sort and per-weight recomputation; one CoreML program per layer, 128-token tiles; ranking depends on checkpoint weights, so re-derive per model
code: enginetailor/models/clef_flash/m4a012.py:_row_stats,_column_stats,_split_neurons,_int8_per_channel,_ane_mlp_program,create_mlp
---

Split a wide MLP's intermediate neurons by the error their low-precision encoding would add, not by position: rank neurons by a weight-norm-weighted expected int8 error (stable sort, per-weight recomputation), then run the 5632 lowest on the ANE as per-channel int8, the next 1248 on the ANE as FP16, and the remaining 5408 on the GPU with the existing kernels, one CoreML program per layer at 128-token tiles. The ranking depends on the checkpoint weights, so re-derive it per model rather than copying a partition, and use it only when the resident ANE tier fits the host's memory headroom.

Selection depends on checkpoint weights, not neuron position alone. Model/device-specific memory residency and quantization quality must be re-established.
