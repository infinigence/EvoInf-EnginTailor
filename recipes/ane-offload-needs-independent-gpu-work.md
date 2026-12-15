---
id: ane-offload-needs-independent-gpu-work
op: gemm.projection
technique: accelerator-offload
bottleneck: engine-contention
hardware: Apple M4 (Mac16,10) 16 GiB, Core ML CPU_AND_NE beside MLX GPU, macOS 26.5, MLX 0.32.3 / coremltools 9.0
regime: Split MLP execution on GPU and ANE
verdict: CONDITIONAL
effect: Offload only when the GPU has independent work during the same interval.
evidence: Archived 2026-11-13 observation; recheck on the target as described below.
source: EngineTailor recipe archive, ane-offload-needs-independent-gpu-work
date: 2026-11-13
---

# Split MLP execution on GPU and ANE

Offload only when the GPU has independent work during the same interval.

Draw the dependencies around the offloaded operation. Count only work that can run before its output is needed. Measure copy, synchronization and merge costs at each deployed sequence length. A long dependent GPU operation cannot hide the ANE leg.
