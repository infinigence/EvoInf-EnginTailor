---
id: ane-program-can-execute-wrongly-under-identical-bytes
op: e2e.pipeline
technique: artifact-validation
bottleneck: numerics-acceptance
hardware: Apple M4 16 GiB, Core ML compiled programs (.mlmodelc) on CPU_AND_NE
regime: Cached or rebuilt Core ML programs
verdict: ANTI
effect: An artifact size check does not establish numerical parity on the selected compute unit.
evidence: Archived 2026-11-10 observation; recheck on the target as described below.
source: EngineTailor recipe archive, ane-program-can-execute-wrongly-under-identical-bytes
date: 2026-11-10
---

# Cached or rebuilt Core ML programs

An artifact size check does not establish numerical parity on the selected compute unit.

Compare layer outputs on real activation samples with the original implementation. Run both CPU-only and CPU plus Neural Engine policies. In the recorded case 23 of 42 programs failed the device comparison despite matching the expected byte count.
