---
id: ane-program-cache-content-addressed-and-sealed
op: e2e.pipeline
technique: program-cache-keying
bottleneck: deploy-footprint
hardware: Apple M1 Pro / M4, Core ML FP16 ML Programs beside MLX BF16
regime: model load, not request timing
verdict: CONDITIONAL
effect: Build ANE programs at model load, never inside request timing; content-addressed .mlpackage cache keyed on weight/shape plus helper format and CoreML version; atomic publish via temporary-directory rename; sealed so later builds cannot silently replace the measured program
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-ane-load-time-program-cache-and-sealing
date: 2026-10-31
preconditions: coremltools9 MIL, CPU_AND_NE, FP16 tensor inputs; content-addressed .mlpackage cache includes weight/shape key plus helper format and CoreML version; temporary-directory rename publishes complete package; seal rejects later builds
code: enginetailor/models/clef_flash/ane.py:compile_program,weights_key,Async,seal
---

Build ANE programs at model load, never inside request timing, and key the cache on everything that changes the compiled artifact: the weight/shape key plus the helper format and the CoreML version (content-addressed .mlpackage). Publish a package by renaming a complete temporary directory, and seal it so a later build cannot silently replace the measured program. Cache presence proves only that a package exists, not that a live program is resident on the ANE, and CoreML memory sits outside MLX accounting, so both must be counted separately.

Preparation belongs to model load, not request timing. CoreML memory is outside MLX accounting, so both must be counted; do not assume cache presence proves a live program is on ANE.
