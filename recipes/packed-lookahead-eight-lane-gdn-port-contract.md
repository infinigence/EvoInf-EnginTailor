---
id: packed-lookahead-eight-lane-gdn-port-contract
op: gdn.recurrent
technique: kernel-substitution
bottleneck: numerics-acceptance
hardware: Apple M1 Pro / M4, MLX BF16
regime: decode, GDN recurrence with packed lookahead
verdict: CONDITIONAL
effect: Packed mapping with fixed B1, Hk16/Hv32, Dk=Dv128, BF16 q/k/v/beta with FP32 g/state, BF16 reads packed into uint words, one-time-step lookahead, eight-lane reductions returning both output and final state; no measured effect recorded in catalog
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/a04.py, enginetailor/models/clef_flash/m4a012.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-packed-lookahead-eight-lane-gdn
date: 2026-10-31
preconditions: Clef fixed B1, Hk16, Hv32, Dk=Dv128; BF16 q/k/v/beta, FP32 g/state; packed uint BF16 reads, next-time-step lookahead and eight-lane reductions; returns output and final state; head/index layout is part of the port contract
code: enginetailor/models/clef_flash/a04.py:eight_lane_recurrence; enginetailor/models/clef_flash/m4a012.py:eight_lane_recurrence
---

The Clef GDN recurrence is a packed mapping, not the generic eight-lane form: fixed B1, Hk16/Hv32, Dk=Dv128, BF16 q/k/v/beta with FP32 g/state, BF16 reads packed into uint words, a one-time-step lookahead, and eight-lane reductions returning both output and final state. The head/index layout is part of the port contract, so re-derive lanes and indexing for a new head geometry instead of transferring the d3 generic eight-lane mapping, and do not carry an older packed-kernel timing STOP onto a differently bundled implementation.

Distinct from d3 generic eight_lanes mapping: heads and indexing differ. Do not transfer isolated older packed-kernel STOP results onto this later bundled implementation.
