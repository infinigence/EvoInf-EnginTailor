---
id: clef-steel-projection-split-and-width-two-mapping
op: gemm.projection
technique: layout-change
bottleneck: numerics-acceptance
hardware: Apple M1 Pro / M4, MLX BF16
regime: decode, projection role-scoped width-two split
verdict: CONDITIONAL
effect: Role-scoped width-two projection mapping: k/v use full-width single linear (one Q4 decode plus one Steel GEMM), q/o and GDN sites use width-two split (two half-width GEMMs with high-half kernel copying low-half output into columns [0,NW) and tiling weight columns [NW,N)); high-half input list ordered weight-first so MLX tape dispatches decode after low-half GEMM without a barrier; no measured effect recorded in catalog
evidence: enginetailor/models/clef_flash/README.md, enginetailor/models/clef_flash/m1pro_mlp_frontier.py, enginetailor/models/clef_flash/m4_mlp_frontier.py, enginetailor/models/clef_flash/protocol_contract.py, enginetailor/models/clef_flash/qualify.py
source: metal-library catalog migration + clef-steel-projection-split-and-width-two-mapping
date: 2026-10-31
preconditions: FP16 GEMM inputs/decoded Q4 weights, FP32 accumulators, BF16 projection outputs; projection sites choose wn2 versus ordinary mapping; k/v use full-width decode while q/o/GDN sites may use halves; original grid assumes aligned K/N and padded64 rows
code: enginetailor/models/clef_flash/m1pro_mlp_frontier.py:_g20_linear,_single_linear,create_linear,_GEMM_SOURCE,_WN2_SOURCE,_WN2_HI_SOURCE,_GEMM_HI_SOURCE,_PROJ_DECODE_SOURCE
---

Clef-Flash roles choose between one full-width projection and a width-two split. `k`/`v` use `_single_linear`: one full-width Q4 decode plus one S13 Steel GEMM. q/o and the GDN sites use `_g20_linear(wn2=True)`: two half-width GEMMs, where the high-half kernel copies the low-half output into columns [0,NW) and tiles weight columns [NW,N) with weight stride NW. The high-half input list is ordered weight-first so MLX's BFS tape dispatches that decode after the low-half GEMM without a barrier; that ordering is load-bearing, not incidental. FP16 GEMM inputs and decoded Q4 weights, FP32 accumulators, BF16 outputs, padded64 rows and aligned K/N are part of the contract. When adapting to another model, do not silently reorder the arithmetic, drop the copy, or change the tails, and re-review role selection and alignment.

High-half input ordering intentionally schedules its decode after the low-half GEMM through MLX tape dependencies. Embedded Steel and source headers are required assets; adaptation must not silently reorder the arithmetic or change tails.
