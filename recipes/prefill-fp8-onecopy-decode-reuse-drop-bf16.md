---
id: prefill-fp8-onecopy-decode-reuse-drop-bf16
op: gemm.projection
technique: kernel-substitution
bottleneck: deploy-footprint
hardware: sm_120 (RTX 5070 Laptop 8GB WSL2)
regime: prefill B=1 T=4096 + graph decode, declared prefill-fp8 board, graph capture
verdict: CONDITIONAL
effect: one-copy residency — the graph DECODE path reuses the already-resident prefill rowwise-fp8 weights (no third copy) so the redundant bf16 backing of the fully-fp8 masked roles can be freed. mlp_gate_up-only (mask 0-14,16-23) drops the 1104 MiB bf16 gate_up backing: reserved-after-prefill 5464 -> 4360 MiB, allocated 5083 -> 3979, GPU free-headroom 1213 -> 2583 MiB; GATE 126/128 PASS (== the decode-fp8 gate_up board), gen@4k 87.3 -> 97.3 t/s (+11%, fp8 M=1 decode is faster), PP@4k FLAT within noise (11397 vs 10673, prefill graph byte-identical). Widening to gdn_qkv+gdn_out drops another ~576 MiB but the decode razor is NON-MONOTONIC: composed gate_up+gdn_qkv+gdn_out FAILS 124/128 (+2 flips from gdn). PP does NOT improve because prefill @4096 is NOT VRAM-edge-bound at this board (1213 MiB free at peak) — C11 lowmem already cleared the crater; so this closes deployment FOOTPRINT (5.3 -> 4.36 GB toward SGL fp8-native 3.16 GB) NOT the Board-B PP gap (0.72x, an SGL fp8-CUTLASS MFU gap).
evidence: runs/prefill-fp8-onecopy-close-sgl/ (residency_baseline.log peak 5464 free 1213; residency_onecopy_gateup.log reserved 4360 free 2583; gate_onecopy_gateup.log 126/128; gate_onecopy.log full-board 124/128 FAIL; gate_default.log 127/128 default byte-identical; negctrl_default.log 111/128 + negctrl_onecopy.log 113/128 REJECT; boardA_baseline.log 11397 / boardA_onecopy.log 10673 PP, gen 87.3->97.3). Kill switch ENGINETAILOR_QWEN35_FP8_ONECOPY=0 (default OFF); role subset ENGINETAILOR_QWEN35_FP8_ONECOPY_ROLES (default mlp_gate_up).
source: task/prefill-fp8-onecopy-close-sgl RESULT.md (cell 7, C12)
date: 2026-07-26
model-scope: hybrid decoder (Gated-DeltaNet linear-attn + periodic full-attn), full_attention_interval=4
preconditions: declared prefill-fp8 board (opt-in, default stays bf16); 8GB VRAM; sm_120; teacher-forced gate is acceptance authority; the fully-fp8 role's prefill mask must cover every layer it runs so decode can reuse the SAME rowwise fp8 bytes; the gate's eager-oracle reference trajectory runs the bf16 oracle IN-PROCESS, so the bf16 drop must be deferred to the GraphDecoder AFTER the first prefill graph capture (never at model construction)
failure-modes: (1) dropping bf16 at model construction breaks the gate — its reference_trajectory calls the bf16 oracle `forward` in the same process/model as the engine; drop only after prefill capture. (2) the decode fp8 razor is NON-MONOTONIC across roles: gate_up-only 126/128 PASS but +gdn_qkv+gdn_out 124/128 FAIL — re-gate every widened ENGINETAILOR_QWEN35_FP8_ONECOPY_ROLES set, never assume additivity. (3) expecting a PP win: at this board prefill is NOT VRAM-edge-bound (peak reserved 5464, 1213 MiB free) so freeing residency yields ~0 PP; the footprint win is a deployment property, and Board-B's PP gap is kernel-efficiency (SGL one fp8 CUTLASS GemmUniversal) not footprint. (4) the drop reduces the prefill+decode STEADY peak only because decode also runs fp8 on the dropped role; a reload-before-decode variant restores the 5464 peak and buys nothing net.
supersedes:
---

## Mechanism

C11 (`...cpu-stage-defrag`) removed the fp8 weight-prep fragmentation *tail* but
named the remaining Board-B residual as the **1680 MiB bf16 backing** of the
fully-fp8 prefill roles (census: gate_up 1104 + gdn_qkv 432 + gdn_out 144) held
*additively* beside the fp8 copies, vs SGLang's single fp8-native 3.16 GB stack.

One-copy: make the graph **decode** path (`_mlp_static`, `_gdn_static`) read the
**same** `self.mlp_gate_up_w_fp8` / `self.gdn_*_w_fp8` tensors the prefill board
already prepared (not a separate `_prepare_decode_fp8_weights` copy — that would
ADD a third copy). Then the bf16 backing of those roles is dead on the whole
graph path (prefill already fp8, decode now fp8), and the deployment engine frees
it. `ENGINETAILOR_QWEN35_FP8_ONECOPY=1` (default OFF), subset via
`ENGINETAILOR_QWEN35_FP8_ONECOPY_ROLES` (default the razor-safe `mlp_gate_up`).

The drop lives in `GraphDecoderQwen35._capture_prefill_graph` **after** the graph
is recorded, calling `Qwen35._apply_onecopy_drop()` which moves each dead bf16
weight to CPU (frees VRAM, keeps a defensive host copy). This ordering is load-
bearing: the acceptance gate builds the engine and the bf16 oracle in one
process and runs the oracle reference trajectory first — so the bf16 must still
be GPU-resident at construction and only vanish once the engine owns the path.

## Why it is CONDITIONAL, not a WIN

Two independent ceilings, both measured on tip:

1. **Not VRAM-bound.** Post-C11 the fp8 board's prefill peak reserved is 5464 MiB
   with 1213 MiB free — no PCIe paging to relieve. Freeing 1104 MiB (-> 4360,
   2583 free) leaves PP flat. Board A >=5% PP is unreachable by residency here.
2. **Non-monotonic razor.** Only `mlp_gate_up` (skip hot layer 15) survives the
   98% gate as decode fp8 (126/128); adding the two GDN roles flips 2 more
   (124/128). So the full 1680 MiB cannot all be dropped at 98%.

Net: a durable ENABLE substrate that halves the additive-residency gap to SGL
(5.3 -> 4.36 GB) with GATE PASS and a +11% gen bonus, but not a PP win and not a
Board-B >=0.95x close. Reopen the GDN arm with a passing per-layer decode mask;
reopen Board-B PP with an fp8-native GEMM (out of scope: DeepGEMM sm_120 forbidden).
