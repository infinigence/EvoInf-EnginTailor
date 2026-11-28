---
id:          kv-write-fusion-combined-buffer
op:          kv-cache
technique:   layout-change
bottleneck:  launch-bound
hardware:    sm_100 (SM100)
regime:      decode, batched (B>=16) and B=1-capable, any context
verdict:     WIN
effect:      B=16 distinct decode 2.715 -> 2.610 ms/step (short), 3.442 -> 3.315 (long); isolated A/B (same fused kernels, ENGINETAILOR_KV_COMBINED on/off)
evidence:    trajectory BIT-IDENTICAL to two-write path (scratch/check_combined_kv.py); GATE PASS 127/128 top-1 99.2%, control convicts 14.8%
source:      task/qwen3-4b-sm100-vllm-decode-gap (RESULT.md), enginetailor/graph_decode.py + enginetailor/model.py forward_static_batched
date:        2026-07-16
model-scope: gqa
preconditions: qk-norm+RoPE already fused so k and v are CONTIGUOUS [k|v] in the qkv projection tail; KV read tolerates a strided seqlen dim (cudnn SDPA does)
transfer: qwen3-4b/sm100/serve-two-graph-r2 (2026-07-28) HELD — the existing combined-KV Graph B path was reused unchanged; Graph A direct-to-slot store measured only 2.009–2.683 ms/admit and its producer did not expose adjacent [k|v], so deeper KV fusion stayed below the 5% entry razor
---

## Mechanism

Static-graph decode writes this step's K and V into fixed max_len buffers with
`index_copy_` — **two** launches per layer (72 across a 36-layer stack). Each
writes only ~16 KB (B·n_kv·d), so the cost is per-kernel fixed overhead
(grid setup / tail), NOT bandwidth — and a CUDA graph does not remove it (the
graph hides *launch* cost, but the kernel still executes its fixed startup).

Co-locate K and V in ONE per-layer buffer `(B, max_len, 2, n_kv, d)`; expose
`k_buf = kv[:, :, 0]`, `v_buf = kv[:, :, 1]` as views for the attention read.
When a fused qk-norm+RoPE kernel (e.g. `sgl_kernel.fused_qk_norm_rope`) has
already left `[k|v]` **contiguous** in `qkv[:, q_size:]`, write both at once:

    kv_src = qkv[:, q_size:].view(B, 2, n_kv, d)       # strided view, no copy
    kv_buf[i].index_copy_(1, idx0, kv_src.unsqueeze(1))  # ONE kernel, both k&v

72 -> 36 KV-write kernels. Pure layout reorg: identical values at identical
positions, so it is algebraically identical (verified bit-identical decode
trajectory, not merely top-1). Only the seqlen stride of the k/v views doubles;
cudnn flash-SDPA reads strided seqlen fine (measured no read-side regression).

## Why it transfers (and where it won't)

- Transfers to any GQA/dense decoder whose KV write is a separate per-tensor
  scatter AND whose qk-fusion leaves k,v adjacent. The saving scales with the
  per-kernel-overhead share of the step, i.e. it matters most once GEMMs are at
  BW-roofline and the tail dominates the gap (here ~0.1 ms of a ~2.6 ms step).
- Requires the fused-qkv precondition: with SEPARATE q/k-norm the fused kernel's
  k and v are distinct tensors (not adjacent), so the single write needs a `cat`
  (a kernel) that eats the saving — keep two writes there. (Implementation keeps
  a two-write fallback for exactly this case.)
- Do NOT expect a win if KV writes are already fused into the attention kernel
  (paged reshape_and_cache) — there is no separate write to collapse.

## Gotchas

- The KV read must accept a strided seqlen dimension. cudnn SDPA does; a kernel
  that demands contiguous KV would copy the whole buffer each step (disaster).
  A/B the read (ENGINETAILOR_KV_COMBINED on/off) before trusting it.
- `qkv[:, q_size:].view(B, 2, n_kv, d)` is valid because the trailing 2·kv_size
  columns are contiguous per row; the row (dim-0) stride being larger is fine
  for `view` (only the split dim must be contiguous).
