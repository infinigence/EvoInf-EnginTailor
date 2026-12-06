# Metal migration notes

Read only for Metal/MLX work. These checks come from observed EngineTailor →
APXinf migrations on Apple Silicon; the target APXinf checkout remains
authoritative.

## Ownership

- Families own weight interpretation, numerical recipes, request state, and
  compilation scope. `apxinf-mlx` owns native arrays, FFI, and safe fused
  operations.
- Shape-specialized kernels belong behind safe backend wrappers named by
  computational semantics, not model codenames; validate shapes, dtypes,
  indices, layouts, and ownership.
- Rust, CLI, Python, and HTTP serving paths are not automatically connected.
  Exercise each promised interface explicitly and reject unsupported input
  forms rather than falling back silently.

## Checks that matter

| Risk | Check |
| --- | --- |
| SDK signatures match but behavior changes | Pin matching MLX headers, libraries, and metallib. Re-check error propagation, numerics, sampling, and existing models across SDK upgrades. |
| Small shapes pass unsafe indexing | Audit flattened addresses and intermediate products using actual shader integer types (`int` vs `int64_t`) before vector division and row offsets. |
| Equivalent expressions round differently | Follow [Numerical parity](#numerical-parity). Compare intermediates and complete outputs independently. |
| Hybrid prefix-cache reuse corrupts Turn 2 | KV-only `trim_to(LCP)` leaves fixed-width recurrent/ShortConv states stranded at post-decode positions (`P+D`), causing deterministic greedy drift. Snapshot all mutable non-KV states (`ShortConv`, `SwaKvSnapshot`) at chunk/tail/`n_prompt` boundaries and test warm-vs-cold after decode and compaction. |
| Windowed/SWA layers grow $O(N)$ into swap | Minimal 1K–4K benches hide full-sequence KV allocation on sliding-window visits. Measure `phys_footprint` across a long-context ladder (wrap `/usr/bin/time -l sh -c "DYLD_LIBRARY_PATH=... <bin>"` because SIP strips `DYLD_*`); bound SWA visits with sliding linear ring buffers (e.g., `cap=8192`, `W+32` compaction tail). |
| Fused Metal kernel has 1-ULP parity drift | Default Metal FMA contraction or mismatched split-K block indexing causes rare token flips vs reference. Enforce `#pragma clang fp contract(off)` + canonical accumulation order (e.g., deduplicated MoE `slot_m4` vs `gather_qmv`), and route tree-verify alt self-tokens to the canonical `block_idx == N_main % BLOCKS`. |
| Lower-bitwidth KV regresses decode latency | Do not assume INT8 KV beats BF16 on every Apple GPU. On M5 (`applegpu_g17d`), single-cycle native `bfloat4 -> float4` beats `char4 -> half4` unpack at high row counts (`L=10`, 30 simdgroups): keep BF16 TG-staged attention as latency default and symmetric Q8 Global KV as opt-in capacity mode. |
| Non-greedy serving falls back to 1-token sync | Greedy-only ports silently drop speculative acceleration for `T>0`/`top_p`/`top_k` requests. Wire deterministic counter-based Gumbel-Max verify (`SplitMix64`) and verify `exact=true diff=none` vs 1-token reference; keep variable-width compiled graphs (e.g., tree verify) opt-in unless pre-warmed. |
| Geometry tuned on one chip runs everywhere | Key tile/threadgroup shapes, compile boundaries, and Metal 4 NAX/MPP paths by the MLX `architecture` string (e.g., `applegpu_g13s`, `applegpu_g16g`, `applegpu_g17d`), with a load-time probe and exact fallback on unmeasured chips. |
| The port is slower with the same compute | Follow [Latency parity](#latency-parity): process-wide settings first, then graphs and compile boundaries, then custom kernel diffs, then host copies. |

## Numerical parity

To reproduce an MLX reference cleanly:

- Keep the reference's tensor shapes (row count selects GEMV vs GEMM kernels
  and reduction order).
- Mirror `mx.compile` boundaries, including compiled library helpers (`nn.gelu`,
  `nn.silu`, RoPE, sampling). A fused compiled kernel can round differently
  from eager execution depending on chip generation, and also changes primitive
  count.
- Convert Python float operands as Python does (double → float → operand dtype)
  and compute initialization constants (e.g., rotary frequencies) on the same
  device.
- Own the RNG key explicitly; seeded stock MLX sampling can change algorithms
  across SDK versions (e.g., Gumbel-max vs inverse CDF).

## Latency parity

When outputs match but the timing gate regresses, compare in this order:

1. **Process-wide settings.** Reproduce allocator cache limits
   (`set_cache_limit`), wired memory limits, thread counts, and environment
   settings in fresh processes per arm.
2. **Graphs per layer kind.** Export one layer of each kind (`mx.export_to_dot`)
   and diff primitive counts, separating compute primitives from `Contiguous`,
   `Reshape`, and `Slice`.
3. **Kernel sources and launch geometry.** Diff custom Metal kernel sources,
   template arguments, grids, and threadgroup sizes token by token.
4. **Host copies** at device boundaries (e.g., CPU/ANE tile packing or
   per-token tokenizer metadata clones).

## Observed migration evidence (Inkling-2-Mini on Apple M5 Ultra, `applegpu_g17d`, 96 GB)

Porting `thinkingmachines/Inkling-2-Mini` (48-visit looped hybrid 40-SWA /
8-Global Attention + 192 causal `ShortConv(K=4)` + NVFP4/MXFP8 MoE + 3-layer
DSpark MTP) from EngineTailor Stage 4 into APXinf exposed five production-only
mechanisms invisible in minimal short-context single-turn runs:

- **Hybrid `ShortConv` prefix-cache snapshots:** KV-only `trim_to(LCP)` left
  192 `ShortConv` states stranded at post-decode positions (`P+D`), causing
  greedy divergence at character 101 on Turn 2. Snapshotting all 192 states
  (`3.83 MB/cp`) at chunk/tail/`n_prompt` boundaries restored 0-drift 99.5%
  prefix reuse (`8.79×` faster 26K warm TTFT: `2.43 s → 0.28 s`).
- **Bit-exact `slot_m4` & fused SIMD routing:** Enforcing
  `#pragma clang fp contract(off)` eliminated rare 1-ULP divergence vs
  `gather_qmv`; fusing `route_topk` + `slot_m4` planning with hardware
  `simd_prefix_exclusive_sum` removed 48 launches and 48 serial prefix loops,
  lowering the dispatch floor from `SLOT_M4_MIN_ROWS=6` to `5` (lifting
  OpenCode 4-prompt lossless BF16 decode from `180.5 → 194.0 tok/s`).
- **40-visit SWA Ring-KV & adaptive 2-pass `XATTN`:** Bounding SWA visits to a
  fixed sliding linear buffer (`cap=8192`, `1056`-tok compaction tail +
  `SwaKvSnapshot`) eliminated the 317K swap cliff (`87 GB + 4.4 GB swap,
  1.0 tok/s → 35.72 GB, 126.6 tok/s`, 0 swap; `-20.9 GB` at 128K). Adaptive
  2-pass `XATTN` (`<32K` zero-barrier contiguous `vec4`; `>=32K && L>=3`
  ping-pong `uint4` TG staging `TK_STAGE=16`) cut 128K `med_cyc` from
  `46.59 → 34.57 ms` (`-25.8%`, `266.4 tok/s`, 100% bit-exact).
- **M5 BF16 vs Q8 Global KV crossover:** Opt-in symmetric Q8 Global KV
  (`16.5 KiB/tok`) cut 320K peak RAM to `31.89 GB` (`151.1 tok/s`, 100%
  token-exact with BF16, `>3.5M` context capacity), while native 1-cycle
  `bfloat4` conversion kept BF16 TG-staged fastest at 128K.
- **Deterministic sampling, tree verify, and ragged batching:** Counter-based
  `SplitMix64` Gumbel-Max verify achieved `3/3 exact=true` (`152–160 tok/s` at
  7.3K); opt-in Star-Extended Top-2 tree verify kept `4/4` FNV-1a hashes
  bit-exact across 192 `ShortConv` + 48 attention visits; single-launch
  `BATCH_IND` ShortConv + shared Dense/LM-Head + deduplicated MoE scaled ragged
  7.3K–15.4K batching to `B=8: 261.1 tok/s` BF16 (`3.24×`, all slots
  `bit_exact=true`) and `276.0 tok/s` Dense Q8.
