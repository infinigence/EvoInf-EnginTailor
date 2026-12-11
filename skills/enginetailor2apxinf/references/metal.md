# Metal migration notes

Read only for Metal work. These checks come from observed migrations; the target APXinf checkout remains authoritative.

## Ownership

- Families own weight interpretation, numerical recipes, request state, and compilation scope. `apxinf-mlx` owns native arrays, FFI, and safe fused operations. Follow the current `metal_<family>` organization; do not import another family's network or cache.
- Shape-specialized kernels belong behind safe backend wrappers. Name computational semantics, not models; validate shapes, dtypes, indices, layouts, and ownership.
- Rust, CLI, Python, and serving paths are not automatically connected. Exercise each promised interface. Reject unsupported input forms explicitly rather than loading an unusable handle. A serving worker that still executes a Python model does not establish native integration.

## Checks that matter

| Risk | Check |
| --- | --- |
| SDK signatures match but behavior changes | Pin matching headers, libraries, and metallib. Check error propagation, numerics, sampling, and existing models; separate upgrades when needed. |
| Small shapes pass unsafe indexing | Check flattened addresses and intermediate products using actual shader integer types. Cover row offsets, offsets before vector division, and Rust overflow without giant allocations. |
| Equivalent expressions round differently | Follow [Numerical parity](#numerical-parity). Compare intermediates and complete outputs independently. |
| A layer wins but the model does not fit | Separate Q4 storage from compute precision. Include temporary decoding, resident copies, graph-retained weights, staged release, and complete-request peak memory. A harness that keeps references alive can fake a peak. |
| Lazy results publish incomplete state | Complete outputs and state explicitly. Test changed inputs, retained outputs, reset/drop, invalid-then-valid requests, and failures. |
| Compilation claims exceed observations | Distinguish local, block, and step scopes. MLX compile is not CUDA Graph replay; Rust trace reuse does not prove all native JIT is absent. |
| Public options disappear | Test actual CLI/Python argument forwarding and output. Preserve request order, grouped probabilities, and existing caller behavior. |
| A kernel needs newer Metal features | Metal 4 tensor or MetalPerformancePrimitives kernels may not compile on older chips. Gate them with a load-time probe and an exact fallback; qualify each device separately. The probe establishes equality, not speed. |
| Geometry tuned on one chip runs everywhere | EngineTailor tiles and threadgroups were tuned on one device (Clef g20 on the M1 Pro; Qwen-Image GEMM and Qwen3-TTS GEMV on the M4). Key them by architecture as in [hardware coverage](../SKILL.md#hardware-coverage). |
| The port is slower with the same compute | Follow [Latency parity](#latency-parity): process-wide settings first, then graphs and compile boundaries, then host copies. |
| Hybrid prefix-cache reuse corrupts Turn 2 | KV-only `trim_to(LCP)` leaves recurrent/ShortConv states stranded at post-decode positions (`P+D`), causing deterministic greedy drift. Snapshot all mutable non-KV states (`ShortConv`, `SwaKvSnapshot`) at chunk/tail/`n_prompt` boundaries and test warm-vs-cold after decode and compaction. |
| Windowed/SWA layers grow $O(N)$ into swap | Minimal 1K–4K benches hide full-sequence KV allocation on sliding-window visits. Verify `phys_footprint` across a long-context ladder (wrap `/usr/bin/time -l sh -c "DYLD_LIBRARY_PATH=... <bin>"` because SIP strips `DYLD_*`); bound SWA visits with sliding linear ring buffers (`cap=8192`, `W+32` compaction tail). |
| Fused Metal kernel has 1-ULP parity drift | Default Metal FMA contraction or mismatched split-K block indexing causes rare token flips vs reference. Enforce `#pragma clang fp contract(off)` + canonical accumulation order (e.g., deduplicated MoE `slot_m4` vs `gather_qmv`), and route tree-verify alt self-tokens to the canonical `block_idx == N_main % BLOCKS`. |
| Lower-bitwidth KV regresses decode latency | Do not assume INT8 KV beats BF16 on every Apple GPU. On M5 (`applegpu_g17d`), single-cycle native `bfloat4 -> float4` beats `char4 -> half4` unpack at high row counts (`L=10`, 30 simdgroups): keep BF16 TG-staged attention as latency default and symmetric Q8 Global KV as opt-in capacity mode. |
| Non-greedy serving falls back to 1-token sync | Greedy-only ports silently drop speculative acceleration for `T>0`/`top_p`/`top_k` requests. Wire deterministic counter-based Gumbel-Max verify (`SplitMix64`) and verify `exact=true diff=none` vs 1-token reference; keep variable-width compiled graphs (e.g., tree verify) opt-in unless pre-warmed. |
| `Compiled` does not close a >1.5× decode gap | MLX `Compiled` only removes host graph construction (~1–2 ms) and does **not** fuse GPU kernels or cut DRAM traffic. Compile **decode shapes only** (single-shot prefill shapes pay trace tax with zero replay gain), and port proven fused Metal kernels (`MetalKernel`) to cut GPU bytes and launches. |
| Host op counters misdiagnose GPU-bound decode | Rust-side `MetalKernel::call` counters miss kernels executed inside compiled MLX graphs, and low launch count does not imply low GPU time. When `xctrace` is unavailable, separate host vs GPU compute vs GPU bandwidth with competitive-load probes and shape-preserving block ablation before writing kernels. |
| Prefill TTFT jitter blocks decode admission | On loaded or large-context hosts, prefill TTFT drift can reach 2–3%+ while warm decode TPOT stays within ~1%. Gate decode changes on warm TPOT (and TPOT A/A drift) in a same-process paired AB/BA harness, keeping TTFT as a separate guardrail. |

Respect native handle thread/owner constraints; do not add `Send`/`Sync` merely to fit a thread pool.
Sampling, RNG, KV/recurrent state, and stopping conditions remain part of the model contract.
Use the host's measurement isolation rules. Separate preparation from warm timing and retain failed or disturbed runs.
Explicit IO counters do not measure every physical transfer; process-wide allocator statistics are not per-request resident memory.
Qualify exact model/variant/device scopes, not all Apple Silicon from one machine's results.
Identify a device by the MLX `architecture` string: the M1 Pro reports `applegpu_g13s` and the M4 `applegpu_g16g`. The two digits are the GPU generation. MLX picks GEMM tiles by the final letter, which is not a product tier: MLX's comments call `s` "max", but the M1 Pro reports it.

## Numerical parity

To reproduce an MLX reference exactly, port it operation by operation:

- Keep the reference's tensor shapes. The row count selects GEMV or GEMM kernels and their reduction order, so keep computations such as full-row prefill logits.
- Mirror `mx.compile` boundaries, including compiled library helpers such as `nn.gelu`, `nn.silu`, `nn.softplus`, RoPE, and sampling functions. A fused compiled kernel can round differently from the same operations run eagerly, and whether it does depends on the device; equality on one chip does not prove it on another. Keep a boundary even where the eager form is bit-identical: it also changes the graph's primitive count (see [Latency parity](#latency-parity)).
- Convert Python float operands as Python does: double to float, then to the operand's dtype.
- Reproduce host NumPy arithmetic; NumPy float32 `sin`/`cos` differ from libm in the last bit.
- Compute initialization constants (such as rotary frequencies) on the reference's device.
- Own the random key. `mx.random.seed` followed by key-less calls splits the state, passes the second key, and keeps the first. Seeded outputs depend on the MLX version.
- Exact derived representations (FP32 copies of BF16 weights, packed layouts) and provably identical simplifications are allowed; record each as a deviation.
- Record operator reference values from MLX Python of the pinned version on the CPU device.

## Latency parity

When the port matches the reference's outputs but loses its timing gate, compare in this order:

1. **Process-wide settings.** Reproduce what the reference sets for the whole process at load: allocator cache and memory limits, wired limit, thread counts, environment. Look in the engine's load path, not only in the model code: Clef's engine calls `mx.set_cache_limit(1 << 30)` before loading. Check each with fresh processes per arm under the gate's protocol; one long process can hide it (measurement-design §3).
2. **Graphs per layer kind.** Export one layer of each kind from both sides with `mx.export_to_dot` and diff the primitive counts and types. A compiled node in the reference that the port runs as separate operations shows up as extra `AsType`, `Sigmoid` and `Multiply` primitives. Count views and copies separately from compute: the reference's MLP graph had 42 primitives against the port's 14, the extra ones `Contiguous`, `Reshape` and `Slice`. When `xctrace` is unavailable, confirm host vs GPU compute vs GPU bandwidth dominance with a competitive-load probe and rank GPU blocks by shape-preserving ablation before choosing which fused kernel to port first.
3. **Kernel sources and launch geometry.** Diff custom kernel sources, template arguments, grids and threadgroups token by token against the reference.
4. **Host copies** at device boundaries, such as ANE tile packing.

On the M1 Pro, MLX labels every compute encoder "Compute Command 0" in a Metal System Trace, so the trace gives no per-kernel breakdown, and Shader Timeline is unavailable there. Recording a whole run with the Metal System Trace template filled the laptop's disk within about two minutes: free space fell from 21 to about 5 GiB in the session, and the profiling notes give the ktrace as about 12 GB; the run log records only the start. Attach for a few seconds to one request instead. Report each difference's measured share, with the statistic used, and keep the ones that were ruled out.

## Historical evidence

These sources explain mechanisms. They do not imply merged status or prescribe future SDK versions or test counts.

- [#135: loader errors and SDK dependency](https://github.com/infinigence/ApxInf/pull/135). MLX 0.31.2 swallowed late payload-read failures; a public Rust loader regression verified error propagation with 0.32.3.
- [#136: index bounds](https://github.com/infinigence/ApxInf/pull/136). Individual i32 dimensions still allowed overflowing GEMM address products and Q4 transpose offsets.
- [#137: public interfaces and real dependencies](https://github.com/infinigence/ApxInf/pull/137). Repairs covered missing Python schema inference, dropped CLI tuning options, and absent integration prerequisites.
- #137 qualification: stock MLX gave different answers on 11 of 2,386 Clef decisions between the M1 Pro and the M4, so the M4 needed its own stock references.
- #137 decay: MLX-VLM computes the gated-delta decay with a shapeless-compiled `_compute_g_beta`; the eager port matched on the M4 but differed by one value in 4,832 at layer 6 on the M1 Pro, which moved the final probabilities. A layer-by-layer comparison against a stock dump found it; compiling the function made all 32 layers bit-identical on both devices.
- #137 refreeze: while the port targeted Clef g20, EngineTailor merged C14 and then A04 into the campaign engine and removed `g20.py`. With the owner's approval, #137 kept only the stock-equal reference composition, and the performance work moved to the maintained C14 (#145) and A04 (#147). On 2026-10-18 the series was renamed without candidate IDs (see the skill's naming section): C14 is APXinf's `Composition::Gpu`, A04 `GpuAneColumns`, the M4 frontier m4a012 `GpuAneNeurons` (#148); `model_variant` is `auto` | `reference`, and `auto` selects per architecture.
- [#141: sampling across SDK versions](https://github.com/infinigence/ApxInf/pull/141). MLX 0.32.3 samples a single row of logits by inverse CDF, whereas 0.31.2 used Gumbel-max; the same key and logits gave index 4 on 0.31.2 and 7 on 0.32.3 (MLX Python, CPU device).
- [#143: device architecture facts](https://github.com/infinigence/ApxInf/pull/143). `Stream::metal_caps()` exposes the string MLX's own Metal dispatch reads, for architecture-keyed kernel policies.
- [#147: latency parity](https://github.com/infinigence/ApxInf/pull/147) (M1 Pro, 2026-10-20). The column split matched the reference's outputs exactly, but its timing gate measured 1.077 (limit 1.03; median of six block ratios, each block a fresh process per arm; host load ~4-5, accepted by the owner). Profiling found the 11 custom kernel sources and launch geometries identical to the reference, and the same compute primitives in the MLP and attention graphs (the reference adds view and copy primitives). Three measured differences:
  - The reference engine caps MLX's allocator cache at 1 GiB, while the port kept the 15.2 GiB default. The port's processes ended each gate arm with 4.0 GiB cached on the 16 GB laptop. Capping it measured a paired median of 0.946 across six fresh processes (3 pairs; ratio of arm medians 0.961) and 1.005 in one process; by the weighted per-cell minimum the fresh-process pairs were 1.006 / 0.999 / 1.041.
  - The gated-delta layer's two compiled activations (`nn.silu` after the convolution, `_precise_swiglu` in the gated RMSNorm) ran eagerly. The port's layer-0 mixer graph had 48 primitives against the reference's 38. The values were bit-identical. Compiling them measured 0.988 in one process (8 rounds, range 0.878-1.005). Across fresh processes the follow-up measured 1.000 / 0.968 / 1.011 in three blocks at load 4.6-9.0 before a Core ML load failure stopped it, so no fresh-process result exists.
  - The ANE tiles were copied twice on the host (0.5-1%, from profiling).

  With the cache cap and the second copy removed, the gate passed at 0.963 (load 3.55 at the start, 7.02 at the end). The passing head does not include the compiled activations. APXinf gained `apxinf_mlx::set_cache_limit`, and Clef's load sets it process-wide for every composition. Ruled out: the MLX build, kernel compile options and MLP no-op reshape order. Batched Core ML prediction showed no gain on this chip (apple-ane lessons L52). How the cap acts (slower requests under memory pressure) is inferred, not observed. Receipts: laptop `apxinf-worktrees/clef-prof-947/devlocal/prof/{dot-130107,ab-131033,cache-ab-131937}`, `metal-clef-a04/devlocal/metal-clef-a04/m1pro-a04-20261020T{074803,134249}`, `metal-clef-a04/devlocal/et-port-qualification-20261020/PR147-STATUS.md` and `metal-clef-gdn-compiled/devlocal/metal-clef-gdn-compiled/m1pro.log`.
- [#255 / #270 / #271 / #274: Inkling-2-Mini post-migration serving optimization on M5 Ultra (`applegpu_g17d`, 96 GB)](https://github.com/infinigence/ApxInf/pull/274) (2026-11-27 to 2026-12-06). Porting the 48-visit looped hybrid MoE (40 SWA + 8 Global + 192 `ShortConv(K=4)` + 3-layer DSpark MTP) into APXinf exposed five production issues invisible in minimal short-context runs:
  - *ShortConv prefix-cache leakage*: KV-only `trim_to(LCP)` left 192 `ShortConv` states stranded at post-decode positions (`P+D`), causing greedy divergence at char 101 on Turn 2; snapshotting all 192 states (`3.83 MB/cp`) restored 0-drift 99.5% prefix reuse (`8.79×` faster 26K warm TTFT).
  - *Bit-exact `slot_m4` & fused SIMD routing*: adding `#pragma clang fp contract(off)` eliminated rare 1-ULP divergence vs `gather_qmv`; fusing `route_topk` + `slot_m4` planning with `simd_prefix_exclusive_sum` removed 48 launches and 48 serial prefix loops, lowering the dispatch crossover from `SLOT_M4_MIN_ROWS=6` to `5` (`194.0 tok/s` lossless BF16 on OpenCode 4p).
  - *SWA Ring-KV & adaptive `XATTN`*: bounding 40 SWA visits to `cap=8192` (`1056`-tok compaction tail + `SwaKvSnapshot`) eliminated the 317K swap cliff (`87 GB + 4.4 GB swap, 1.0 tok/s` → `35.72 GB, 126.6 tok/s`, 0 swap; `-20.9 GB` at 128K). Adaptive 2-pass `XATTN` (`<32K` zero-barrier contiguous `vec4`; `>=32K && L>=3` ping-pong `uint4` TG staging `TK_STAGE=16`) cut 128K `med_cyc` from `46.59` to `34.57 ms` (`-25.8%`, `266.4 tok/s`, bit-exact).
  - *M5 BF16 vs Q8 Global KV crossover*: opt-in symmetric Q8 Global KV (`16.5 KiB/tok`) dropped 320K peak RAM to `31.89 GB` (`151.1 tok/s`, 100% token-exact with BF16, `>3.5M` ctx), while native 1-cycle `bfloat4` conversion kept BF16 TG-staged fastest at 128K.
  - *Sampling, tree verify, and ragged batching*: deterministic `SplitMix64` Gumbel-Max verify achieved `3/3 exact=true` (`152–160 tok/s` at 7.3K); opt-in Star-Extended Top-2 tree verify kept `4/4` FNV-1a bit-exact across 192 `ShortConv` + 48 attention visits; single-launch `BATCH_IND` ShortConv + shared Dense/LM-Head + deduplicated MoE scaled ragged 7.3K–15.4K batching to `B=8: 261.1 tok/s` BF16 (`3.24×`, all slots `bit_exact=true`) and `276.0 tok/s` Dense Q8.

Update the relevant entry when new evidence supports a reusable lesson. Keep raw experiments and regressions in their owning project.
