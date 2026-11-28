// SPDX-License-Identifier: MIT
// Derived from DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), MIT:
//   `sm100_store_cd`.
// Modified from upstream -- changes: the epilogue computes silu(gate) * up
// and stores half the N width.
// Includes CUTLASS/CuTe headers (NVIDIA, BSD-3-Clause). See NOTICE.
//
#pragma once

// enginetailor: SwiGLU value-epilogue for the SM100 dense BF16 GEMM.
//
// VERDICT: see enginetailor/backends/dg_swiglu.py for the wiring + measured verdict.
//
// WHAT THIS IS
// ------------
// A drop-in twin of `sm100_store_cd` that, instead of storing the raw
// accumulator, computes `silu(gate) * up` and stores only HALF the N width.
// This removes the standalone `flashinfer.activation.silu_and_mul` kernel from
// the batched-prefill MLP: the GEMM writes `intermediate` directly instead of
// materializing the full `[gate|up]` tensor and reading it back.
//
// WHY IT NEEDS NO HOST-SIDE (_C.so) CHANGE
// ----------------------------------------
// The upstream dense BF16 kernel hardcodes `EpilogueIdentity` and its codegen
// (in `_C.so`) has no epilogue slot. But both the kernel impl and this store
// path are HEADERS compiled at runtime by NVRTC, and `SHAPE_N` is a template
// parameter whenever the caller passes `compiled_dims='n'`. So the call site in
// `impls/sm100_bf16_gemm.cuh` selects this store with
// `if constexpr (SHAPE_N == DG_ENGINETAILOR_SWIGLU_N)` — a compile-time branch, zero
// runtime cost, no new template parameter, no host rebuild. DeepGEMM's JIT
// cache key folds in the hash of every included header, so edits here
// invalidate the cache automatically.
//
// LAYOUT CONTRACT (offline, done once in Qwen3.__init__)
// ------------------------------------------------------
// `gate_up_w` must be row-permuted so that within each BLOCK_N-wide N tile the
// FIRST BLOCK_N/2 rows are `gate` and the SECOND BLOCK_N/2 rows are the
// matching `up`. For BLOCK_N=256 that is a granularity-128 interleave:
//
//     w_perm[t*256 + o]       = gate_w[t*128 + o]
//     w_perm[t*256 + 128 + o] = up_w  [t*128 + o]        (o in [0,128))
//
// That places `gate[j]` and `up[j]` in the SAME accumulator tile, exactly
// BLOCK_N/2 TMEM columns apart, so one thread can load both with two
// `SM100_TMEM_LOAD_32dp32b8x` issues and emit 8 outputs — preserving the
// upstream 8-elements-per-bank-group store geometry byte for byte.
//
// NUMERICS
// --------
// Deliberately reproduces the two-kernel path it replaces: the fp32
// accumulators are ROUNDED TO BF16 FIRST (what `silu_and_mul` would have read
// back from memory), then silu/mul run in fp32, then the result is rounded to
// bf16. Keeping the intermediate rounding — rather than exploiting the more
// accurate raw fp32 accumulator — keeps this inside the faithful class the
// gate already accepts for `silu_and_mul`.

#include <cute/atom/copy_traits_sm100.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>

// ---------------------------------------------------------------------------
// SILU FORMULATION (the GEMM-BODY lever)
// ---------------------------------------------------------------------------
// The epilogue runs once per OUTPUT element (M*I = 79.7M at the hot shape), on
// the same threads that drive the TMA store pipeline, so its instruction count
// sits on the GEMM's critical path. Measured SASS instruction mix per element
// (nvcc -arch=sm_100a, see scratch/bench_dg_body.py notes):
//
//   0 IEEE_DIV  `g / (1 + __expf(-g))`          ~60 instrs: MUFU.EX2 + a full
//                                               IEEE fp32 divide expanded to
//                                               17 LOP3 + 12 FFMA + 7 BRA of
//                                               denormal/overflow fixups.
//   1 FAST_DIV  `__fdividef(g, 1 + __expf(-g))`  4 instrs: MUFU.EX2 + MUFU.RCP
//                                               + 2 FMUL.  (2 SFU ops)
//   2 TANH      `0.5*g*(1 + tanh(0.5*g))`        3 instrs: MUFU.TANH + 2 FMUL.
//                                               (1 SFU op)  <-- default
//
// Variant 2 uses the algebraic identity  silu(g) = g*sigmoid(g)
//                                               = 0.5*g*(1 + tanh(g/2)),
// which Blackwell evaluates with the single hardware `tanh.approx.f32`
// instruction, halving SFU pressure versus the exp+reciprocal pair and cutting
// ~57 ALU instructions per element versus the IEEE divide.
//
// VERDICTS (measured at M=8192, K=2560, N=19456; "epilogue cost" is the fused
// kernel MINUS the stock identity-store body, so negative = the halved D write
// more than pays for the activation math). Wall = bf16 B16x512 batched prefill,
// same-session medians, 2026-07-20.
//
//   IMPL=0  IEEE divide          KEPT (kill-switch / bit-exact reference)
//     epilogue +0.0089 ms/layer  |  fused 1.181x tip  |  wall 50.89 ms
//     100.00% bit-identical to `silu_and_mul`. This is the previously MERGED
//     opt-in epilogue. Kept because it is the only formulation that reproduces
//     the two-kernel path exactly, which is what a `--strict` A/B would want.
//
//   IMPL=1  __fdividef            REJECTED (dominated by IMPL=2)
//     epilogue +0.0052 ms/layer  |  fused 1.190x tip
//     Still 100.00% bit-identical, so it is a strictly-better IMPL=0 -- but it
//     keeps two SFU ops per element and IMPL=2 beats it on every measurement.
//
//   IMPL=2  tanh.approx identity  MERGED (new default)
//     epilogue -0.0008 ms/layer  |  fused 1.200x tip  |  wall 50.27 ms
//     99.96% bit-identical, max abs 6.25e-2 (one bf16 ULP at that magnitude) --
//     inside the faithful class the gate already accepts for `silu_and_mul`
//     itself. GATE PASS 127/128 = 99.2% on the new default, all 8 stages.
//     Makes the value-epilogue FREE, which is what allowed default-on.
//
// Set to 0 to restore the bit-identical-to-`silu_and_mul` epilogue.
#ifndef DG_ENGINETAILOR_SWIGLU_IMPL
#define DG_ENGINETAILOR_SWIGLU_IMPL 2
#endif

namespace deep_gemm::epilogue {

// Single-instruction `tanh.approx.f32` (MUFU.TANH), sm_75+.
CUTLASS_DEVICE float enginetailor_tanh_approx(const float& x) {
    float r;
    asm volatile("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// silu(x) * y, both operands pre-rounded to bf16 to match the kernel this
// epilogue replaces. Takes/returns raw fp32 bit patterns.
CUTLASS_DEVICE uint32_t enginetailor_swiglu_bits(const uint32_t& gate_bits, const uint32_t& up_bits) {
    // Round through bf16 exactly as a round-trip through memory would.
    const float g = __bfloat162float(__float2bfloat16_rn(*reinterpret_cast<const float*>(&gate_bits)));
    const float u = __bfloat162float(__float2bfloat16_rn(*reinterpret_cast<const float*>(&up_bits)));
#if DG_ENGINETAILOR_SWIGLU_IMPL == 0
    const float out = (g / (1.0f + __expf(-g))) * u;
#elif DG_ENGINETAILOR_SWIGLU_IMPL == 1
    const float out = __fdividef(g, 1.0f + __expf(-g)) * u;
#elif DG_ENGINETAILOR_SWIGLU_IMPL == 2
    const float out = (0.5f * g) * (1.0f + enginetailor_tanh_approx(0.5f * g)) * u;
#else
#error "unknown DG_ENGINETAILOR_SWIGLU_IMPL"
#endif
    return *reinterpret_cast<const uint32_t*>(&out);
}

template <uint32_t BLOCK_M, uint32_t BLOCK_N,
          uint32_t STORE_BLOCK_M, uint32_t STORE_BLOCK_N,
          uint32_t kSwizzleCDMode,
          uint32_t kNumTMAStoreStages,
          uint32_t kNumUMMAStoreThreads,
          GemmType kGemmType, bool kWithAccumulation,
          typename cd_dtype_t,
          typename epilogue_type_t,
          typename pattern_cd_t>
CUTLASS_DEVICE void
sm100_store_cd_swiglu(const utils::PatternVisitor<pattern_cd_t>& smem_cd, uint32_t& tma_stage_idx,
                      const uint32_t& tmem_base_addr,
                      const uint32_t& base_m_idx, const uint32_t& base_n_idx, const uint32_t& batch_idx,
                      const uint32_t& epilogue_warp_idx, const uint32_t& lane_idx,
                      const cutlass::arch::ClusterTransactionBarrier* tmem_empty_barrier,
                      const cute::TmaDescriptor& tensor_map_cd) {
    constexpr uint32_t kNumBankGroupBytes = 16;
    constexpr uint32_t kNumElemsPerBankGroup = kNumBankGroupBytes / sizeof(cd_dtype_t);
    DG_STATIC_ASSERT(cute::is_same_v<cd_dtype_t, cutlass::bfloat16_t>, "SwiGLU epilogue is BF16-only");
    DG_STATIC_ASSERT(kSwizzleCDMode > 0, "TMA D must be swizzled");
    DG_STATIC_ASSERT(STORE_BLOCK_N % kNumElemsPerBankGroup == 0, "Invalid swizzling");
    DG_STATIC_ASSERT(BLOCK_M % STORE_BLOCK_M == 0, "Invalid block sizes");
    DG_STATIC_ASSERT(BLOCK_N % (2 * STORE_BLOCK_N) == 0, "SwiGLU needs BLOCK_N/2 store-aligned");
    DG_STATIC_ASSERT(not kWithAccumulation, "SwiGLU epilogue cannot accumulate into C");

    // Half the N width is produced: gate/up pairs collapse to one value.
    constexpr uint32_t kNumStores = (BLOCK_N / 2) / STORE_BLOCK_N;
    // TMEM column distance from a gate element to its matching up element.
    constexpr uint32_t kUpTmemOffset = BLOCK_N / 2;

    auto advance_store_pipeline = [&]() {
        tma_stage_idx = (tma_stage_idx + 1) % kNumTMAStoreStages;
    };

    constexpr auto kNumMWaves = BLOCK_M / STORE_BLOCK_M;
    #pragma unroll
    for (uint32_t w = 0; w < kNumMWaves; ++ w) {
        #pragma unroll
        for (uint32_t s = 0; s < kNumStores; ++ s, advance_store_pipeline()) {
            auto smem_base_ptr = reinterpret_cast<uint8_t*>(smem_cd[tma_stage_idx]);

            if (epilogue_warp_idx == 0)
                cute::tma_store_wait<kNumTMAStoreStages - 1>();
            cutlass::arch::NamedBarrier::sync(kNumUMMAStoreThreads, 0);

            const auto m_idx = base_m_idx + w * STORE_BLOCK_M;
            // Output N space is half the GEMM N space.
            const auto n_idx = epilogue_type_t::template apply_index_n<STORE_BLOCK_N>(
                base_n_idx / 2 + s * STORE_BLOCK_N);

            #pragma unroll
            for (uint32_t i = 0; i < STORE_BLOCK_N / kNumElemsPerBankGroup; ++ i) {
                auto bank_group_index = i + lane_idx * (kSwizzleCDMode / kNumBankGroupBytes);

                constexpr bool kHasShortcut = (kSwizzleCDMode / kNumBankGroupBytes) == 8;
                auto row = kHasShortcut ? (i / 8 + lane_idx) : (bank_group_index / 8);
                auto col = kHasShortcut ? (i) : (bank_group_index % 8);
                col ^= row % (kSwizzleCDMode / 16);

                uint32_t tmem_addr = tmem_base_addr +
                                     w * BLOCK_N +
                                     s * STORE_BLOCK_N + i * kNumElemsPerBankGroup;
                auto smem_ptr = smem_base_ptr +
                                epilogue_warp_idx * 32 * kSwizzleCDMode +
                                row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;

                // Gate half and matching up half, same tile, BLOCK_N/2 apart.
                uint32_t g[8], u[8];
                DG_STATIC_ASSERT(kNumElemsPerBankGroup == 8, "Invalid type");
                cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr,
                    g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7]);
                cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem_addr + kUpTmemOffset,
                    u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]);
                cutlass::arch::fence_view_async_tmem_load();

                uint32_t v[8];
                #pragma unroll
                for (uint32_t e = 0; e < 8; ++ e)
                    v[e] = enginetailor_swiglu_bits(g[e], u[e]);

                ptx::st_shared(
                    smem_ptr,
                    math::cast_into_bf16_and_pack(v[0], v[1]),
                    math::cast_into_bf16_and_pack(v[2], v[3]),
                    math::cast_into_bf16_and_pack(v[4], v[5]),
                    math::cast_into_bf16_and_pack(v[6], v[7])
                );
            }

            // NOTE: the trip count is halved vs the identity store, so the
            // "last store" test must use kNumStores — using the upstream
            // `BLOCK_N / STORE_BLOCK_N - 1` here would never fire and the
            // TMEM empty barrier would deadlock.
            if (w == kNumMWaves - 1 and s == kNumStores - 1) {
                ptx::tcgen05_before_thread_sync();
                tmem_empty_barrier->arrive(0u);
            }

            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumUMMAStoreThreads, 0);
            if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                if constexpr (kGemmType == GemmType::Batched) {
                    cute::SM90_TMA_STORE_3D::copy(&tensor_map_cd, smem_base_ptr, n_idx, m_idx, batch_idx);
                } else {
                    cute::SM90_TMA_STORE_2D::copy(&tensor_map_cd, smem_base_ptr, n_idx, m_idx);
                }
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
    }
}

} // namespace deep_gemm::epilogue
