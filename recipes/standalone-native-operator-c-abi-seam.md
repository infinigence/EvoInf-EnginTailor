---
id:          standalone-native-operator-c-abi-seam
op:          rmsnorm
technique:   kernel-substitution
bottleneck:  deploy-footprint
hardware:    sm_100 (SM100), CUDA 13.2 nvcc/ptxas, driver 13.x
regime:      both (batched-prefill add-RMSNorm; per-token independent so decode-shape safe)
verdict:     CONDITIONAL
effect:      Δ≈0 latency (decode within 1%: TG@4k 2.668->2.658, TG@8k 2.808->2.807 ms/tok); durable torch-free operator substrate + stable C ABI; per-op ~1 bf16 ULP vs oracle (4x tighter than the FlashInfer path)
evidence:    ENGINETAILOR_RMSNORM_NATIVE_A=1 enginetailor.models.qwen3.gate 128 PASS (8/8 stages >=98.4%), neg-control PASS, guard PASS; runs/qwen3-sm100-ne-rmsnorm-std-a-baseline
source:      runs/qwen3-sm100-ne-rmsnorm-std-a-baseline (task/qwen3-sm100-ne-rmsnorm-std-a-baseline)
date:        2026-07-24
preconditions: an env-gated backend seam that intercepts the op WITHOUT editing a guard-frozen module (enginetailor/model.py); a fixed dtype/shape surface so a cubin-only .so needs no runtime JIT; the target op is per-token independent (a prefill-wired kernel still gets gate-judged via teacher-forced top-1)
model-scope: dense-transformer
---

# Standalone native operator behind a C ABI, wired through a guard-clean backend seam

**The transferable move.** To make ONE hot op *genuinely torch-free* (own kernel,
own `.so`, no libtorch/tvm-ffi/flashinfer at runtime) without touching the frozen
model/oracle: build a self-developed CUDA kernel behind a **stable C ABI** (raw
device ptr + shape/stride + dtype enum + `cudaStream_t`), ship a **cubin-only `.so`**,
load it with **ctypes** (not `torch.ops.load_library`), and dispatch it from an
**existing backend seam** that the model already calls — env-gated default-OFF with
a graceful fallback. This is candidate A of a native-engine portfolio: it delivers
the *substrate* (ABI + baseline kernel + proof harness), not a latency win.

## Why it works (mechanism)

1. **The seam, not the model, carries the dispatch.** `enginetailor/model.py` is guard-frozen
   (`orchestrate/guard.py` MODEL_SPECS; T3 failed for a single module-level import).
   But the ops it calls live in `enginetailor/backends/*` which are *not* protected. The T1
   AOT bring-up already proved this: `ENGINETAILOR_SGL_JIT_AOT` reroutes `fused_add_rmsnorm`
   inside `enginetailor/backends/sgl_jit_ops.py` with model.py untouched, and it is
   gate-exercised. A new native path is one more `if native.enabled(): try native;
   except fall through` at the *top* of the same seam function. Flag OFF ⇒ the
   `enabled()` check short-circuits before any dlopen ⇒ the default path is
   byte-unchanged (guard PASS, and a post-edit flag-OFF gate reproduces the baseline).

2. **Cubin-only `.so` ⇒ no runtime toolchain.** `nvcc -gencode
   arch=compute_100,code=sm_100 --cudart shared -Xcompiler -fPIC -shared` embeds SASS
   (no PTX) so the driver loads it directly on CC 10.0 — no `ptxas`/JIT at serve time
   (compatible with the campaign's build-toolchain removal). `--cudart shared` keeps
   `libcudart.so` as the only CUDA DT_NEEDED. Prove the boundary three ways:
   `objdump -p | grep NEEDED` (libcudart + libc/libstdc++/libgcc_s only), `nm -D -u`
   (undefined syms resolve to `@libcudart.so.13` + glibc, never torch/c10/tvm_ffi),
   and a fresh-process `/proc/self/maps` probe after a real call.

3. **ctypes adapter keeps torch out of the library.** The adapter reads
   `t.data_ptr()` + `torch.cuda.current_stream().cuda_stream` and packs a struct
   matching the C header. That is *dispatch-time* torch use in the calling process,
   not a link dependency — "standalone" is about what the `.so` links, not what the
   test imports. `torch.ops.load_library` would instead register a torch custom op
   (pulls the torch runtime) — avoid it for a standalone claim.

4. **Correctness is oracle-judged, not bitwise-vs-OSS.** An independent kernel has a
   different fp32 reduction order, so it is NOT bit-equal to FlashInfer/SGL. Judge it
   against `enginetailor/ops/rmsnorm.py:reference` (fp32 reduction) within a *stated bf16
   tolerance*. Doing the residual add in bf16 then reducing the bf16-rounded residual
   in fp32 (exactly what `.float()` on the bf16 tensor does) makes the **residual
   stream bit-exact** (no cross-layer drift) and the normed output ~1 bf16 ULP — here
   4x tighter than the accepted FlashInfer path (1.56e-2 vs 6.25e-2). The gate's
   teacher-forced top-1 is the authority; a prefill-wired op is still judged because
   its norms feed the decode tokens (stages 2/3/4 all shifted <=6/512, all >=98.4%).

## Steps

1. Find a seam that already intercepts the op with model.py untouched (here
   `sgl_jit_ops.fused_add_rmsnorm`, default-ON on the bf16 batched-prefill via
   `model._bp_sgl_add_norm`). If none exists, STOP and report — a model.py dispatch
   refactor is a separate, guard-reviewed task.
2. `native/<op>/`: own `.cu` (obvious-correct baseline first), a C ABI header, a
   `build.sh` → cubin-only torch-free `.so` + a committed `provenance.txt`
   (nvcc/ptxas versions, flags, sha256, objdump/nm, cubin arch).
3. `enginetailor/backends/native_<op>.py`: ctypes loader (lru_cache, arch + ABI-version
   guard), an `enabled()` behind the env flag, and a `NativeUnavailable`-raising
   adapter so any unsupported shape/dtype falls back.
4. Wire the seam; add per-op oracle tests + an objdump/nm linkage assertion.
5. Accept only on `FLAG=1 enginetailor.models.qwen3.gate 128` PASS + neg-control PASS + decode within 1%
   + `orchestrate.guard <base>` PASS (model.py byte-identical) + flag-OFF reproduces
   baseline.

## Gotchas

- **Don't put a `.so` or `.py` at repo root** — guard treats any root-level `.py`/`.so`
  as protected infrastructure. Ship under `native/<op>/…`.
- **Never `torch.ops.load_library`** for a standalone claim (registers a torch op).
- **Lazy CUDA module loading + graph capture**: the kernel's first launch must happen
  during the model's *eager warmup* (before capture), which the seam gives you for
  free since the warmup forward calls the same path. A plain `<<<>>>`/`cudaLaunchKernel`
  on the capture stream is capturable; avoid any alloc/sync inside the C entry point.
- **Prefill-wired, decode-metric task**: the decode graph may call the op through a
  *different* function (here `fused_add_rmsnorm` → FlashInfer direct), so flag-ON
  decode ms/tok is unchanged by construction — the win-class is ENABLE (substrate),
  never a decode WIN from this single op.
