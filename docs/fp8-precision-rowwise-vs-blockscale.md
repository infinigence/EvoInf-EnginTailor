# FP8 精度分析：rowwise vs block-scale（DeepGEMM UE8M0）

> **来源**：B26 根治任务 `qwen3-4b-sm100-fp8-rowwise-deepgemm-rootfix`（tip `dda2050`，
> 2026-07-21，SM100 sm_100）。本文记录诊断阶段的实测观察与推翻的前提。
> 完整 worker 证据见 `runs/qwen3-4b-sm100-fp8-rowwise-deepgemm-rootfix/`
> （`precision_decomposition.txt` / `microbench_gemm.txt` / `gate_*.log`）。

---

## 0. 一句话结论

**B=1 fp8 精度损失的主因不是 UE8M0 幂次尺度，而是 DeepGEMM block-scale 的
「更粗量化粒度」（1×128 act 组 + 128×128 weight 块 vs 真正的 per-row/per-out-channel
rowwise）。** 而 batched 段的 fp8 加速又恰恰来自这条粗粒度 block-scale MMA 调度。
因此「一套契约、又准又快」在现有 kernel 库中不可兼得——这是精度/速度的物理权衡，
不是实现 bug。

---

## 1. 精度分解（rel L2 误差 vs fp32 参考）

M=512，真实 projection 形状，gaussian 激活 + weights×0.02。
命令：`python scratch/fp8_rootfix_bench.py --prec`。

| shape | e4m3_exact | act_ue8m0 | wt_ue8m0 | both_ue8m0 |
|---|---|---|---|---|
| q | 3.74e-2 | 3.75e-2 | 3.74e-2 | 3.75e-2 |
| k | 3.74e-2 | 3.75e-2 | 3.74e-2 | 3.75e-2 |
| v | 3.74e-2 | 3.75e-2 | 3.74e-2 | 3.75e-2 |
| o | 3.74e-2 | 3.75e-2 | 3.75e-2 | 3.75e-2 |
| gate_up | 3.74e-2 | 3.75e-2 | 3.75e-2 | 3.75e-2 |
| down | 3.74e-2 | 3.74e-2 | 3.74e-2 | 3.75e-2 |
| lm_head | 3.74e-2 | 3.75e-2 | 3.74e-2 | 3.75e-2 |

**观察**：
- 在 **rowwise 粒度**下，把 fp32 scale 舍入到 UE8M0 只增加约 **0.3%** 误差
  （3.74e-2 → 3.75e-2）。
- **E4M3 数值舍入是主导项**，且在四种契约下完全相同。
- 结论：**UE8M0 指数格式几乎无害**。这**推翻了 B26 任务书原本的前提**
  （"UE8M0 mantissa 太粗导致 B=1 掉点"）。真正差异是 DeepGEMM 的
  per-128-K / 128×128 **块粒度**比 per-row/per-out-channel **更粗**。

---

## 2. GEMM-only microbench（ms/call，Qwen3-4B 形状）

`ENGINETAILOR_FP8_GEMM=deepgemm python scratch/fp8_rootfix_bench.py --bench`。
- `cublas_rw` = `torch._scaled_mm`（rowwise fp32，cuBLAS）
- `cutlass_rw` = `sgl_kernel.fp8_scaled_mm`（rowwise fp32，CUTLASS SM100 普通 FP8）← 候选
- `dg_block` = `deep_gemm.fp8_gemm_nt`（UE8M0 block-scale，含 act-quant）← 当前 batched

### M=8192（B16×512 batched 目标）

| shape | cublas_rw | cutlass_rw | dg_block | cut/cub | dg/cub |
|---|---|---|---|---|---|
| q 4096×2560 | 0.0735 | 0.0750 | 0.0733 | 1.021 | 0.998 |
| o 2560×4096 | 0.0677 | 0.0701 | 0.0805 | 1.036 | 1.189 |
| gate_up 19456×2560 | 0.3327 | 0.3341 | 0.2855 | 1.004 | **0.858** |
| down 2560×9728 | 0.1640 | 0.1702 | 0.2007 | 1.038 | 1.224 |
| lm_head 151936×2560 | 2.9350 | 2.9547 | 2.5555 | 1.007 | **0.871** |
| TOTAL | 3.6153 | 3.6479 | 3.2914 | 1.009 | 0.910 |

- M=512（短 prefill）：TOTAL cut/cub 0.964，dg/cub 1.583
- M=16（decode-ish）：TOTAL cut/cub 0.792，dg/cub 1.973

**观察**：
- 普通 FP8 rowwise（cuBLAS 与 CUTLASS）在 batched M=8192 **打平**（cut/cub≈1.009），
  **没有加速**。
- DeepGEMM 相对 cuBLAS rowwise 的 −9~14% 加速，**全部来自 block-scale 调度**
  （大 GEMM 上 dg/cub=0.858~0.910）——正是根治方案 §3.1 所禁止的粗粒度 MMA 路径。
- CUTLASS 普通 FP8 rowwise **只在小 M 赢**（M=16 时 0.79×、M=512 时 0.96×），
  即 B=1/decode 区间，不是 batched 目标。
- 结论：**没有一个"普通 MMA + rowwise fp32 scale"的 kernel 能在 batched 段拿到延迟 WIN。**

---

## 3. Gate 验收矩阵（同盒，复现 ×2）

`python -m enginetailor.models.qwen3.gate 128`，SM100 idle，FA4/fp8 修复（`db3b22b`）之后。

| 路径 | stage-1 (B=1) | stage-4 (batched) | 判定 |
|---|---|---|---|
| 统一 CUTLASS rowwise 候选 | 125/128 = 97.7% | 502/512 = 98.0% | **FAIL**（×2 复现） |
| **cuBLAS rowwise 全路径** | 127/128 = 99.2% | 502/512 = 98.0% | **PASS** |
| 生产 split（B=1 rowwise + batched DeepGEMM） | 127/128 = 99.2% | 502/512 = 98.0% | PASS |

**观察**：
- 旧的"rowwise stage-4 97.9% FAIL"是 **FA4 时代**的数据；FA4/fp8 修复后，
  **cuBLAS rowwise 全路径本身即可过 gate**（99.2% + 98.0%）。
- 意外点：CUTLASS SM100 普通 FP8（`sgl_kernel.fp8_scaled_mm`）候选 stage-1
  只有 97.7% —— 它比 cuBLAS `_scaled_mm` 的 rowwise 更差，说明"普通 FP8 rowwise"
  在不同后端实现下 B=1 精度并不等价（CUTLASS 该路径有额外掉点）。

---

## 4. 对策空间（实测支撑）

| 方案 | 精度 | batched 速度 | 结论 |
|---|---|---|---|
| 生产 split（现状） | ✅ 99.2% / 98.0% | ✅ 33.68 ms | 已 ship，零性能损失的工程解 |
| cuBLAS rowwise 全路径统一 | ✅ 99.2% / 98.0% | ❌ ~慢 9%（36.5 vs 32.9 GEMM-only） | 统一但更慢 |
| CUTLASS 普通 FP8 rowwise 统一 | ❌ 97.7% B=1 | ❌ batched 打平 cuBLAS | 又慢又不准 |
| DeepGEMM block 全路径 | ❌ 96.9% B=1 | ✅ 最快 | 快但 B=1 不准 |

**核心权衡**：准确的统一契约（cuBLAS rowwise）能过 gate 但比 DeepGEMM 慢约 9%；
最快的（DeepGEMM block）靠的正是导致 B=1 掉点的粗粒度 block-scale 硬件路径。
二者不可在单一 kernel 内兼得。

---

## 5. 后续可能的真正根治方向（尚未实现）

要在**保留 block-scale 速度**的同时**恢复 rowwise 精度**，需从量化侧而非
GEMM 侧入手（因为误差来自 DeepGEMM 的**粒度**，不是 UE8M0 指数）：

1. **离线 SmoothQuant / 通道均衡**：把 activation outlier 迁移到权重，降低每个
   1×128 block 的动态范围，使粗粒度块量化逼近 rowwise 精度。保留 block MMA 速度。
   需校准数据 + 逐层 α + 完整 PPL/KL。
2. **敏感层混合精度**：逐层 rollback 定位造成 B=1 翻转的最小层集合，仅这些层用
   rowwise，其余保留 DeepGEMM。属于 split 的细化，非单一契约。
3. **更细的 block 粒度**：若 DeepGEMM 暴露 1×64 / 64×64 更细分块，可在速度与
   精度间取新平衡点（需 kernel 侧支持）。

> 注意：本文修正了此前"UE8M0 太粗"的归因。任何后续尝试都应先跑
> `scratch/fp8_rootfix_bench.py --prec` 复核误差来源，再决定动 kernel 还是动量化。

---

## 6. 相关

- 任务：`tasks/qwen3-4b-sm100-fp8-rowwise-deepgemm-rootfix.md`（B26）
- 前置：`docs/fp8-sgl-flashinfer-numerics.md`、
  `runs/qwen3-4b-sm100-deepgemm-fp8-prefill/RESULT.md`、
  `recipes/blockscaled-fp8-scope-by-M.md`
- KernelWiki：`kernel-deepgemm`、`kernel-fp8-block-scale-gemm`、CUTLASS PR 2139
