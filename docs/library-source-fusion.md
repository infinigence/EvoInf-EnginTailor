# 库调用 vs 源码融合：enginetailor 的可改性分层

> **状态（2026-07-20）**：分析结论入 EXPERIENCE + recipe
> `header-jit-source-fusion`。不是一次 WIN 跑，而是后续融合任务的决策框架。

## 1. 问题

enginetailor 热路径大多在调开源库。跨算子融合难，是否主要因为“调库 / 黑盒边界”？
能否读源码、改源码，或只提取关键路径做成 standalone 再融合？

## 2. 结论（短）

- **是**：跨库、无 epilogue hook 的黑盒（cuDNN SDPA、cuBLAS 启发式）是融合的主墙。
- **不完全是**：同库、头文件 JIT（DeepGEMM、SGLang `jit_kernel`）可以改 / vendorize，
  你们已经用 DeepGEMM SwiGLU epilogue 证明过。
- **优先策略**：对 JIT 库做「读源码 → vendor 补丁 / 合并 `.cuh`」；
  对简单 elementwise 可「抽核心 → enginetailor standalone」；
  对 cuDNN 类墙才换后端或长期自定义。
- **不要**一上来写整层 megakernel；GEMM 已在峰值，收益在消中间张量。

## 3. 可改性分层（本机 `sglang` env）

| 层级 | 代表 | 路径示例 | 融合方式 |
|------|------|----------|----------|
| **A. 头文件 JIT（最好改）** | DeepGEMM、SGL JIT | `deep_gemm/include/...`；`sglang/jit_kernel/csrc/elementwise/{qknorm,rope,fused_qknorm_rope}.cuh` | vendor 拷贝 + NVRTC；改 epilogue / 合并相邻 `.cuh` |
| **B. 开源预编译** | 部分 FlashInfer | `site-packages/flashinfer` | 可读；改完常需重编 `_C.so`；epilogue hook 有限 |
| **C. 黑盒** | cuDNN SDPA、cuBLAS/nvjet | 无源码 epilogue | 换库 / 自己写 / 接受边界 |

已落地范例：`enginetailor/backends/dg_swiglu.py` + `enginetailor/kernels/deepgemm_swiglu/` →
`vendor/deep_gemm_enginetailor`（不碰 stock install）。

本机已存在、可直接研究的 SGL 资产：

- `jit_kernel/csrc/elementwise/qknorm.cuh`
- `jit_kernel/csrc/elementwise/rope.cuh`
- `jit_kernel/csrc/elementwise/fused_qknorm_rope.cuh` + `fused_qknorm_rope.py`
- `jit_kernel/rope.py`（含 `apply_rope_inplace_with_kvcache`）

注意：旧 `sgl_kernel.fused_qk_norm_rope` 在 prefill k 头上有 **精度 STOP**
（EXPERIENCE）；JIT 版 `fused_qknorm_rope` **不是自动绿灯**——必须用 shared
cos/sin cache + gate 重验，且要保留 merged-QKV 的独立 strides，并最好再融 KV-store。

## 4. 何时“调库”挡住融合

挡住的情况：

1. 库 A 写完中间张量，库 B 再读（跨库 ABI）。
2. 库不暴露 value epilogue / stride-generic 接口（cuDNN SDPA）。
3. 跨库数值栈不兼容（fp8 下 FI residual + SGL qknorm → stage-4 97.5%）。

不挡住的情况：

1. 同库两个相邻 JIT kernel（当前：`fused_inplace_qknorm` → `apply_rope_inplace_with_kvcache`）。
2. GEMM 库允许改 store epilogue（DeepGEMM SM100 bf16）。
3. 消费者变了导致旧 layout STOP 翻转（FlashInfer reshape → SGL symbolic strides）。

## 5. 四条工程路线（性价比）

1. **同库源码融合**（默认首选）— 改 / 合并 SGL 或 DeepGEMM 头文件。  
2. **抽取关键路径 → enginetailor standalone** — 适合 RMSNorm / RoPE / silu 等小算子。
3. **换可融合后端** — 例如带 output-quant 的 FA/CUTLASS；先微基准。  
4. **整层 megakernel** — 研究项；大 GEMM 无法整层驻片上。

### 5b. 源码可见性策略（2026-07-21）

融合未过 WIN bar 时，仍优先采用**可读 / 可 JIT 编辑**的算子，而不是黑盒：

- 例：batched prefill attention 默认 `ENGINETAILOR_BATCHED_ATTN=fa4`（`flash_attn.cute`），
  即使相对 cuDNN 只有 ~0.3 ms 级持平/微赢；`ENGINETAILOR_BATCHED_ATTN=sdpa` 回退黑盒。
- 不为此牺牲 gate：必须 GATE PASS，且 wall 不得显著变差（噪声内 / 略快）。
- 黑盒（cuDNN / cuBLAS 启发式）仅在明确更快且无可视替代时保留。

### 5c. Phase 0 环境钉死 + 探活（2026-07-22）

热路径依赖 FlashInfer / DeepGEMM / sgl-kernel / Triton / FA4 等，但：

1. **安装属于共享 env**（conda `sglang` 或 campaign pin）——一次性钉死，不是每个 worker 现装。
2. **开局必须显式探活**，把 A/B/C 层级与路径写进 baseline：

```bash
python scripts/probe_vendor_env.py --require --out runs/<campaign>/vendor-env.md
```

3. Worker **禁止**对 tip 包 `pip install` / 升级；缺包 → STOP / escalate，修共享 env。
4. 改源码只走 **`vendor/`**（或文档化的 editable pin），不改 stock `site-packages`。
5. Floor 对照：`docs/OPTIMIZATION-FLOOR-checklist.md` §Phase 0 步骤 0.1a–0.1c；G12。

## 6. 与当前 scoreboard 的对应

Live board: [`docs/TIP-SCOREBOARD-qwen3-4b-sm100.md` (archived)](ARCHIVE.md)
（2026-07-22，tip ≥ `d3f80af`）。

| 板子 | 状态（2026-07-22 tip ≥ `d3f80af`） | 源码融合含义 |
|------|------|----------------|
| B16×512 bf16 | qknorm-fuse + FA4 + SwiGLU ~**48.5–50.1** ms | 非 GEMM 命名杠杆已 STOP（add-norm deepen / FA4 latency bar / QKV pin…） |
| B=1 PP@8k bf16 | DeepGEMM SwiGLU **MERGED**；~65.1 vs SGL 64.2 | 残差 ~1.4% — 低优先 |
| B16×512 fp8 | DeepGEMM block-scaled **default-on**：~**33.7 ms**（−13.5% vs rowwise）；领先同日 SGL ~15% | kill `ENGINETAILOR_FP8_GEMM=rowwise`；勿默认开 SGL qknorm-full |
| B=1 PP fp8 | **B28 WIN MERGED-DEFAULT**：`down` DeepGEMM → **23.67 / 52.95** vs SGL **24.71 / 54.92** | kill `ENGINETAILOR_B1_FP8_DG_ROLES=0|off|rowwise`；多 role 仍 gate-red |
| Decode TG | 领先 17–26%；decode-fp8 STOP（M≤64 启动开销） | 不再主投 bitwidth |

已关闭（B19–B28 相关）：post-win / fp8 tip scoreboard、FA4、CuteDSL TGV、
add-norm deepen、DeepGEMM fp8 batched、B=1 selective `down`。

下一波：B29 `gate_up` accuracy unlock（explore-8）；未完成 nsys REPORT 补写。

## 7. 相关

- Phase-0 probe: [`scripts/probe_vendor_env.py`](../scripts/probe_vendor_env.py)
- Floor Phase 0: [`docs/OPTIMIZATION-FLOOR-checklist.md`](OPTIMIZATION-FLOOR-checklist.md)
- Recipe: [`recipes/header-jit-source-fusion.md`](../recipes/header-jit-source-fusion.md)
- EXPERIENCE: `2026-07-20 | …/library-source-fusion-framework`
- Tasks: `bf16-qknorm-rope-store-fuse`, `b1-pp-deepgemm-swiglu-port`
- Prior: `docs/fp8-sgl-flashinfer-numerics.md`, DeepGEMM SwiGLU RESULT
