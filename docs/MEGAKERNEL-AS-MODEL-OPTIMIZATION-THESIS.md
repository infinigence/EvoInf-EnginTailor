# 将 Megakernelization 作为模型优化主线：基于 Wall-OSS/EngineTailor 的研究判断

更新时间：2026-07-28  
性质：已有实验的分析与论文定位，不包含新实验，不启动 EngineTailor manager/worker

## 执行结论

Megakernel 可以作为 EngineTailor 模型优化的一条主线，但主线不应定义为“把模型做成
尽可能大的单一 CUDA kernel”，而应定义为：

> **Target-conditioned adaptive megakernelization**：在固定的
> `(model, hardware, workload)` 条件下，逐级扩大 execution boundary，并由
> 正确性、device-time ceiling 和端到端性能 gate 搜索最优边界。

Wall-OSS/SM100 已经证明这条路线成立：

- operator fusion、suffix graph、action mega-graph、vision/action dual
  mega-graph 和 certified prepared boundary 连续产生正式配对收益；
- R12 把两个 graphs 继续合成一个 whole-call graph 后，结构更接近“单一
  megakernel”，但端到端性能回退 `2.266%`；
- 因此最优目标不是最少 kernel/graph 数，而是满足正确性和安全约束的最小
  end-to-end latency；
- 当前 accepted optimum 是 R11 dual execution-megakernel，而不是 R12
  whole-call graph。

这使 megakernelization 不只是一个实现技巧，而可以成为一套由 EngineTailor harness
驱动的优化方法论。

## 1. 为什么不能把主线写成“kernel 越大越好”

如果只把 megakernel 理解为“单一大 kernel”或“单一 graph”，Wall-OSS
会给出反例：

```text
R11: vision graph + certified boundary + action graph
     80.050808 ms（R12 paired baseline）

R12: one whole-call graph, one cudaGraphLaunch, 19,839 children
     81.864988 ms

change: +1.814180 ms / +2.266286% latency regression
```

R12 的 topology 和 Phase-A correctness 都通过：

- one non-nested graph；
- hot request one `cudaGraphLaunch`；
- zero out-of-graph device work；
- R9/R7 child replay delta 为零；
- flow seed 0/1 exact。

它失败的不是结构完整性，而是性能目标。把两图合成一图只减少约
`0.176 ms` child timeline，却增加了超大 graph 的 host/driver cost。

所以，“megakernel 的大小”与性能不是单调关系：

\[
g_1 < g_2 \centernot\implies L(g_2) < L(g_1)
\]

其中 \(g\) 表示 execution boundary 的粒度，\(L\) 表示端到端延迟。

论文中真正值得研究的问题是：

> 给定模型、硬件和 workload，怎样通过可验证的搜索找到最优执行粒度？

## 2. Megakernelization 的层级定义

为了避免把 CUDA Graph、operator fusion 和 arithmetic kernel 混为一谈，
建议使用下面的层级：

| 层级 | 名称 | 边界 | Wall-OSS 状态 |
|---|---|---|---|
| M0 | eager/operator execution | 每个 ATen/CUDA op 独立 dispatch | 初始 oracle/reference |
| M1 | operator megakernel | 一个语义算子内部融合多个细粒度操作 | RMSNorm fusion，WIN |
| M2 | iterative suffix mega-graph | 固定地址的重复 step/suffix | R6，WIN |
| M3 | stage execution megakernel | 一个完整模型 stage 一次 host launch | R7 action graph，WIN |
| M4 | multi-stage megakernel pipeline | 多个大型 sibling graphs 和显式边界 | R9/R11，当前最优 |
| M5 | whole-call mega-graph | 完整 request 一个 graph launch | R12，结构 PASS、性能 STOP |
| M6 | layer arithmetic megakernel | 在单个 CUDA kernel 内融合 norm/GEMM/RoPE/epilogue 等数学 | 尚未完成正式实验 |
| M7 | model persistent megakernel | persistent scheduler 执行跨层或全模型数学 | 尚无证据 |

这个定义允许把“execution megakernel”和“arithmetic megakernel”分开：

- R7、R9、R11 已经属于 graph-level execution megakernel；
- 它们内部仍有数千至数万个 CUDA child kernels；
- 因此不能声称已经实现 whole-model arithmetic megakernel；
- M6/M7 是否有收益必须由 R11 的 device-time profile 决定。

## 3. 统一优化目标

建议把 megakernel boundary search 写成一个受约束优化问题：

\[
(g^*, k^*) =
\arg\min_{g,k} L(g,k \mid m,h,w)
\]

约束为：

\[
\mathrm{fidelity}(g,k) \ge \tau_f
\]

\[
\mathrm{safety}(g,k)=\mathrm{PASS}
\]

\[
\mathrm{speedup}(g,k) \ge \tau_p
\]

其中：

- \(m\)：固定模型和 checkpoint；
- \(h\)：固定硬件、driver 和软件环境；
- \(w\)：固定 workload/SLA；
- \(g\)：execution boundary；
- \(k\)：边界内部的具体 kernel/backend 实现；
- \(L\)：完整模型端到端指标。

延迟可进一步分解为：

\[
L =
T_{\text{device-math}}
+ T_{\text{device-memory}}
+ T_{\text{host-submit}}
+ T_{\text{host-sync}}
+ T_{\text{runtime}}
+ T_{\text{graph-driver}}
\]

不同 megakernel 层级攻击的是不同项：

- graph capture 主要减少 `host-submit`、`host-sync` 和 runtime orchestration；
- operator/arithmetic fusion可能减少 device-memory、launch 和部分 math；
- persistent scheduling 可能减少跨 kernel 边界，但会增加 register、shared
  memory、occupancy 和调度风险；
- 超大 graph 可能减少 host 边界，同时增加 graph-driver 开销。

因此 EngineTailor 不应使用 “kernel count 最少” 作为 reward，而应始终使用完整
模型的 gated end-to-end metric。

## 4. Wall-OSS 已形成的优化轨迹

### 4.1 Representative accepted states

```text
official/profile anchor        684.920 ms
  -> fused RMSNorm             543.195 ms
  -> R6 suffix graph           189.405 ms
  -> R7 action mega-graph      121.243 ms
  -> R9 dual mega-graph         84.565 ms
  -> R11 prepared boundary      80.212 ms
```

该代表性轨迹从 `684.920 ms` 到 `80.212 ms`，约为：

- `8.539×`；
- latency reduction `88.289%`。

这些数值来自不同实验 epoch，只适合描述 verified-state trajectory，不能作为
同一环境中的严格逐级 ablation。

### 4.2 Phase-local causal effects

| 阶段 | 配对 baseline | candidate | Δ latency | change | 判定 |
|---|---:|---:|---:|---:|---|
| RMSNorm | 595.250 ms | 543.195 ms | -52.055 ms | -8.75% | WIN |
| R6 suffix graph | 669.384 ms | 189.405 ms | -479.979 ms | -71.705% | WIN |
| R7 action graph | 176.533395 ms | 121.242602 ms | -55.290793 ms | -31.3203% | WIN |
| R9 vision graph | 125.134568 ms | 84.565176 ms | -40.569392 ms | -32.420611% | WIN |
| R11 prepared boundary | 85.220581 ms | 80.212460 ms | -5.008121 ms | -5.876657% | WIN/GO |
| R12 whole-call graph | 80.050808 ms | 81.864988 ms | +1.814180 ms | +2.266286% | STOP |

只有这张配对表可以用于各阶段的性能归因。不同阶段的 delta 不能直接相加。

## 5. 实验支持的三个研究假设

### H1：固定 shape VLA 可以通过 execution-boundary coarsening 获得大幅收益

证据强度：**强，已直接支持。**

初始 profile 为：

- wall `684.920 ms`；
- summed GPU busy `98.434 ms`；
- wall-minus-busy `586.486 ms / 85.63%`；
- CUDA child/kernel launches 约 `25,886`。

R6 将正式 paired latency 从 `669.384 ms` 降到 `189.405 ms`。R7 和 R9
继续分别获得 `31.32%` 和 `32.42%` 的阶段内收益。这直接证明固定 shape、
重复 flow/action workload 是 execution megakernel 的高价值目标。

### H2：最优 megakernel 粒度是非单调的，必须搜索而不能预设

证据强度：**强，R11/R12 构成直接反例。**

R11 使用两个 graph launches，R12 只使用一个；但 R12 更慢 `2.266%`。
因此 graph/kernel 数量只能作为结构描述，不能作为 optimization objective。

### H3：正确性和性能 gate 能实质性地改变搜索方向

证据强度：**强，存在多个不同类型的 STOP。**

| 分支 | 被哪类 gate 拒绝 | 对搜索方向的影响 |
|---|---|---|
| R2/R3 | independent family correctness | 必须先修复 `rot_pos` race，不能接受 local timing |
| R8 | real-layer bitwise differential | 停止 vision RoPE fusion，不进入 e2e benchmark |
| R10 | static synchronization audit | 放弃 direct bridge，转向 certified prepared API |
| R12 | paired performance gate | 保留 R11 dual graph，不继续追求 one graph |

这说明 EngineTailor gate 不是实验完成后的形式检查，而是 search policy 的组成部分。

## 6. 为什么这可以成为论文主线，而不只是工程报告

如果论文只描述“调用 CUDA Graph 后变快”，它会更像工程报告。要成为研究
主线，需要把个别实现抽象为以下方法：

### 6.1 新的优化对象

传统 kernel optimization 搜索 tile、warp、pipeline 和 memory layout；
这里增加一个更高层的搜索维度：

> **execution boundary**：哪些操作、循环、stage 和 request region 应当共享
> 一个提交、一个 graph 或一个 arithmetic scheduling domain。

### 6.2 可证伪的 escalation policy

每一级只有在以下条件同时满足时才能进入下一状态：

1. profile 证明目标 overhead 足够大；
2. candidate 保持 frozen oracle 语义；
3. fresh-process、mutation 和 negative control 通过；
4. paired end-to-end 性能超过预注册门槛；
5. 新状态成为下一轮 immutable rollback。

R12 证明 escalation 可以合法停止，而不是为了叙事强行继续扩大。

### 6.3 失败轨迹进入模型优化记忆

R8、R10、R12 分别表达：

- 数值边界；
- host/device synchronization 边界；
- graph-driver 性能边界。

这些失败不是附录噪声，而是用于下一 target 决策的 transferable knowledge。
它们已经被整理到 EngineTailor 的 timeline、recipe 和 trajectory manifest。

### 6.4 Agent-native 的作用

EngineTailor manager/worker 的研究价值不应表述为“自动运行命令”，而应表述为：

- 根据 profile 选择下一级 boundary hypothesis；
- 编译固定 benchmark 和 correctness contract；
- 在 isolated worktree 中生成 candidate；
- 由独立 verifier 决定 WIN/STOP；
- 将 outcome 写回 chronology、variant portfolio 和 recipe；
- 从失败边界恢复，而不污染 accepted rollback。

这样 megakernelization 是 EngineTailor harness 上的一条可执行搜索策略，而不是一个
人工维护的优化清单。

## 7. 当前实验能够支撑的论文结论

可以直接写：

1. 对固定 shape 的 Wall-OSS/SM100 action workload，launch/host
   orchestration 是初始主瓶颈。
2. 分层 execution megakernelization 连续产生显著端到端收益。
3. R7 是 one-launch action execution megakernel。
4. R9/R11 是当前最优的 dual execution-megakernel pipeline。
5. R7/R9/R11 的主要收益来自 host orchestration 消除，而非 GPU 数学减少。
6. whole-call one-graph topology 可行，但比 two-graph optimum 慢 `2.266%`。
7. 正确性、source audit 和性能 gate 均真实地拒绝过候选并改变搜索路线。
8. megakernel boundary 与性能非单调，因此应由 harness 搜索。

应使用限定语：

- “for the pinned Wall-OSS-0.5/SM100 workload”；
- “graph-level execution megakernel”；
- “representative trajectory”；
- “phase-local paired effect”；
- “current accepted optimum”。

## 8. 当前实验不能支撑的论文结论

目前不应写：

1. 单一 arithmetic CUDA kernel 优于 cuBLAS/FlashAttention；
2. whole-model persistent kernel 已经实现；
3. megakernelization 对所有模型、batch 和硬件普遍有效；
4. `8.54×` 是同一环境中的严格逐级 ablation；
5. one graph 必然优于 multiple graphs；
6. 当前路径对动态 camera 数、分辨率、action horizon 或 flow steps 同样成立；
7. R11 已经合入主分支或成为默认路径。

尤其要区分：

> R11 是 branch-local、default-off、independent landing GO；它不是已经
> default-on 的生产 engine。

## 9. 如果把它提升为整篇论文中心主张，还缺什么

以下是后续研究需求，本文件只做分析，不启动这些实验。

### 9.1 统一 environment epoch 的 full ablation

在同一 commit、driver、clock、GPU 状态和进程协议下运行：

```text
eager
-> fused RMSNorm
-> R6
-> R7
-> R9
-> R11
-> R12
```

同时记录：

- median、P90、P99；
- GPU busy 和 wall gap；
- CPU self；
- graph launch/driver time；
- graph build/capture cost；
- peak memory；
- graph 外 device work；
- correctness、freshness 和 negative control。

这会把当前 representative ladder 提升为严格 causal waterfall。

### 9.2 跨 target 外部有效性

至少增加：

- Pi0.5/Orin 的 iterative graph 路线；
- Wall-OSS/SM100；
- 一个非 VLA 的固定 decode/prefill workload；
- 如条件允许，再加入不同 GPU generation。

跨 target 不要求每一级都 WIN。相反，哪些层级因计算/带宽/driver 特性而停止，
正是 target-conditioned search 的证据。

### 9.3 Arithmetic megakernel 阶段

R11 约 `80.21 ms` 中已有约 `72.09 ms` GPU busy。若要求下一候选至少提升
5%，需要先证明约 `4 ms` 以上的 device-time recoverable ceiling。

需要分析：

- vision/action top GPU roles；
- GEMM M/N/K、dtype、layout、output tile 数；
- tile 数相对 SM100 148 SM 的 waves；
- cuBLAS/SDPA/FlashAttention backend；
- HBM intermediate bytes；
- registers/shared/local/spills；
- representative NCU roofline、tensor utilization 和 stalls。

只有证据满足门槛后，才应依次考虑：

1. layer-local residual/RMSNorm/QKV/RoPE/KV-write fusion；
2. gate+up dual GEMM 与 activation epilogue；
3. 多个独立 problem 的 grouped GEMM；
4. back-to-back kernels 的 PDL/GDC；
5. 有足够 waves 时的 persistent/CLC scheduling。

### 9.4 动态性与成本

还应测量：

- graph capture/build amortization；
- shape miss 和 eager fallback；
- 多 camera/分辨率变化；
- action horizon、flow-step 数变化；
- 显存增量；
- cold-start；
- long-tail 和 Python GC；
- 多并发请求下是否仍然盈利。

否则结果只能说明固定 B1 contract，而不能说明一般 serving 行为。

## 10. 推荐的论文叙事

建议中心命题使用：

> **Megakernelization as Evidence-Driven Execution-Boundary Search**

中文可写为：

> **将 Megakernelization 视为由证据驱动的模型执行边界搜索**

论文结构可以是：

1. **Problem**：operator-level optimization 忽略大量 host/runtime
   orchestration，而最大化 fusion 又可能回退。
2. **Method**：EngineTailor 在固定 target contract 下逐级扩大 boundary。
3. **Gates**：oracle、fresh process、mutation、negative control 和 paired
   performance。
4. **Trajectory**：Wall-OSS 从 RMSNorm 到 R11 dual megakernel。
5. **Counterexamples**：R8、R10 和 R12。
6. **Generalization**：Pi0.5/Orin 与其他模型/硬件。
7. **Arithmetic frontier**：从 graph-level optimum 进入 device-math
   megakernel 的决策条件。

建议把图表组织为：

- Figure A：accepted-state ladder + rejected branches；
- Figure B：phase-local paired performance cards；
- Figure C：wall time / GPU busy / host gap decomposition；
- Figure D：boundary size 与 latency 的非单调曲线；
- Figure E：EngineTailor profile → candidate → gate → memory 状态机。

## 11. 最终研究判断

### 作为 Wall-OSS 优化主线

**可行，且现有实验已经足够支撑。**

当前路径已经从 operator fusion 推进到 dual execution-megakernel，并通过 R12
识别出 graph coarsening 的停止点。

### 作为论文的重要 case study

**可行，现有结果已经具备 accepted wins、失败分支、机制分解和独立验证。**

这不再只是“某个 kernel 快了多少”，而是一条可解释、可停止、可回滚的搜索
轨迹。

### 作为整篇论文唯一的普遍性主张

**当前证据还不够。**

需要统一 epoch ablation、跨 target 复现和至少一轮 arithmetic megakernel
实验，才能把结论从 Wall-OSS target-specific evidence 提升为一般方法。

### 最准确的主张

> EngineTailor 能够把 megakernel optimization 组织成一条 target-conditioned、
> correctness-gated、performance-driven 的执行边界搜索主线；Wall-OSS
> 证明该搜索可以获得数量级 trajectory improvement，也可以在结构更大但
> 性能更差的 whole-call graph 处正确停止。

## 相关材料

- [Wall-OSS next two experiments analysis (archived)](ARCHIVE.md)
- [Wall-OSS SM100 EngineTailor trajectory and performance breakdown (archived)](ARCHIVE.md)
- [Harness research evidence assessment (archived)](ARCHIVE.md)
- [EngineTailor architecture](ARCHITECTURE.md)
- [EngineTailor philosophy](PHILOSOPHY.md)
- [Fixed-contract VLA megagraph ladder recipe](../recipes/fixed-contract-vla-megagraph-ladder.md)
- [Machine-readable Wall-OSS trajectory](../paper/manifests/walloss05-sm100-optimization-trajectory-20260728.json)
