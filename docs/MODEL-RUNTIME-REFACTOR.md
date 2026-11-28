# 后续模型运行路径重构

本轮继续上次 Llama 的**代码重构**范围：不下载权重，不启动 GPU 工作负载，
不以真模型正确性或性能复测作为交付前提。基线为
`ec2dccf0a62dec91a1bcfe52ad37e1d30973b9e5`，本轮源码位于隔离任务分支。
以下说明已经改动的代码，不把结构调整当作性能或部署资格结果。

## 本轮落地

| 模型/部分 | 新的阅读入口 | 实际完成的边界 |
|---|---|---|
| Qwen3 BF16 B=1 | [目标 README](../enginetailor/models/qwen3/sm103_bf16_b1/README.md) | 独立 weights、forward、engine、generate、CLI；支持的 BF16 组合进入新路径 |
| Qwen3 原有其他组合 | [兼容选择](../enginetailor/models/qwen3/target_adapter.py)、[原 B=1 执行体](../enginetailor/models/qwen3/standalone_b1.py) | FP8、source-SwiGLU、其他 GEMM/attention 组合继续执行原代码，原因可查询 |
| Qwen3.5 dense | [路径与状态说明](../enginetailor/models/qwen35/README.md) | HybridCache、candidate prefill、static decode 及其专用 helper 分开；旧方法签名保留 |
| Llama + Qwen3 共用部分 | [sequence.py](../enginetailor/sequence.py)、[checkpoint.py](../enginetailor/checkpoint.py) | 相同请求生命周期、greedy pending-token 逻辑、snapshot 摘要校验维护一份 |

没有引入统一模型基类。共享 `sequence.py` 只服务当前两个具有相同连续缓存与
生成接口的自回归模型；不要求 DeltaNet 或动作模型使用它。

## Qwen3

独立目标保留三件不能混同于 Llama 的事情：Q/K head norm、prefill 的三个
独立 Q/K/V GEMM、decode 的 packed QKV；同时保留 residual/delta 与 add-norm
的原运算顺序。新目标不读取运行时环境变量，也不 import 旧 model 或 Llama 包。

旧 `forward_prefill`、`forward_static` 接入同一个兼容层。可执行的旧 backend
组合没有被删除：不在独立 BF16 子集内时，进入完整保留的原 B=1 执行体，不能
静默降成另一种精度或算子。`legacy_reason(model)` 给出具体原因。

原 profiler 会替换 `model.linear`、RoPE/QK helper 或模型方法。兼容层识别这些
插桩，转入原调用链，使原有测量仍能观察到被替换的入口；实例上的 norm、add-norm
和激活 callable 也保留。独立目标自身不依赖这些 legacy 插桩。

`sm103_bf16_b1` CLI 要求显式本地 snapshot 和 SHA256 清单，部署入口限制 SM103。
Python API 可用于小尺寸 CPU 合同检查。该名称不是新发布的 target identity，
也不能证明其 GPU 路径已经得到资格验证。

## Qwen3.5 dense

`HybridCache` 原样迁到 `cache.py`；旧 `model.HybridCache` 仍重导出同一个类。
16 个候选函数分别迁入 `prefill.py`、`decode.py`，旧方法只是保持签名的入口。
它们显式接收旧模块上下文，保留已有算子/global override，而不形成反向 import。

该步**尚不是完全独立的目标引擎**：构造、FP8 权重准备和部分 reference-helper
回退仍由原模块提供。MoE 和 SGLang TP2 路径没有迁移，不能把 dense 的结果当作
它们的重构结果。DeltaNet 的 conv/recurrent 状态、attention KV、graph warmup
的快照恢复与长度责任均保持原语义。

## 共享、保护与导出

- Llama/Qwen3 的 `RequestState`、`Generation`、`generate` 来自同一共享实现，
  旧导入名继续可用。相同状态代码不再各维护一份。
- SHA256 snapshot 校验由共享 checkpoint 模块提供；两个 CLI 不各自维护解析器。
- 迁出的 checkpoint reader 和 Qwen3.5 HybridCache 继续受原 change-policy
  保护，因为它们仍参与参考执行。候选 forward/runtime 没有被整体封死。
- 现有 Qwen/Llama exporter profiles 补齐新的传递依赖，保留历史 source-layout
  识别与已发行 artifact descriptor。没有新增一个未经验证的发布 profile。
- Qwen3.5 当前没有相应的通用 exporter profile；本轮不虚构它们的导出支持。
  源码清单已记录新模块，真正发布时仍须建立目标闭包及资格记录。

## 检查与限制

受影响的 CPU/兼容性检查通过：本批模型小尺寸 forward、prefix/cache、候选路由、
旧 profiler hook、共享状态/生成、原 plan/export 行为；首次组合检查为 123 项；随后 4 项冻结/共享/导出/保护检查、10 项发布与
模块布局检查也通过。源码投影精确匹配 517 文件清单。
另外记录了 19 个冻结 reference/helper AST，Qwen3 原 B=1 执行体以及 Qwen3.5
16 个迁移函数/HybridCache 的等价检查。

没有进行真模型 GPU gate、FP8/CUDA 数值资格或性能测试，也没有发布 qualified
receipt。其余模型（Pi05、WallOSS、Oasis、MLX、外部适配器）保留原路径，等待
各自按真实状态与依赖边界继续整理。
