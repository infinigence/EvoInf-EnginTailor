# Qwen3.5：dense、原生 MoE 与外部 TP2 入口

当前目录包含三个独立的执行范围：dense 原生路径、原生 MoE 和 SGLang
TP2 外部适配器。它们各自保留模型、精度和工作负载约定；dense 的现有
入口仍是 `python -m enginetailor.models.qwen35.run`。下文先说明 dense，再列出
MoE 与 TP2 的状态和入口。

## 从一次请求读代码

| 文件 | 当前职责 |
| --- | --- |
| [loader.py](loader.py) | 读取 dense 配置及权重 |
| [model.py](model.py) | `Qwen35` 构造、选项解析、FP8 权重准备、冻结参考路径与旧方法入口 |
| [cache.py](cache.py) | `HybridCache`，分配并持有 full-attention KV 和 DeltaNet conv/recurrent 状态 |
| [prefill.py](prefill.py) | candidate prefill、有前缀时的回退、FP8 角色选择和 GDN prefill 路由 |
| [decode.py](decode.py) | 固定形状 decode、显式 idx 写 KV、递归状态原地更新、GEMM 输出复用与 lm_head 修复 |
| [graph_decode.py](graph_decode.py) | 请求重置、GDN 状态快照/恢复、CUDA graph 捕获和生成调度 |
| [run.py](run.py) | 原有推理入口 |
| [gate.py](gate.py) | 原有正确性与性能判据，保持不变 |

`Qwen35.forward_prefill` 和 `Qwen35.forward_static` 现在只是窄委托；
真实计算及各自专用 helper 只在新模块中保存一份。旧的
`from enginetailor.models.qwen35.model import HybridCache` 仍获得同一个类。

## 状态契约

每个 `HybridCache` 独立持有每层 buffer。full-attention 层分配 K/V，
DeltaNet 层分配 conv 和 FP32 recurrent；不存在的 buffer 保持 `None`。

- eager/reference 和 candidate prefill 通过 `cache.len` 写入，
  `append_kv` 不推进长度；所有层完成后才 `advance(T)` 一次。
- static decode 通过传入的 `idx` 写 K/V；不会推进 `cache.len`。
  现有 graph decoder 用 `cur_len`、设备 `idx` 管理 decode 进度。
- conv/recurrent 在计算过程中原地更新。graph warmup 的快照/恢复、
  新请求的清零以及 graph 复用仍归 `graph_decode.py`，此次没有调整。
- GEMM 输出 buffer 仍归模型实例，按 role/shape/dtype 复用；因此返回值
  和捕获 buffer 的生命周期遵循原实现，不能据此新增并发安全承诺。

## 依赖边界与保留限制

这一步是源代码职责拆分，**尚不是完全独立的目标引擎**。构造和权重准备
仍在 `model.py`，prefill 的部分条件回退仍调用冻结 reference helper。
没有新建抽象基类、改变环境变量、选择新精度或删除已有 candidate。

新计算函数显式接收 `_runtime`，其值是旧 `model` 模块。算子和全局 helper
通过该对象读取，使既有 backend/global override 继续生效；新模块无需
反向导入 `model.py`。函数的 `_runtime` 参数仅供内部委托使用，公共调用
签名保持不变。类型检查用途的 cache → model 引用不产生运行时循环导入。

下一步若要获得固定 model × hardware × workload 的独立目录，还需要
明确该目标的精度/执行选择，将构造与权重准备迁至目标，解除 reference
helper 回退依赖，再做该目标需要的资格验证。不能将本次结构调整解释为
已完成该阶段，也不能直接沿用历史性能数字作为本次修改的性能结论。

## 本次检查范围

CPU 小模型检查覆盖混合两类层的 fresh/prefix/单 token prefill、缓存
内容与长度、旧入口委托、全局 override 和 static 路径的长度责任。
另将迁出的 16 个函数 AST（仅归一化 `_runtime` 访问和新增依赖参数）及
`HybridCache` AST 与派发基线比对，并检查冻结 oracle 的传递 helper。
没有下载权重、运行 GPU gate，或重新验证 CUDA graph / FP8 数值与性能。


## 原生 Qwen3.5-122B-A10B MoE

| 文件 | 职责 |
| --- | --- |
| [loader_moe.py](loader_moe.py) | 固定 checkpoint 的清单、原生 block-FP8 权重及 scale 布局检查和加载 |
| [state_moe.py](state_moe.py) | `Qwen35Weights` 权重容器；每个请求独立的 `Qwen35State` KV、conv/recurrent buffer 与长度 |
| [model_moe.py](model_moe.py) | `Qwen35Moe` 的完整显式 forward、分块 prefill 和冻结参考算法 |
| [../../backends/qwen35_moe.py](../../backends/qwen35_moe.py) | 原生 FP8/专家权重契约、透明 reference 算法与候选公共算子调用 |
| [graph_decode_moe.py](graph_decode_moe.py) | CPU 状态快照、原地恢复、固定工作负载 CUDA graph 与 replay |
| [gate_moe.py](gate_moe.py)、[bench_moe.py](bench_moe.py) | 原有正确性检查及测量入口 |

权重由 loader 构造；模型持有权重引用，请求单独持有状态。状态采用固定
122B-A10B 布局：12 层 full-attention KV、36 层 GDN conv/recurrent，全部
为 BF16；不能套用 dense 路径的 FP32 recurrent 约定。`forward` 在所有层
完成后推进 `state.length`；`reset` 只将长度归零并清零 GDN 状态，不清空
KV 或替换 buffer。graph 的快照和恢复继续持有这些固定地址。

`model_moe.Qwen35State` / `model_moe.Qwen35Weights` 仍重导出同一对象，
已有 loader、gate、benchmark 和 graph 无需改变导入。共享的 reference /
candidate 数学通过原有 `reference` 参数选择，整个 `Qwen35Moe` 类保持
原样；没有复制冻结算法来制造另一套引擎，也没有建立对 SGLang scheduler
或模型类的运行时依赖。此次完成状态所有权拆分，不声明新的硬件资格或性能。

检查覆盖 CPU/meta 布局、请求隔离、重置后的地址稳定，以及小 CPU buffer
的原有 graph snapshot/restore 消费接口；未执行 CUDA graph 或全模型推理。

## SGLang TP2 外部适配器

[sglang_tp2_contract.py](sglang_tp2_contract.py) 固定外部 SGLang revision、
Qwen3.5-122B-A10B-FP8 snapshot、包版本、SM100 TP2 设备与工作负载，并提供
原生 oracle 子进程接口。它与上述原生 MoE 是不同的执行提供方；历史 SM100
约定不因当前机器改为 SM103 而被重新标记。

- [gate_sglang_tp2.py](gate_sglang_tp2.py)：验证提供方和 teacher-forced 结果。
- [bench_sglang_tp2.py](bench_sglang_tp2.py)：按现有固定工作负载测量。
- provider plugin (`../../../targets/qwen35-122b-a10b-fp8-sm100-tp2/provider_plugin/README.md`, not distributed)：
  外部进程、配置及可导出插件的真实实现和使用约定。

这些入口保留原有协议、模型来源、阈值与环境核查；本次没有启动服务或
重新执行历史 SM100 测量。
