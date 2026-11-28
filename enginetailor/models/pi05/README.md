# Pi05：视觉、语言前缀与动作去噪

Pi05 输出动作轨迹，不接入 dense LLM 的 token/request 生命周期。

| 文件 | 职责 |
| --- | --- |
| `model.py` | `Pi0Network` 构造、冻结参考 `forward` 及其计算阶段、兼容候选方法入口 |
| `runtime.py` | 候选 attention 选择、vision 编译入口、prefix 准备、compile → graph → eager 分发与动作去噪调度 |
| `gemma.py` | 现有 PaliGemma / action expert 骨干 |
| `compile.py` | 已有分阶段编译执行器及其缓存 |
| `graph.py` | 已有动作阶段 CUDA graph、持久 KV 与捕获资源 |
| `loader.py` | 已有权重和模型加载入口 |
| `gate.py` | 原有动作输出正确性和端到端验证 |

候选仍从 `Pi0Network.forward_candidate(...)` 进入。兼容方法转发到
`runtime.py` 的唯一实现，签名和 inference-mode 入口保持原样。
候选使用同一个 network 的 `embed_prefix`、language prefix、action expert、
`denoise_step` 等参考阶段；这不是脱离参考构造和 Gemma 的独立导出引擎。

运行时以关键字参数 `_model` 接收原模型模块的实时绑定，继续使用原模块的
`torch`、`os`、attention 选择、mask、Gemma 配置与 KV buffer。这样原入口的
插桩或 monkeypatch 不会因静态复制 helper 引用而失效。方法间仍通过 `self`
调用，编译和 graph 缓存继续由 network 和原执行器持有。

候选保留原有 quant/custom-op 上下文及 `finally` 恢复顺序。编译成功直接返回；
非 strict 失败依次回退 graph、eager。CPU 与负对照保持 eager，传入 noise 时
不重复采样。既有 strict 开关、缓存签名和条件实现不在此次结构调整中删改。

检查：`python -m pytest -q tests/test_pi05_runtime_layout.py`。
覆盖冻结参考 AST、候选迁移 body 等价性、公开兼容签名、负对照、noise、
compile/graph/eager 顺序及异常上下文恢复。仅 CPU/fake 检查；未运行 GPU、
下载权重或重做完整模型 gate，因此本次不提出性能或硬件正确性结论。
