# Wall-OSS candidate runtime

Wall-OSS 保持自己的 flow-action 接口，不接入 LLM token 生命周期。

| 文件 | 职责 |
| --- | --- |
| `model.py` | 原有模型构造与受保护的官方参考调用，本轮不变 |
| `runtime.py` | 唯一候选注册表、选择与分发、公开兼容入口和 `LAST_CONTEXT_STATS` |
| `contracts.py` | 候选结果、固定 SwiGLU shape/site 契约及 executor 属性名 |
| `flow.py` | prepare → flow execution → finalize；每种候选仅一份实现 |
| `swiglu.py` | 原地替换/恢复 MLP、native warmup、候选 graph executor 隔离 |

`runtime` 直接重导出 `flow` 和 `swiglu` 的函数，保留 callable 身份、
签名、VERDICT 和 `inspect.getsource` 的实际执行代码。两个实现模块在调用时
显式读取 `runtime` 中的 helper；这是已有 profiler/临时 monkeypatch 的
兼容边界，不是第二份注册表或第二份状态。`LAST_CONTEXT_STATS` 的唯一写入
目标仍是 `runtime.LAST_CONTEXT_STATS`，不能从实现模块复制一份快照。
`contracts` 不依赖分发层；实现模块在函数内部取得 live runtime，因此也能
直接导入，避免初始化循环。

普通路径保留官方输入准备与最终反归一化。prepared 路径仍由原 executor
拥有认证输入、single-use admission、热路径锁及捕获对象；锁保持到最终
输出完成。SwiGLU 上下文保留 `try/finally`，失败时恢复 MLP 和 accepted
executor，热候选 executor 仍保存在原模型属性。原有负控制、默认选择、
精度、grad 上下文和所有候选的状态均未改变。

此拆分仅改变源码职责。Wall-X 与 vendor 执行器仍是外部依赖，未宣称
独立导出；CPU 契约检查不能代替部署硬件上的数值和性能资格验证。
