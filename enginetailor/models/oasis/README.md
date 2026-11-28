# Oasis：去噪运行时与 rollout 的边界

Oasis 是滑动窗口 diffusion-forcing rollout，保留自己的帧、噪声和 DDIM
语义，不接入 LLM token/session 接口。

| 文件 | 职责 |
| --- | --- |
| `loader.py` | 导入 upstream open-oasis、加载 DiT/VAE 和输入 |
| `model.py` | 保留冻结的噪声、时间步、DDIM rollout、VAE 编解码参考实现；旧入口兼容 |
| `runtime.py` | `OasisDenoiserRuntime`：变体选择、可逆 shadow、context/glue 连接与缓存所有权 |
| `graphs.py` | 固定窗口 capture、warmup、静态输入/输出和 keepalive |
| `context.py` | temporal KV fill/incremental 与跨步缓存 |
| `glue.py` / `pointwise.py` | 保留既有候选 block/pointwise 实现和选择开关 |
| `gate.py` / `gate_ref.py` / `bench.py` | 既有验证与计时协议，未改动 |

已有 DiT 时可以独立构造去噪器；调用方负责自己的 rollout：

```python
from enginetailor.models.oasis.runtime import OasisDenoiserRuntime

runtime = OasisDenoiserRuntime(dit, device="cuda")
runtime.enable_candidate("graph")
try:
    velocity = runtime.forward_candidate(x_curr, timesteps, actions)
    # 在下一次调用之前消费 velocity；graph 输出会复用同一缓冲区。
finally:
    runtime.disable_candidate()
```

`OasisRollout` 继承同一个候选实现，旧 gate 和 benchmark 的调用方式不变。
其原始构造函数和所有冻结方法保持原样；没有复制另一套 DDIM 或噪声逻辑。
`model._CapturedDenoiser` 保留为新 capture 类的兼容导出。

## 生命周期与约束

- 一个 DiT 由一个 runtime 独占管理。shadow 会修改实例属性以及 upstream 模块
  全局函数；同一进程内并发交错安装多个 runtime 不属于现有支持范围。
- 必须先在 pristine 状态构造 rotary、context、glue，再安装 shadow；卸载逆序
  恢复原绑定。reference 调用之前必须卸载候选。
- 按 `(variant, negative_control)` 保留 shadow/context/graph；卸载不清空缓存。
  graph 捕获的地址依赖这些表和状态持续存活。重新启用复用同一批对象。
- context 优先处理 fill/incremental；固定窗口可走 graph；ramp 回落到带有
  `no_grad` 和 FP16 autocast 的 DiT。compile 的额外 warmup 保持原样。
- 全部旧变体、负对照和历史 VERDICT 保留；本次移动不重新判定任何候选。

这完成了**去噪器边界**的独立，不是完整 standalone rollout 导出：上游 DiT、
rotary 实现仍由 loader/context/pointwise 导入，完整 rollout 仍使用 `model.py`。
本次只验证方法 AST 未变和 CPU fake 生命周期契约；未下载权重、运行 GPU 或
重新给出数值、性能资格结论。
