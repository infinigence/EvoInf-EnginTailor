# Llama 目标重构实施记录

本轮按用户更新后的范围交付**代码重构**：首个独立目标改为单张 SM103，未下载
8B 权重，不以真模型 GPU gate 或性能复测作为本次交付前提。没有产生性能提升、
SM103 模型质量通过或可发布资格的声明。

## 已落地的结构

| 位置 | 当前职责 |
|---|---|
| `enginetailor/checkpoint.py` | 共享 config/safetensors 读取；旧 Qwen loader 保留同名兼容入口 |
| `enginetailor/backends/decode_graph.py` | 共享单请求 capture/replay；调用方拥有位置与缓存，输出为借用 tensor |
| `enginetailor/models/llama/sm103_bf16_b1/weights.py` | 独立配置检查、只读权重引用和 QKV/gate-up 打包 |
| `enginetailor/models/llama/sm103_bf16_b1/forward.py` | 显式 prefill/extend 与单 token static decode |
| `enginetailor/models/llama/sm103_bf16_b1/engine.py` | 固定实现绑定、请求状态、graph 与 scratch 生命周期 |
| `enginetailor/models/llama/sm103_bf16_b1/generate.py` | greedy/EOS/pending token 规则 |
| `enginetailor/models/llama/sm103_bf16_b1/run.py` | 已锁定本地 snapshot 的独立 CLI |
| `enginetailor/models/llama/target_adapter.py` | 旧 gate/bench、连续缓存及分页 serving 的兼容接入 |

独立目标不 import 旧 Llama model、Qwen 包、服务/控制平面或兼容适配器。
根 `enginetailor` 的公共 plan API 改为惰性导入，保留原 API，但不让独立推理入口承担
未使用的编译/plan 模块依赖。已有 Qwen/Llama 导出 profile 已补齐新传递依赖；
这不是新的 standalone 发布格式，既有 artifact schema 未更改。

## 兼容与所有权

- 旧 loader 的转换和 tied-embedding 行为保持；加载目录的旧优先级仍可用。
- Qwen 保留自己的 prefill/batched graph；只共用 B=1 捕获重放机制。
  旧 `cur_len` 和 `static_logits` API 保留。
- Llama 的参考函数、构造函数和类绑定保持 AST 一致；gate、HF gate、benchmark
  与 KVCache 文件保持逐字一致。
- 旧候选 eager、graph 分派和串行 batch 入口接入新目标，负对照也进入新候选。
- 分页 serving 继续由原 storage/request 生命周期管理，只借用相同的 eager
  forward 和显式 paged attention view；不伪装成连续缓存或创建新调度器。
- Standalone 绑定不读取运行时环境开关。旧入口的 A/B 开关仅在兼容层解析，
  改变选择会创建新的绑定，不修改已创建实例。
- 普通请求与旧借用 cache 均有明确所有权；graph 捕获 callback 不回指 decoder，
  避免新建引用环延迟释放缓存。清理失败保持资源存活、禁止继续执行并允许重试。

## 有限验证与独立审查

本轮受影响的 CPU/兼容性检查为 **101 passed**（另有 3 个 subtests），
发布与模块布局检查为 **10 passed**；投影清单为 499 文件，精确匹配。
执行内容包括 checkpoint 与重构前实现对比、小尺寸 BF16
prefill/prefix/decode/static 数学对比、旧候选入口与多 cache、分页 serving 完整
forward、生命周期、借用输出、graph 调用顺序、独立导入和已有 exporter/plan
行为。CPU graph 测试使用明确标注的模拟器，不算真实 CUDA 捕获验证。

重构前的两个源码快照存于 `tests/fixtures/`，带原始提交和 SHA256，作为独立对照；
不由运行时加载，也不依赖 CI 必须获取完整 Git 历史。它们是固定验证资料，不是
第二份可演进的模型实现。

独立审查发现的以下问题已修复，并覆盖相应接口：warmup 的 scratch-index 写入
必须先于 side-stream wait；旧分页缓存不能套入连续缓存检查；Qwen capture
callback 不得产生持有 decoder 的引用环；同步失败后 close 必须允许重试。

## 未执行的验证

- 真正的 8B checkpoint 完整加载、SM103 gate、HF 对照和负对照；
- SM103 真实图捕获/重放与 FlashInfer、patched DeepGEMM 融合路径；
- 相同计时协议下的 PP/TG 性能回归；
- qualified target/source publication 或发布资格 receipt。

SM103 的一次环境探测仅进入 broker 队列，用户将范围明确为代码重构后已取消，
未执行 GPU payload。未下载模型权重，未修改共享机器环境。

后续进行真实资格验证时，沿用[设计](LLAMA-TARGET-DESIGN.md)中的模型身份和
测量要求，尤其不能把首次 capture 移出原 TG benchmark 后声称同口径加速。
本轮不修改 `main`、`base` 或 `target/*` 发布 ref；源代码在隔离任务分支提交。
