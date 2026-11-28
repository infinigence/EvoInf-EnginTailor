# EngineTailor 首个目标引擎设计：Llama BF16 B=1

状态：**代码重构已实现；真模型 GPU 与性能尚未验证**。实施时用户将硬件从
SM100 改为 SM103-M2，并明确本轮仅要求代码重构，不以权重下载和全量 GPU 验收为
交付前提。当前实现及已完成检查见 [实施记录](LLAMA-TARGET-IMPLEMENTATION.md)。
下文保留未来资格验证要求，不能把它们误读为已经执行。本设计依据公开版源码
`8f99aac5d7f886cda2a33b5f6b53190b6e054de2`；组织政策已记录在
[docs/ARCHITECTURE.md](ARCHITECTURE.md)，跨模型进度由
[迁移计划](TARGET-ENGINE-MIGRATION.md)维护。这里细化第一个目标，不新增第二套
运行时配置、验收协议或任务状态系统。

## 1. 第一版具体交付什么

交付一个能独立加载、执行和验证的 Llama 单请求引擎。读者能够从权重准备，沿着
prefill、decode、缓存写入和生成循环，读完实际执行路径。HTTP、连续批处理和发布
平台的改造不作为前置条件：现有 Llama gate/bench 本来就不经过 HTTP Engine。

| 项目 | 第一版选择 | 证据或限制 |
|---|---|---|
| 模型 | Llama-3.1-8B-Instruct | 必须锁定实际 checkpoint revision 和文件摘要；不能只填模型名 |
| 硬件 | 单张 NVIDIA SM103，TP=1（用户更新） | 保留实测设备和依赖环境身份 |
| 精度 | 当前 B=1 路径的 BF16 权重与计算 | 不从 serving plan 中默认开启的 FP8 字段推断此路径使用 FP8 |
| 请求 | 一次一个请求，greedy | 不新增并发调度、采样策略或 speculative decoding |
| 性能验证点 | PP/TG 的 4096、8192 token 上下文；TG 64 步、5 次重复 | 对应现有 `llama/bench.py`，不等于已经验证整个长度区间 |
| 正确性 | 现有 Llama gate 的 128 步 teacher forcing、probe、batch/prefix 回归与负对照 | 阈值和参考语义保持不变；另验证新路径确实被执行 |
| KV 容量 | 调用方显式给定，与原协议逐点一致 | bench 是上下文加 decode 步数加 4；gate 有自己的加 8 规则 |
| 非目标能力 | 多请求 serving、分页 KV、FP8 decode、新融合、跨请求 graph 复用 | 留给独立任务，不混入第一次结构迁移 |

历史依据是 [graph qualification (archived)](ARCHIVE.md)
和 [guard-clean landing (archived)](ARCHIVE.md)。
它们是来源记录，不是当前提交的基线。
[scoreboard (archived)](ARCHIVE.md)还注明曾使用第三方权重镜像，
未独立建立与官方 shards 的等价性；新任务必须如实绑定实际权重，不能改名继承结论。

## 2. 当前调用链与真正需要迁出的部分

```text
llama/gate.py 或 llama/bench.py
  -> qwen3/loader.py: load_qwen3（实际上读取 HF safetensors）
  -> llama/model.py: Llama
       -> forward_fast
            -> forward_fast_eager        prefill / 前缀追加
            -> _forward_fast_graph       单 token decode
                 -> GraphDecoder.capture / step_logits
                      -> Llama.forward_static
```

Llama 在这里没有调用 `GraphDecoder.prefill`，也没有调用 `BatchedGraphDecoder`。
因此，无需把 1356 行 Qwen graph 文件整体搬入公共层。真正共享的是固定缓冲区的
单请求 capture/replay 机制；prefill 策略、batched graph 和 Qwen 的环境选择留在
各自路径。

| 现有位置 | 设计决定 |
|---|---|
| `qwen3/loader.py` | 先显式保留依赖；作为独立基础设施改动，迁出通用 snapshot 读取。新目标必须传入已锁定路径，不使用“缓存中排序最后的 snapshot”作为发布身份 |
| `qwen3/graph_decode.py` | 只抽取被 Qwen/Llama 共同使用的 B=1 capture/replay 机制，候选位置为 `enginetailor/backends/decode_graph.py`；不让它负责模型选择、prefill 或逻辑长度 |
| `llama/model.py` 的候选计算 | 迁入目标自己的 forward；保留现有受保护参考函数、构造函数和类绑定 |
| `enginetailor/kv_cache.py` | 首轮复用原 `KVCache`，不修改参考缓存语义。目标请求状态持有它并管理图的生命周期 |
| `rope.py`、`dg_swiglu.py` | 复用计算实现，单独梳理环境开关、全局可变状态和目标私有预处理；不能因函数位于公共目录就认定它已无状态 |
| `serve_openai.py`、`runtime/host.py` | 首轮不拆；在 serving 目标迁移时处理构造与协议的依赖方向 |

通用 checkpoint I/O 的候选位置为 `enginetailor/checkpoint.py`：只负责读取显式目录的
config/safetensors，维持旧 reader 的 dtype 与 tied-embedding 行为。模型名称到
目录的兼容查找留在旧入口；身份校验、Llama 配置约束与权重打包属于目标
`weights.py`。它不是新的下载器或 checkpoint registry。

公共 capture/replay Module 只有在 Qwen 与 Llama 两个实际消费者通过同一组地址、
捕获、输出生命周期测试后才成立。迁移期间可保留旧导入路径的薄兼容入口，必须
记录其调用者和删除条件，不保留两份 capture 实现。

## 3. 目标目录：六个职责足够

下面的布局已实现。`sm103_bf16_b1` 是源码路径名，不是新注册的
`target_id`；真正身份沿用任务/目标合同。

```text
enginetailor/models/llama/
  model.py                      现有参考与兼容候选入口
  gate.py、gate_hf.py、bench.py  现有验证与测量入口
  sm103_bf16_b1/
    weights.py                  校验配置、建立只读权重布局
    forward.py                  prefill/extend 与固定缓冲区 decode
    engine.py                   实例准备、请求状态、图生命周期
    generate.py                 greedy、EOS、输出数量、pending token
    run.py                      CLI 参数、tokenizer、格式化输出
    README.md                   支持范围、依赖、合同及证据链接
```

首轮不额外创建 `cache.py`、`config.py`、`registry.py` 或通用基类。
`engine.py` 直接使用已有 KVCache 和公共单请求 graph 机制。只有职责增长到需要
独立维护时再拆文件；不能把每段计算变成一个转发 helper。

参考 `model.py` 和目标候选同时存在是验证需要。其他历史候选是否保留，由 rollback
和条件选择证据决定；不能把所有旧分支完整复制到新目录。

## 4. 实例、请求和计算之间的接口

以下展示职责级接口。具体已实现签名见目标 README；它不是要求其他模型照搬的统一协议。

```python
engine = LlamaB1.load(pinned_snapshot, resolved_target)
state = engine.new_request(capacity)
logits = engine.prefill(prompt_ids, state)       # 空缓存；返回最后位置 [1, vocab]
logits = engine.extend(suffix_ids, state)        # 已有前缀；保留 prefix 回归语义
logits = engine.decode(token, state)            # 写入一个 token；返回 [1, vocab]
state.close()
```

`resolved_target` 是既有目标合同/plan 经校验后的内部绑定结果，不是另一个可自由
组合的配置系统。只包含本实现真正使用的选择；无法支持的选择在准备阶段报错。
第一版的 `LlamaB1` 不是 `BaseEngine` 的子类。

| 对象/函数 | 拥有什么 | 不拥有什么 |
|---|---|---|
| Engine | 固定模型维度、权重引用、已解析实现选择、目标身份 | 请求 token、逻辑长度、全局候选开关 |
| RequestState | 一个 KVCache、该缓存对应的 graph、失效标志与关闭状态 | 另一份独立增长的长度计数、其他请求的缓存 |
| Forward | 有序执行 GEMM、norm、RoPE、attention、MLP 和缓存写入 | 读取环境变量、决定 EOS、修改生成循环 |
| Generate | pending token、输出列表、EOS/长度终止 | 自行写 KV 或替 graph 增加位置 |
| Run | tokenizer、参数校验、结果展示 | 第二套 forward、计时协议或 oracle |

权重和实现准备完成后，只允许一个活跃请求调用该 Engine。这样可以安全拥有实例
scratch；第二个请求必须等待前一个关闭或使用另一实例。不同实例不能共享可写
scratch、input/index tensor 或候选开关。首轮不实现任务队列。

## 5. 权重准备不能破坏参考

现有 `Llama.__init__` 用 `weights.pop` 拼接 QKV 和 gate/up，并把剩余字典保存在
`self.w`。因此，“把同一个字典分别传给旧模型和新模型”会丢失键。

设计要求：

1. Snapshot 层拥有原始键映射；交给会消费字典的旧构造函数前复制映射。
   只读 tensor 可以共享，映射副本不代表底层 tensor 可以原地改写。
2. 候选自己的 prepared weights 明确记录 QKV 和 gate/up 的拼接顺序、dtype、
   shape 与引用寿命；转换后的存储由候选持有，不能改写参考使用的 tensor。
3. 独立构造的新候选必须与旧构造结果逐项对照。形状一致不足以证明布局正确。
4. 参考继续从 packed weights 的 row views 做分别的 Q/K/V GEMM。
   不为了“统一写法”把参考也改成一个宽 GEMM；矩阵宽度可能改变 BF16 累加。

构造函数本身在 guard 中受保护。迁移过渡可从旧模型取得只读的 prepared-view，
让旧 gate 接到新候选；但最终独立目标不得通过实例化整个旧 `Llama` 来取得运行能力。
独立 snapshot→prepared weights 路径验证完成，才算完成这个目标的提取。
完成态的候选运行闭包也不能 import `enginetailor.models.llama.model` 来借用 helper。
Llama3 RoPE 等必要纯函数可在目标中保持等价实现并逐项比对；只有确有两个消费者
需要共享时才单独审核纯函数 Module。参考侧原绑定保持不动。

## 6. 请求状态：一个长度、明确提交、可见失效

逻辑长度唯一权威为 `state.cache.len`，记作 C，表示各层都已经写好的 token 数。
公共 graph 的 device `idx` 只是本次调用输入，不保存另一份业务长度。

| 操作 | 前置条件 | 成功后的变化 |
|---|---|---|
| `new_request(capacity)` | 容量合法，无活跃请求冲突 | C=0，无 graph |
| `prefill(ids)` | C=0，ids 非空且能放入缓存 | 各层写入 T 个 token，C=T |
| `extend(ids)` | 已有前缀，C+T 不超过容量 | 先丢弃当前请求 graph，再追加；C+=T |
| 首次 `decode(token)` | C>0 且 C<capacity | 补齐有限尾部、准备 graph、执行一次 replay；C+=1 |
| 后续 `decode(token)` | graph 与当前权重、缓存、布局和实例一致 | 更新 input/idx，执行一次 replay；C+=1 |
| `close()` | 可以重复调用 | 等待本请求必要的在途工作结束，释放图和缓存引用；禁止继续执行 |
| CUDA 错误/部分写入 | 任意执行阶段 | 标记请求失效，禁止当作完整前缀继续使用 |

这里的“成功”包括既定 stream 的执行顺序。每步不额外增加 host synchronize；
异步错误在同步点暴露后必须使请求失效。首版限定一条调用 stream，不支持并发
修改、跨 stream 随意消费结果或失败后接着写同一缓存。

从旧接口迁移时，`decoder.cur_len` 可暂时存在于兼容适配中，但每次调用必须与
`cache.len` 检查一致。目标完成态消除这个重复业务状态。

### 固定地址与容量

- Graph 的 K/V、input、idx、输出 tensor 和 scratch 在它存活期间保持地址稳定。
  验证 shape、device、dtype、stride 和存储身份；不只验证 shape。
- `torch.empty` 生成的未使用 KV 尾部必须在捕获前填成有限值。静态 attention
  读取完整缓冲区，逻辑 mask 不能替代这一处理。
- 现有 warmup 在 `capacity-1` 写 scratch。只有该位置在未提交区域内才合法；
  写入/捕获前检查剩余容量。warmup 和 capture 都不能推进 C。
- 保留当前协议的容量 slack。静态 attention 的物理容量影响工作量，不能把
  所有请求改成一个更大的 bucket 后仍称为完全相同的 benchmark。
- 更换权重、缓存 tensor、布局、容量、绑定实现或请求状态后，旧 graph 失效。
  首版跨请求不复用；只把 C 置零并不足以证明 graph 可以复用。

### Logits 与生成循环

`decode` 返回 graph 的借用输出，下一次 replay 可能覆盖它。调用方应立即取 argmax；
需要保留历史 logits 时显式复制。首版不默认 clone 每步输出，以免改变性能。

prefill 后得到第一个待输出 token `pending`，此时它尚未进入 KV。输出它后，如还
需要下一个 token，才调用 `decode(pending)`：这一步把 pending 写入位置 C，并给出
下一个预测。输出 G 个 token 通常只需要 G-1 次此类 decode；不能把展示的输出数
当作 cache 的增加量。EOS 与达到输出上限时可直接结束，未消费的 pending 不写缓存。

`max_new_tokens=0` 返回空输出且不启动生成；负数、空 prompt、非法 token 和容量
不足在执行前报错。首版不承诺恢复被取消或出错的请求。

## 7. 选择一次，计算路径写明

B=1 的 `forward_static` 使用 BF16 GEMM，与 serving 的 batched FP8 路径不同。
`LlamaModelPlan.decode_gemm_fp8=True` 不能自动转化为本目标的实现选择。

准备阶段必须解析并记录：norm 实现、prefill RoPE、gate/up→SwiGLU 的已验证形状
规则、lm_head 是否只算最后一行、decode graph 的选择。只保留本目标实际调用的
函数和参数，不把整个实验菜单带入 forward。

已有 `dg_swiglu` 的 per-model 状态和全局 `_llama_runtime_on`、RoPE 的全局开关
还需要拆清楚。目标绑定不能只是把环境变量读一次，然后继续调用读取可变全局开关
的 helper。过渡期必须显式标注这种依赖；完成态把选中实现和 scratch 交给实例，
修改进程环境或构造另一实例不能改变已准备的路径。

库不可用时：若合同已经选择它，加载失败并说明依赖；若合同明确注册了条件回退，
才按该规则执行并记录选择。不能把缺库后的慢路径当作同一份已验证引擎。


`forward.py` 的主干保持以下顺序，循环中直接可见计算与状态写入：

| 阶段 | Prefill / extend | 单 token decode |
|---|---|---|
| 输入 | token embedding，位置为 C..C+T-1 | token embedding，device idx=C |
| Attention 前处理 | 已绑定 norm → packed QKV GEMM → reshape → Llama3-scaled RoPE | 相同投影顺序；保留现有静态路径的 RoPE 精度与运算顺序 |
| KV 写入 | 逐层写入 [C:C+T]，attention 读取有效前缀 | 逐层在固定缓冲区 idx 处写入，不更换存储 |
| Attention | 空前缀走 causal SDPA；追加前缀保留正确的全局位置 mask | 完整物理容量上的固定形状 SDPA，mask 使用 device idx |
| Attention 输出 | output GEMM + residual | 同序 |
| MLP | norm → gate/up 与 SwiGLU → down GEMM + residual；仅使用已验证的形状选择规则 | 保留现有 BF16 gate/up GEMM、SwiGLU、down GEMM 顺序 |
| 输出 | final norm → 最后位置 lm_head | final norm → lm_head |
| 提交 | 全部层完成后 C 增加 T | 调用边界在本次 replay 提交后 C 增加 1 |

Llama 没有 Q/K norm。迁移不能借用 Qwen forward 后靠多个开关跳过差异，也不能
把 Llama3-scaled RoPE 换成只接收一个 theta 的通用 RoPE。两条路径保留现有数值
顺序；融合、改 dtype 或改 mask 都属于后续独立优化假设。

## 8. 接入现有 gate，而不更改裁判

- 保留 `Llama.forward`、`forward_batched`、`__init__`、参考 helper 和类绑定。
  特别保留 `forward_prefill = forward_fast`，不能因为拆文件顺手改变 alias。
- 在允许修改的候选方法内部接入新目标，保持现有 `forward_fast(ids, cache,
  key_shift=0)` 可被 gate/bench 调用。旧 cache 的前缀拷贝语义必须可适配。
- 新目标内部返回最后位置 `[1,vocab]`，与当前默认 candidate 的消费约定一致。
  若旧入口要求其他模式，在兼容层显式保留，不让新 API 假装支持。
- 负对照 `key_shift!=0` 当前刻意走 eager；必须在新候选的对应路径继续生效。
  不能把正常路径接到新实现、把负对照交回旧实现，然后声称新实现通过了敏感性检查。
- 原 gate 的负对照未覆盖全部 graph 失效模式。独立资格检查还要验证错误位置写入、
  错误 mask、过期缓存引用能被新的路径测试或额外负对照发现；不修改原 gate 的阈值。
- 增加“路径到达”证据：检查实际实例类型/绑定、候选 forward 与 graph replay 的
  调用记录，确认 gate、benchmark 和独立 CLI 都进入拟发布的相同计算实现。
  仅看到 GATE PASS，不能排除测到的仍然是旧模型。

### 旧 cache 接口如何接入

公开的 standalone API 限定一个活跃请求，需要 `close()`；旧 gate/bench 没有这个
调用约定，并且会保存多个 cache 交替调用。兼容层不能直接为每个旧 cache 调用
公开的 `new_request()`，否则未改动的 batch/prefix 检查就会失败。

兼容层采用不同的所有权约定，计算实现仍然相同：

- 旧调用方拥有 KVCache；适配器借用缓存，按 `cache.len` 读取当前前缀。
  已拷贝好的前缀直接采用，不再次 prefill，也不清零有效区。
- 单请求兼容分派保持旧规则：`key_shift!=0` 进入新 eager 负对照；C=0 走
  prefill；C>0、T=1 且 graph 已选中时走 decode；其余走 eager extend。不能
  因方法改名把旧单 token graph 调用悄悄换成另一种 eager 计算。
- 每个 cache 保留自己的 graph 状态。可附加私有 holder，其反向 cache 引用为
  weak reference；Engine 不持有不断增长的强引用 cache 列表。
- 多个 cache 可以存活，但共用 Engine 的调用必须串行；每次进入检查模型/布局/容量
  身份。不因切换 cache 就错误复用上一个请求的图。
- 旧调用方丢弃 cache 后，其 holder 和 graph 也应可回收，不要求它调用新 API 的
  `close()`。遵守既定 stream 生命周期，不提前复用仍被在途工作访问的存储。
- `forward_fast_batched` 的顺序 eager fallback 同样调用新目标的 eager forward，
  每行使用自己的 cache；不需要新增 batched graph，但不能把整个 batch 回归留在
  旧候选上然后声称新候选得到覆盖。
- 新目标实现不反向 import 兼容层。兼容入口只是旧验证代码的接入点，最终独立
  runtime closure 不携带它。

CPU 契约检查覆盖两个 cache 交替推进、已拷贝前缀接入、丢弃 cache 后可回收、
图与缓存身份不匹配，以及 batch 每行确实到达新 eager forward；GPU 检查覆盖
实际地址稳定、图重放、旧 gate 和独立入口的输出一致性。

独立 CLI 的 tokenization/EOS 行为单独测试。通过旧候选入口完成数学验证之后，
还必须从独立加载入口执行相同输入，才能证明新入口没有绕开准备与状态逻辑。

## 9. 两个性能口径必须分开

现有 `llama/bench.py::bench_tg` 在每次重复中新建 cache，prefill 后开始计时，
首个 decode 在计时区间内懒捕获 graph。前面 warmup 用的是另一个 cache，因此
**当前 TG 指标包含摊销后的首次捕获开销**。

| 口径 | 怎样使用 | 禁止的混淆 |
|---|---|---|
| 现有 PP/TG | 保持计时边界、cache 生命周期、容量、decode 数与输出同步不变；作为迁移前后直接比较 | 把捕获移出计时，再把结果写到同一列 |
| 已预热 replay | 独立协议预热捕获后计时，单列报告初始化、捕获和稳态成本 | 拿它替换原 TG 或与历史 eager 表直接拼成一次 paired gain |

第一轮先证明结构迁移没有改口径。新 CLI 可以提供显式 prepare，但不能偷偷改变
旧 benchmark 的执行时序。历史 task-local paired 脚本及全部原始证据并未随公开
RESULT 一起交付，不能假设复制一条历史路径就能复现。

性能接受标准在新任务 dispatch 前，通过同会话 A/A 校准后预注册，并保存每次
repeat 与 A/B 顺序；不能测完再放宽。结构维护的审核结果不伪装成性能 WIN。
若走只接受正收益的 campaign 合同，必须满足该合同；否则按明确授权的结构维护
流程审核，仍需目标正确性和性能回归证据。

## 10. 分四个可审查的改动完成

| 改动 | 范围 | 完成证据 |
|---|---|---|
| A：共享机制与可信接入 | 通用 loader 所有权、B=1 graph 机制、旧入口兼容；受保护路径由基础设施变更审核 | Qwen/Llama 双消费者测试；guard 注册与 export 清单正确；不改 oracle 数学 |
| B：目标候选与请求状态 | 目标 forward、实例绑定、请求长度/graph 生命周期；旧 gate 候选方法接入 | oracle guard、原 gate、负对照、实际路径到达、prefix/batch 兼容以及配对测量 |
| C：独立入口与闭包 | snapshot→weights→engine→generate→CLI，不依靠旧 Llama 实例构造 | 独立入口通过同输入比较；运行闭包排除 `enginetailor.models.llama.model`、`enginetailor.models.qwen3.*`、兼容适配器、HTTP 和控制平面；原始权重不被候选污染 |
| D：资格与清理 | 明确默认/rollback，更新源清单、base 排除和目标导出支持 | 精确提交的独立资格记录；所有保留调用者可用；历史代码先归档再删除 |

A/B 可以分多次小提交，但不能把受保护 loader、KVCache、run/gate/bench 或 guard
修改混进普通 candidate TASK。新的目标子目录也要在可信基础设施阶段审查保护规则，
不能利用旧模型路径正则不匹配嵌套目录的缺口绕过裁判。

运行闭包与资格检查闭包分开审计：后者必须能加载独立参考，前者不携带旧模型和
验证入口。用阻断导入的 clean-process 测试和文件/动态资源清单共同验证；源码中
没有显式 import 不足以排除动态依赖。

当前 exporter 的 `llama` profile 包含共享 serving 路径。C 完成不能自动宣称 D 的
最小 CLI 导出已存在：需要独立、精确的 source profile 和 qualification，保留现有
serving artifact 的 ABI/schema 兼容。本轮设计不生成可被误派发的 TASK。

## 11. 实施前必须补齐的事实

- 实际 checkpoint revision、文件摘要，以及模型来源说明。
- 当前 dispatch-base 提交、目标环境快照和选中 kernel 的真实版本/形状规则。
- 同协议当前基线与 A/A 噪声；预注册回归准则、预算及适用的维护/优化审核路径。
- 合法 campaign/target 身份、OPEN cell 与 ELIGIBLE item；历史 bring-up TASK 的
  PROPOSED/BLOCKED 状态和旧模块名不能直接复用为 dispatch 合同。

以上是执行输入，不能从文件夹命名推导。本设计已确定模块和状态契约；缺少这些
实测/身份事实时可以继续做源码审查与 CPU 契约设计，但不启动 GPU 优化或声称验收。
