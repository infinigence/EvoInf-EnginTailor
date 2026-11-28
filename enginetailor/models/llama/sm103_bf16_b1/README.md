# Llama 单请求 BF16 目标

状态：结构迁移候选，尚未通过 SM103 独立 gate 和性能资格验证。

目标是单张 SM103（sm_103）、Llama-3.1、BF16、batch 1、greedy。
`weights.py` 负责独立权重准备；`forward.py` 展示 prefill/extend 与固定缓冲区
单 token decode；`engine.py` 绑定实现并拥有请求生命周期；`generate.py` 明确
pending token；`run.py` 只负责已锁定 snapshot 和 tokenizer 的入口。

```bash
python -m enginetailor.models.llama.sm103_bf16_b1.run \
  --snapshot /absolute/local/snapshot \
  --sha256-manifest /absolute/checkpoint-sha256.json \
  --prompt 'Explain attention briefly.' --max-new-tokens 64
```

manifest 是 `{"relative/file": "sha256"}`，必须覆盖 config、所有 safetensors
和本地 tokenizer/generation 配置、chat template。支持 Hugging Face snapshot
指向 blob 存储的符号链接，摘要校验其实际内容。入口不搜索缓存、不下载模型、不运行远程代码。
所有 CUDA 执行仍须服从所在主机的 `gpu-run` 租约规则。

默认部署绑定需要 FlashInfer norm/RoPE 和预先安装的 patched DeepGEMM 扩展。
缺少选择的实现会失败；不会把静默慢路径标成相同目标。
`--unfused-prefill` 显式选择无 fused RoPE/SwiGLU 的 rollback，仍使用
FlashInfer norm 和 CUDA graph。source SwiGLU 保留 T>=2048 的条件、256-row
packing、逐 T probe 和已记录的 shape 不支持回退；scratch 和 probe 结果归实例所有。
扩展内部构建/JIT 依赖仍属于需记录版本的外部依赖；本入口不自动构建扩展。

Python API 的 `Binding()` 为 CPU 契约测试提供 eager/torch norm 路径，不能据此
声称 SM103 验收。PreparedWeights 不消费或原地改写输入映射；tensor 存储按只读合同
共享（PyTorch 本身不能强制只读），调用者不可修改。每个实例最多一个公开活跃
request；兼容入口可借用多个旧 cache，但调用必须串行。只支持创建 request 时的
CUDA stream，cache.len 是唯一已提交长度。图输出被借用，下次 replay 会覆盖。
发生部分执行异常后 request 永久失效；close 同步并释放持有引用。清理失败会保留
缓存、图和活跃请求归属，允许重试 close；不会掩盖原执行异常。Graph 不跨请求
重用，extend 会销毁旧图。旧 gate/bench 的首次 decode 捕获时机不改变。

输出 G 个 token 通常只消费 G-1 个生成 token；最后的 pending token 没有进入 KV。
EOS 立即停止，max_new_tokens=0 不建立请求。CUDA 输入的值范围由生成入口一次检查；
直接传入设备 token 的低层接口依赖 embedding 的设备边界检查，避免每步额外同步。

请求生命周期和 greedy 生成现在与 Qwen3 共同复用 `enginetailor.sequence`；旧的
`generate.py` 和 `RequestState` 导入名仍可使用。snapshot 摘要校验复用
`enginetailor.checkpoint.verify_snapshot`。这些共享部分不包含模型计算或 backend 选择。
