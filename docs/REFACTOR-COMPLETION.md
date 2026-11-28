# EngineTailor 模型组织重构：交付记录

本次约定的代码重构已覆盖现有模型和外部适配器。设计参考 ENGINETAILOR
`glm52-min@fd2df81e1173ae18e95bd7b63b74a9f4b8091802`：让一个具体目标的执行路径、
权重准备和状态生命周期可以直接阅读，共享验证与工具，不增加统一模型基类。

用户明确将交付范围限定为代码重构，不要求下载权重或逐模型运行 GPU 验证。
因此本文记录代码组织和 CPU/静态检查，不提供新性能、精度或部署资格声明。

## 各模型的最终入口

| 家族 / 适配器 | 交付的职责划分 | 保留的依赖和范围 |
|---|---|---|
| Llama | `sm103_bf16_b1` 中的权重、显式 forward、engine 和生成；旧入口桥接 | 独立 BF16 B=1 子集；原 serving 路径保留 |
| Qwen3 | 同样的独立 BF16 B=1 子集和明确的 legacy 选择原因 | FP8、其他 GEMM/attention 等历史路径保留 |
| Qwen3.5 dense | cache、prefill、decode 分离 | 构造和冻结参考 helper 仍共享 |
| Qwen3.5 MoE | `state_moe.py` 管理权重容器、KV、conv/recurrent state | 同一个冻结 model 通过 reference 标志选择计算；不复制第二份算法 |
| Pi05 | 候选 vision/prefix/action 调度和回退集中在 runtime | 保留 network、Gemma 和冻结计算阶段 |
| Oasis | 候选 denoiser 与 graph 资源独立 | 噪声、DDIM、完整 rollout 和解码留在参考模块 |
| WallOSS | contracts、可逆替换、flow 与公共 dispatch 分离 | 仍依赖外部 Wall-X/vendor |
| MLX | contracts、snapshot、variant 声明、session 状态分离 | runner 保留候选安装/卸载和测量协议；使用上游 MLX-LM |
| SGLang TP2 | 明确 contract、gate/bench 与 provider plugin 的分工 | 保留历史 SM100 TP2 目标，与原生 MoE 分开 |

直接导航见 [模型源码地图](../enginetailor/models/README.md)。
MLX、MoE 和外部适配器的具体入口分别见
[MLX](../enginetailor/models/mlx/README.md)、[Qwen3.5](../enginetailor/models/qwen35/README.md)、
[SGLang TP2](../enginetailor/models/qwen35/SGLANG-TP2.md)。

## 共享代码与兼容性

原来由 Qwen 包承载、Llama 也依赖的 checkpoint I/O 和 B=1 graph 机制已归入共享
模块；两个独立 LLM 子集共用相同的 request/generation 语义。旧公共导入保留，
原 gate、benchmark、loader 和历史 artifact schema 的含义不变。

本轮迁出的 MLX 测量依赖和 MoE 状态纳入 protected infrastructure，避免普通
候选任务通过修改参考依赖自我通过。源码清单同步更新；现有 Qwen/Llama exporter
闭包继续有效，不为 MLX、动作模型或外部适配器虚构新的 qualified export profile。

Pi05、Oasis 和 hybrid 模型保留共用冻结 helper 是本次交付的明确边界。进一步
改成完全独立的模型实现需要新的 bring-up 和数值对齐，不属于待补的文件搬移。
当前接口没有因此增加一套重复算法或模型层级。

## 验证与证据

从最初 release-preparation 基线 `8f99aac` 到本次结果，10 个受保护模块的
54 个参考入口及其可达本地 helper 的 AST 全部保持一致。该检查不等于完整
oracle guard：受控的基础设施迁移和导入位置变化另行审查并记录。

最终汇总检查为 **25 passed、101 subtests passed**，另有 MLX 原有的 58 项
CPU 检查通过；源码投影精确匹配 **533 个文件**。MLX 的 69 个原顶层
函数/类及 MoE 模型、权重、状态类均按基线核对，AST 保持一致。

本轮仅运行受影响的 CPU/fake 检查、源码布局和发布检查，核对迁出类/函数、
入口别名、状态生命周期和源码投影。逐轮的详细结果保存在任务 RESULT 与
`runs/enginetailor-*-isolation/`、`runs/enginetailor-final-runtime-organization/`。
没有下载权重、启动 GPU 任务、测量性能或生成部署 qualification receipt。

## 分支和交付范围

全部运行时代码连续汇总在 `task/enginetailor-final-runtime-organization`，
包括 Llama、dense/VAE、action/rollout 和最终 MLX/MoE/adapter 四批改动。
此前任务与本次证据归档保留，可逐批审阅。2026-09-19，用户明确授权将已完成的
代码维护改动合并到 main，并更新 README。本次合并不标记 qualified target，
不改变归档中的 NOT_RUN 状态，也不更新已发布 base/target 引用。

代码组织工作至此结束。以后要宣称某个目标的精度或性能，按该目标原有门禁
单独验证；无需为了本次重构继续下载模型或反复运行全仓测试。

## 交付闭包收敛：MLX 参考生成（2026-10-03）

M4 的真实问题 gate 原先为了调用 `reference_answer`，经 `local_qa` 导入整套
`local_experiment`。参考生成现在由
`enginetailor/models/qwen3/reference_generation.py` 唯一持有；其函数 AST 与迁移前
一致。研究命令仍导入同一函数，gate 直接使用该模块。新模块加入 whole-file
保护，普通候选不能修改参考的缓存、生成或停止规则。

M4 target 声明以这个小模块替换 `local_qa.py` 和 `local_experiment.py`。
研究工具和历史证据继续由 main 持有。这个声明没有重新发布现有 target，
也没有改变 M4、M1 Pro/W8 或 SM103 的硬件资格；新的精确 target 提交仍需
按交付流程重新验证。与 profiler/未锁定依赖清单的排除相互独立。
