# 动作模型与 rollout 的运行时重构

本轮延续用户明确的**代码重构**范围：不下载模型、不启动 GPU 工作负载，不以
真模型质量或性能复测作为交付前提。基线是
`9cab5890118807be6d3e7b5126c6dfe01cd60b99`。本轮没有产生性能提升或部署资格声明。

## 已完成的职责拆分

| 模型 | 参考与旧入口 | 新执行位置 | 边界 |
|---|---|---|---|
| Pi05 | `pi05/model.py` | `pi05/runtime.py` | 候选 vision/prefix/action 调度与 compile/graph/eager 回退；仍复用 network、Gemma 和冻结计算阶段 |
| Oasis | `oasis/model.py` | `oasis/runtime.py`、`oasis/graphs.py` | 独立候选去噪器、shadow/context/glue 与 capture 资源；完整噪声/DDIM rollout 留在参考模块 |
| WallOSS | `walloss/model.py` 和 `walloss/runtime.py` | `walloss/contracts.py`、`walloss/swiglu.py`、`walloss/flow.py` | 输出/形状契约、可逆 native 替换、prepare→execute→finalize；runtime 保留唯一注册表与统计状态 |

三者不使用 dense LLM 的 token/request API，也没有新增统一模型基类。
各自的说明：
[Pi05](../enginetailor/models/pi05/README.md)、
[Oasis](../enginetailor/models/oasis/README.md)、
[WallOSS](../enginetailor/models/walloss/README.md)。

## Pi05

原 `forward_candidate` 及候选专用 helper 的真实执行体只保存在 runtime 中。
旧方法保持签名，通过实时模型模块上下文转入新位置，因此原 torch/os/helper
绑定和插桩继续生效。构造、参考 `forward`、参考计算阶段及 KVBuffer 留在原位。

保留 inference/no-grad 上下文、传入 noise 时不重复采样、break-stage 负对照、
临时量化和 custom-op 的 finally 恢复、strict 失败，以及 compile→graph→eager
顺序。既有 `compile.py` 和 `graph.py` 的缓存与资源管理没有迁移。

这是候选运行职责分离，不是摆脱 network/Gemma 的 standalone 导出。

## Oasis

`OasisDenoiserRuntime` 可用一个已经加载的 upstream DiT 独立构造。旧
`OasisRollout` 继承同一份候选方法，保留原构造函数和全部参考方法。
`_CapturedDenoiser` 位于 graphs 模块，旧 model 路径保留兼容导出。

context capture 的一次导入也转向 graphs，避免候选闭包反向拉入 oracle。
rotary/context/glue 必须在 pristine 状态构造，再安装 shadow；卸载逆序恢复。
按 variant/negative-control 保留表、context 和 graph，确保捕获指针的 keepalive。
这些原有顺序没有因拆分而调整。

完整 rollout、噪声、DDIM 更新、输出解码仍在参考模块。候选去噪器的独立并不
代表已实现完整的 standalone rollout，也不改变对 upstream open-oasis 的依赖。

## WallOSS

`runtime.py` 现在是公开入口和唯一注册表/统计状态的所有者。真正执行体分别在
flow 和 swiglu 中，通过原函数对象重导出，保留 callable identity 和源码可见性。
helper 在调用时解析原 runtime 路径，保留既有 helper override。

`LAST_CONTEXT_STATS` 仍在原访问位置更新。cold/warm candidate executor、accepted
executor 的隔离、native swap 安装、逆序恢复、dispatch count 与异常路径保持原样。
Wall-X 输入准备、动作执行、最终反归一化及负对照的少一次更新也保持原语义。

本轮没有删除历史 variant 或重新判断其 VERDICT；外部 Wall-X/vendor 依赖仍需
目标环境提供，不能把目录拆分当作这些资产已经可用。

## 检查与后续

受影响的 CPU/fake 检查为 25 passed、1 skipped；另外 10 项发布/模块布局
检查通过，源码投影精确匹配 527 文件清单。跳过项依赖公开仓库未附带的
vendor；这不是通过真实 CUDA/native-GQA 验证。检查覆盖旧入口、状态与 hook、
回退/异常恢复、capture keepalive，以及 27 个冻结 reference/helper AST。
迁出的候选 body 与捕获类也按不可变基线核对。AST 摘要忽略 Python 版本新增的
空 type-parameter 字段，不依赖 CI 中的完整 Git 历史。

原 gate、benchmark 和 loader 文件保持原样。没有测量模型精度、CUDA capture
正确性或性能，没有发布 qualified receipt 或 target ref。原有 exporter 未提供
这三类完整模型 profile，本轮不会虚构新支持；源码清单记录了新依赖。

至此，Llama/Qwen3 的独立 B=1 子集、Qwen3.5 dense 的阶段/缓存拆分，
以及本轮三个家族都有明确阅读入口。各自隔离程度不同。MLX 与外部
provider 的内部组织、Qwen3.5 MoE，以及完整目标闭包/真实资格验证仍是后续工作。
