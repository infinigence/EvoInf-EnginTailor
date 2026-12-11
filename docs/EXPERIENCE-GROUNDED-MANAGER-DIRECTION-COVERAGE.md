# EngineTailor Manager：经验驱动、保留自主性的方向探索与覆盖式终止

更新时间：2026-07-29  
性质：控制面与论文方法分析；未启动 manager、worker 或实验

实现状态（2026-08-13）：本文提出的 v1 控制面已落地到
`orchestrate/campaign/`。新 campaign 自动生成 recipe memory snapshot 与
`direction_manifest.json`；支持 manager/profile/source/composition 新方向、
结构化 worker direction outcome、coverage/frontier gate，以及
`replan_required` / `stopped_incomplete`。旧 campaign 缺少
`direction_policy_version` 时继续按 v0 读取，避免破坏在途任务。
`status --manager-json` 现在提供有界、只读的 manager obligations Interface；
它从 `CampaignState`、coverage、ecosystem 与 compact events 派生，不持久化
next-action 或候选排名。direction dependency graph 在注册/加载/保存时验证，
dispatch 与 manager view 复用同一门禁，未完成依赖不再依赖 prompt 自律。

## 结论

EngineTailor 不应在下面两个极端中二选一：

1. manager 完全自由，只尝试自己想到的少量方向，缺少经验覆盖和结束证明；
2. manager 只能顺序执行 recipes，退化成没有研究自主性的 checklist runner。

建议采用：

> **Experience-grounded autonomous direction search**：历史经验形成 manager
> 必须核算的先验集合；manager 可以根据当前 profile、源码结构、硬件特征和
> 候选组合自主生成新方向。所有历史相关方向和新发现方向最终都必须获得可审计
> disposition，coverage closure 才是任务完成标志。

经验的作用是：

- 提供 prior；
- 暴露已知机制和失败边界；
- 防止重复推导；
- 要求 manager 对“不采用”负责。

经验不应：

- 限制 manager 只能选择已有 recipe；
- 阻止新 kernel、组合优化或新执行边界；
- 把历史 STOP 当成永久禁令；
- 代替当前 target 的 profile 和判断。

## 1. 当前 EngineTailor 已有基础

现有 control plane 已经具备部分能力：

- campaign state 保存 `directions`；
- 方向支持 `todo / in_progress / done / parked / abandoned`；
- `parked` 需要 reopen trigger；
- `abandoned` 需要 mechanism 和 repository evidence；
- 每个 campaign TASK 必须绑定已注册的 `direction_id`；
- 每个 TASK 必须声明至少一个现有 `recipe_id`；
- RESULT 必须为已声明 recipes 返回
  `HELD / DID_NOT_HOLD / NOT_APPLICABLE`；
- worker result 还要经过 independent supervisor verify。

主要缺口是：

1. 没有 target-relevant direction inventory；
2. manager 可以只声明自己选择的 recipes，未声明的经验不可见；
3. recipe outcome 没有结构化 reason/mechanism/evidence；
4. memory hook 明确不负责 routing；
5. budget、max tasks 或连续 STOP 可以直接把 campaign 设为 `done`；
6. `done` 不要求所有方向 closed；
7. 没有 manager-generated direction 的正式来源类别和 coverage。

## 2. 双来源方向空间

方向空间应由两部分组成。

### 2.1 Experience-derived directions

来源包括：

- `recipes/` 中与 target preconditions 匹配的机制；
- runnable variant portfolio 中已有 candidate/reject；
- BACKLOG 中有明确 reopen trigger 的方向；
- EXPERIENCE/RESULT 中可迁移的 WIN/STOP；
- 同模型、同硬件或同 bottleneck 的历史任务。

这些方向是 manager 的责任清单。manager 不一定要实现，但必须：

- 采纳并实验；
- 或给出明确、不含糊、有证据的 disposition。

### 2.2 Manager-generated directions

manager 可以自主提出：

- 当前 profile 新暴露的 bottleneck；
- 历史 recipes 没覆盖的新 backend；
- 新的 kernel fusion；
- 新的 execution boundary；
- 多条经验的组合；
- 对历史 STOP 的新 repair；
- source audit 发现的同步、layout 或 ownership 问题；
- 当前硬件的新能力；
- measurement/harness 自身暴露的新研究方向。

manager-generated direction 不是二等候选。只要满足同一 target contract 和
evidence bar，它与 recipe-derived direction 使用同样的 dispatch、gate、
verify 和 memory writeback。

方向全集为：

\[
D_t = D_{\text{experience}} \cup D_{\text{manager},t}
\cup D_{\text{worker-discovery},t}
\]

worker 可以发现新方向，但不能自行扩展成下一任务；它把方向写回 RESULT，由
manager 注册、排序并决定是否 dispatch。

## 3. 为什么必须保留 Manager 自主性

### 3.1 经验永远落后于当前 target

recipe 是历史条件下的结论。新的：

- model topology；
- hardware generation；
- dtype；
- batch/sequence shape；
- backend version；
- accepted engine state；

都会改变它是否成立。

例如，RMSNorm/RoPE fusion 在 eager 和 graph-captured state 中的收益可能完全
不同。只按 recipe 顺序执行会忽略当前 state 对收益的影响。

### 3.2 最有价值的方向常由当前证据生成

Wall-OSS 的 native-GQA attention 方向并不是简单重复某一条 recipe，而是由
以下证据组合产生：

- R11 已将 host gap 压到较低水平；
- remaining GPU busy 约 `72.09 ms`；
- action attention 占 `12.166 ms`；
- trace-visible backend 仍是 SM80 FMHA；
- 2 KV heads 被实体扩为 16 heads；
- KV repeat 存在大规模逻辑写入。

这种方向需要 manager 综合 profile、源码和 hardware knowledge 后生成。

### 3.3 组合方向无法由单条经验表达

一个有效方向可能是：

```text
prepared-input boundary
+ native-GQA attention
+ existing action graph
```

它不是任意一条 recipe 的简单 replay。manager 必须有权：

- 合并多条经验；
- 改变实施顺序；
- 将一个大方向拆成 probe 和 integration；
- 在 WIN 后重新评估其他方向；
- 发现 interaction effect。

### 3.4 自主性是 EngineTailor 的研究价值之一

如果候选集、顺序和停止条件完全由人提前写死，manager 只是在执行 workflow。
EngineTailor 的 agent-native 价值应该包括：

- 自主形成 hypothesis；
- 自主选择信息增益更高的 probe；
- 自主识别错误历史假设；
- 自主生成新方向；
- 在确定性 gate 下承担选择责任。

## 4. Manager 自主性的边界

manager 可以自主决定：

1. 哪个 eligible direction 先做；
2. 是否先做 measurement-only probe；
3. 是否组合多个经验；
4. 是否拆分一个复杂方向；
5. 是否重新打开历史 reject；
6. 使用 library、vendor deepen 或 custom implementation；
7. 根据新 profile 创建方向；
8. 一个失败应 repair、park 还是 permanent skip；
9. 达到一个 WIN 后是否还有更高价值方向。

manager 不可以自主改变：

- frozen model/hardware/workload；
- benchmark primary metric；
- correctness oracle；
- acceptance bar；
- negative control；
- worker/supervisor ownership；
- raw evidence；
- direction coverage 计算；
- completion gate；
- 未经记录删除方向；
- 通过自然语言把 budget exhaustion 解释成 scientific completion。

可以概括为：

> manager 自主决定“研究什么、怎样研究”；deterministic control plane 决定
> “证据是否有效、方向是否闭合、任务是否真的完成”。

## 5. Direction Manifest

建议每个 campaign 生成：

```text
campaigns/<name>/direction_manifest.json
```

方向记录：

```json
{
  "id": "native-gqa-attention",
  "origin": "manager_profile_hypothesis",
  "sources": [
    "runs/walloss-r11/profile.json",
    "recipes/attention-native-gqa.md"
  ],
  "target": {
    "model": "wall-oss-0.5",
    "hardware": "sm100",
    "precision": "bf16",
    "workload": "b1-fixed-two-camera"
  },
  "evaluated_against_commit": "b03bb8b",
  "hypothesis": "consume 2-head KV directly and remove 2-to-16 materialization",
  "falsifier": "weighted assembly saves less than 4.1 ms or fails numerical gate",
  "headroom": {
    "metric": "e2e_action_chunk_ms",
    "ceiling_evidence": "attention busy 12.165514 ms",
    "required_gain_ms": 4.010623
  },
  "status": "eligible",
  "task_slugs": [],
  "reason_code": null,
  "reason": null,
  "evidence_paths": [],
  "reopen_trigger": null
}
```

### Origin categories

建议至少支持：

| origin | 含义 |
|---|---|
| `recipe` | 由 transferable recipe 导入 |
| `variant` | 由 runnable accepted/rejected variant 导入 |
| `backlog` | 历史 eligible/reopen item |
| `experience` | 由历史结果迁移 |
| `manager_profile_hypothesis` | manager 根据 profile 创建 |
| `manager_source_hypothesis` | manager 根据源码/contract 创建 |
| `manager_composition` | manager 组合多条机制 |
| `worker_discovery` | worker RESULT 提出，manager 接管 |
| `supervisor_anomaly` | independent verify 暴露新方向 |

origin 用于审计，不用于降低新方向的地位。

## 6. 两条队列，而不是一张固定 Checklist

manager 面对两个逻辑队列：

```text
coverage queue
  target-relevant historical directions

discovery queue
  manager/worker/profile newly generated directions
```

两者最终进入同一个 manifest 和 coverage gate，但用途不同：

- coverage queue 防止历史经验被静默忽略；
- discovery queue 保留 manager 的研究创造性。

manager 可以交错选择两个队列，而不必先机械跑完所有 recipes。

例如：

```text
1. 经验方向 A 的 preflight
2. profile 发现新方向 X
3. X 的 ceiling 远高于 A
4. manager 先 dispatch X
5. X WIN 后重新评估 A
6. A 可能被 X subsume，或因 residual 变化重新变得重要
```

只要 A 最终有 disposition，这符合 coverage 要求。

## 7. 新方向进入系统的最低要求

manager 自主创建的方向必须满足：

1. 与 target contract 一致；
2. hypothesis 可证伪；
3. 指向一个明确 bottleneck/mechanism；
4. 有 headroom citation 或 measurement plan；
5. 与已有方向有 distinctness/subsumption 说明；
6. 有明确的第一道 cheap filter；
7. 有明确 STOP 条件；
8. 不能要求修改 oracle/gate 来成立。

不应要求 manager 在创建方向前就证明它一定成功。自主研究的意义正是探索
不确定性；只要求不确定性是可测量、可终止的。

## 8. 方向选择：允许判断，不强制唯一排序公式

可以向 manager 提供 advisory score：

\[
priority(d)=
\frac{
  \min(\text{ceiling},\text{target gap})
  \times\text{precondition match}
  \times\text{transfer confidence}
  \times\text{information gain}
}{
  \text{cost}\times\text{risk}
}
\]

但不应让 control plane 根据公式自动决定方向，因为：

- ceiling 可能是粗上界；
- 高信息增益的失败可能比低风险小 WIN 更有价值；
- 两个方向可能有强 interaction；
- manager 可能发现公式没有编码的 source constraint。

manager 可以覆盖建议排序，但必须在 PLAN/event 中记录理由。这样保留自主性，
同时让选择可以事后审计。

## 9. 动态重资格化

方向 outcome 必须绑定：

```text
(target contract, accepted base commit, environment epoch)
```

一个历史 `DID_NOT_HOLD` 不是永久结论。

当出现以下变化时，manager 可以或必须重新检查：

- accepted engine state 改变；
- bottleneck share 改变；
- backend/library 更新；
- dtype 或 batch 改变；
- historical reopen trigger 被满足；
- 新方向删除了旧方向的阻碍；
- gate/precision contract由 owner 正式更新。

重新打开必须记录：

- prior disposition；
- changed precondition；
- new evidence；
- new base commit；
- 新的 falsifier。

这与 EngineTailor“reject 保留为 runnable hypothesis”的哲学一致。

## 10. 推荐状态机

```text
UNASSESSED
   |
   v
ELIGIBLE
   |
   +------> SKIP_NOT_APPLICABLE
   +------> SKIP_CEILING_BELOW_BAR
   +------> SKIP_CONTRACT_FORBIDDEN
   +------> SUBSUMED
   |
   v
QUEUED -> RUNNING
             |
             +--> TESTED_WIN
             +--> TESTED_STOP
             +--> TESTED_FAIL
             +--> PARKED
             +--> BLOCKED
```

可计入 direction closure：

- `TESTED_WIN`
- `TESTED_STOP`
- `TESTED_FAIL`
- `SKIP_NOT_APPLICABLE`
- `SKIP_CEILING_BELOW_BAR`
- `SKIP_CONTRACT_FORBIDDEN`
- `SUBSUMED`
- `DEFERRED_OUT_OF_SCOPE`，只有 objective 明确允许时

不能计入 closure：

- `UNASSESSED`
- `ELIGIBLE`
- `QUEUED`
- `RUNNING`
- `PARKED`
- `BLOCKED`

`PARKED` 表示存在 reopen trigger，说明研究前沿尚未闭合。

## 11. 不采纳理由的质量要求

| reason code | 必需证据 | terminal |
|---|---|---|
| `TARGET_MISMATCH` | model/hardware/dtype/shape 对比 | 是 |
| `PRECONDITION_FALSE` | recipe precondition 与当前状态 | 是 |
| `CEILING_BELOW_BAR` | profile 上界与 WIN bar | 是 |
| `CONTRACT_FORBIDDEN` | frozen task contract | 是 |
| `DUPLICATE` | 等价方向 id | 是 |
| `SUBSUMED` | 覆盖它的方向和机制 | 是 |
| `DEPENDENCY_UNAVAILABLE` | env probe + reopen trigger | 否 |
| `IMPLEMENTATION_BLOCKED` | failure evidence + reopen trigger | 否 |
| `BUDGET_EXHAUSTED` | budget receipt | campaign 可停止，但不是 direction scientific closure |
| `TOO_HARD` | 无机制 | 否 |

manager 的自主性体现在它可以做判断；责任体现在判断必须可证伪、可复查。

## 12. 防止自主探索无限扩张

如果 manager 可以不断生成新方向，coverage set 可能永远增长。因此需要
“开放探索”和“前沿闭合”两个阶段。

### 12.1 Exploration phase

- manager 可以基于新 evidence 随时添加方向；
- worker discoveries 回到 manager；
- 每次 accepted WIN 后重新计算 applicability；
- manifest 保持 append-only history。

### 12.2 Closure phase

进入 closure phase 后，新方向必须满足至少一个条件：

- 最新 profile 出现之前未覆盖的 dominant role；
- 某条 precondition 因新 WIN 翻转；
- independent verifier 暴露新问题；
- 新方向有高于当前 WIN bar 的定量 ceiling；
- 它是关闭某个 BLOCKED/PARKED 方向的必要 repair。

不能因为“还能想出一个点子”无限延长。

### 12.3 Frontier closure certificate

manager 提交一个 synthesis，但 completion 由 control plane检查：

```text
all target-relevant memory directions accounted
all registered manager/worker directions accounted
no active tasks
no unresolved/PARKED/BLOCKED directions
latest accepted-state profile has a disposition for every material bottleneck
one final synthesis pass added no eligible evidence-backed direction
manifest snapshot/hash current
```

这里“material bottleneck”的阈值应由 TASK/metric contract预注册，例如：

- 单项理论 ceiling 是否可能超过 WIN bar；
- 或累计未解释 residual 是否超过 WIN bar。

## 13. 新的完成语义

定义：

\[
D_{\text{final}} =
D_{\text{experience}}
\cup D_{\text{manager}}
\cup D_{\text{worker-discovery}}
\]

完成条件：

```python
complete = (
    active_tasks == 0
    and unresolved_directions == 0
    and memory_direction_coverage == 1.0
    and discovery_direction_coverage == 1.0
    and frontier_closure_verified
    and manifest_hash_is_current
)
```

最终报告：

```text
Experience-derived directions:  12
Manager-generated directions:    5
Worker-discovered directions:     2
Tested:                           11
Justified skips/subsumed:          8
Unresolved:                        0
Decision coverage:              100%
Experimental coverage:          57.9%
Novel-direction share:          36.8%
Final state: COMPLETE_WITH_JUSTIFIED_SKIPS
```

同时报告 experimental coverage，防止 manager 用大量静态
`NOT_APPLICABLE` 冒充大量实验。

## 14. Budget 与自主性

预算仍然必须存在，它控制实际资源消耗，而不是 scientific truth。

建议状态：

| 事件 | 状态 |
|---|---|
| direction closure 100% | `complete` |
| closure 100%，含 justified skips | `complete_with_skips` |
| wall/task budget exhausted，仍有 unresolved | `stopped_incomplete` |
| consecutive STOP threshold | `replan_required` |
| external dependency blocked | `blocked` |
| control-plane integrity failure | `escalated` |

连续 STOP 不应该自动结束研究。它应该触发 manager：

1. 重新读取经验；
2. 重新 profile；
3. 检查方向是否选错；
4. 关闭确实没有 ceiling 的方向；
5. 提出新的 evidence-backed 方向；
6. 或以 unresolved list 结束为 `stopped_incomplete`。

## 15. Worker 与 Manager 的职责

### Manager

- 建立和更新 direction manifest；
- 选择、组合、拆分方向；
- 创建新 hypothesis；
- 维护优先级和 dependency DAG；
- 接收 worker discovery；
- 决定下一任务；
- 提交 frontier synthesis。

### Worker

- 只执行一个 bounded TASK；
- 不能自行开始下一方向；
- 可以在 RESULT 中提出 discovered directions；
- 为声明的 recipes/direction提供测量 outcome；
- 保留候选和失败证据。

### Supervisor

- 验证 task identity和gate；
- 验证 outcome字段完整；
- 检查 evidence paths；
- 更新 verified direction state；
- 计算 coverage；
- 阻止虚假 completion；
- 不替 manager 选择优化方向。

这种分工既保留 manager 自主性，也避免 worker或manager自我批准。

## 16. Wall-OSS 示例

| 方向 | origin | disposition |
|---|---|---|
| fused RMSNorm | recipe/experience | `TESTED_WIN` |
| suffix graph | experience + manager repair | `TESTED_WIN` |
| flat action graph | manager composition | `TESTED_WIN` |
| vision graph | manager profile hypothesis | `TESTED_WIN` |
| certified prepared boundary | manager source hypothesis | `TESTED_WIN` |
| whole-call graph | manager boundary hypothesis | `TESTED_STOP`，+2.266% |
| R8 fused RoPE | manager kernel hypothesis | `TESTED_STOP_CORRECTNESS` |
| direct prepared bridge | manager source hypothesis | `SKIP/PREFLIGHT_STOP`，同步迁移 |
| M=32 CLC | hardware experience | `SKIP_PRECONDITION_FALSE` |
| pure PDL/GDC | hardware experience | `SKIP_CEILING_BELOW_BAR` |
| native-GQA attention | manager profile hypothesis | `ELIGIBLE` |
| SwiGLU epilogue | recipe + manager synthesis | `PARKED`，等待 native-GQA 后 residual |

Wall-OSS 已经证明 manager-generated directions 是必要的：R7、R9、R11 并非
简单机械地把历史 recipes 顺序跑一遍，而是随着 accepted state 和 residual
profile 演化出来的执行边界。

## 17. 对 EngineTailor 论文的意义

可以将 harness 贡献表述为：

> EngineTailor combines experience-grounded coverage with autonomous hypothesis
> generation. The manager is free to create and prioritize new optimization
> directions, but every relevant prior and every newly registered hypothesis
> must receive an evidence-backed disposition before the campaign can claim
> completion.

这比单纯“自动调 kernel”更有研究性，因为它同时测量：

- 是否使用了历史经验；
- 是否产生了新方向；
- 是否解释了未执行方向；
- 是否错误跳过高价值方向；
- 是否在一个 WIN 后过早结束；
- 新方向相对 recipe replay 带来了多少额外收益；
- coverage gate 减少了多少 false termination。

建议论文指标：

| 指标 | 含义 |
|---|---|
| memory-direction coverage | 目标相关历史经验的 disposition 比例 |
| novel-direction count/share | manager 自主提出的方向 |
| experimental coverage | 实际运行实验的方向比例 |
| justified-skip coverage | 有证据关闭的比例 |
| reopen rate | 历史 reject 因 precondition 翻转被重开 |
| novel-win contribution | 新方向贡献的性能收益 |
| false-terminal prevention | coverage gate 阻止的过早结束次数 |
| direction efficiency | 每个有效 WIN 消耗的任务/GPU 时间 |

## 18. 已实现的边界

控制面使用以下组件；memory hook 仍保持 advisory，不承担 routing：

```text
orchestrate/campaign/direction_inventory.py
orchestrate/campaign/direction_outcome.py
orchestrate/campaign/coverage.py
orchestrate/campaign/iteration.py
```

已经落地：

1. state schema增加 manifest hash、origin、dependency和verified outcome；
2. task contract绑定方向 snapshot；
3. RESULT增加结构化 direction outcome；
4. supervisor在预算命中时写 `stopped_incomplete`；
5. supervisor只在 coverage gate通过后写 `complete`；
6. manager prompt明确“经验是 prior，不是封闭菜单”；
7. status 输出 experience/novel/unresolved coverage，并为 manager 提供有界
   obligations/dispatch-ready 投影；
8. direction dependency graph 由 state 验证，dispatch fail-closed；
9. tests 覆盖 skip 证据、动态新方向、reopen、budget incomplete、closure、
   dependency graph 与 compact manager Interface。

## 19. 最终原则

该设计可以浓缩为四句话：

1. **经验必须被核算，但不必被机械执行。**
2. **manager 可以提出任何 target-valid、evidence-backed、可证伪的新方向。**
3. **自主选择不等于可以静默删除或含糊跳过方向。**
4. **任务完成由方向覆盖和前沿闭合证明，而不是由一个 WIN、连续 STOP 或预算耗尽决定。**

## 相关材料

- [Harness research evidence assessment (archived)](ARCHIVE.md)
- [Megakernel as a model-optimization thesis](MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md)
- [Wall-OSS next two experiments analysis (archived)](ARCHIVE.md)
- [EngineTailor architecture](ARCHITECTURE.md)
- [EngineTailor philosophy](PHILOSOPHY.md)
- [Campaign orchestrator](../orchestrate/campaign/README.md)
