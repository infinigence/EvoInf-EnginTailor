<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/enginetailor-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/enginetailor-banner-light.svg" />
    <img alt="EngineTailor" src="./assets/enginetailor-banner-light.svg" width="340" />
  </picture>
</p>

<h1>EngineTailor</h1>

<p><b>为每个目标构建最小但完整的推理引擎，由编码 Agent 在可验证的验收下持续优化。</b></p>

<p>
<a href="https://arxiv.org/abs/2611.37129"><img src="https://img.shields.io/badge/arXiv-2611.37129-b31b1b.svg" alt="arXiv:2611.37129"></a>
<a href="README.md#citation"><img src="https://img.shields.io/badge/DAI-'26-4b8bbe.svg" alt="DAI '26"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-PolyForm%20Noncommercial%201.0.0-orange.svg" alt="License: PolyForm Noncommercial 1.0.0"></a>
<a href="#快速开始"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
</p>

<p>
<a href="#快速开始">快速开始</a> ·
<a href="#运行模型">运行模型</a> ·
<a href="#跨引擎演示">演示</a> ·
<a href="#工作原理">工作原理</a> ·
<a href="#论文结果与实战案例">论文结果</a> ·
<a href="#使用">使用</a> ·
<a href="docs/README.md">文档</a> ·
<a href="README.md">English</a>
</p>

</div>

<p align="center">
  <img src="docs/assets/enginetailor-overview.png" width="100%" alt="通用框架是为众多目标服务的大型耦合引擎；EngineTailor 为每个目标提供最小但完整的引擎，Agent 能看到完整的执行路径。">
</p>

vLLM、SGLang 这类生产推理框架同时服务大量模型、设备和负载，这种广度让编码 Agent
只能在庞大而耦合的代码里修改片段，看不到完整的执行路径。EngineTailor 为每个目标
（一个模型、一种设备、一种负载）提供一个**最小但完整**的引擎。Manager Agent 把测得的
瓶颈拆成有界任务交给全新的 Worker Agent；受保护的验收面只在独立的正确性检查和端到端
性能测量都通过后才接纳修改。

本仓库是 DAI '26 论文《EngineTailor: Minimal Complete Inference Engines for
Agent-Driven Optimization》的配套代码：预印本 [arXiv:2611.37129](https://arxiv.org/abs/2611.37129)
（[PDF](https://arxiv.org/pdf/2611.37129)），已被 DAI '26（Hong Kong）接收，引用格式见
[README.md](README.md#citation)。

## 亮点

- **小到可以通读。** 初始的 Qwen3-4B 目标引擎只有 28 个 Python 文件、3.3K 行；同一计数
  规则下 SGLang 运行时为 416K 行，vLLM 为 684K 行。它仍保留生成、缓存、profiling、
  benchmark 和正确性 gate。
- **Agent 提议，证据决定。** Worker 在隔离的 worktree 中工作，不能修改评判它们的 gate。
  每个候选都要通过 guard、正确性 gate、负对照和独立重跑才会合入。
- **经验可以迁移。** 每个结论都连同成立条件一起记录。[`recipes/`](recipes/INDEX.md)
  中有 139 条 recipe，后续目标会重新验证它们，而不是直接相信。
- **多 Agent 与 Humanize 编排。** 原生支持 **Codex**、**Claude Code** 与
  **Antigravity CLI（`agy`）**，支持通过 `--agent-profile` 配置异构 Agent 池，
  并可调度多角色 [Humanize（`hmz`）](docs/HUMANIZE-EXECUTOR.md) 任务包。
- **从云到端。** 论文评测了七个目标，覆盖自回归 LLM、视觉-语言-动作（VLA）模型和交互式
  世界模型，其中四个在边缘设备上；此外还包含两个 **Apple M5 Ultra（96 GB）** 实战案例：
  纯 C/Metal 视频 DiT（`MiniMax-H3`）与 100K 长上下文原生 MLX/Metal 引擎（`Inkling-2-Mini`）。

## 论文结果与实战案例

| 目标 | 结果 |
|---|---|
| Jetson AGX Orin 上的 Pi0.5，严格 BF16 | 端到端动作延迟 **190.3 ms**，PhyAI 为 333.9 ms：降低 43.0%，快 **1.75×** |
| SM100 上的 Qwen3-4B，BF16，相同 Agent 配置 | 在 token 生成延迟对齐后，EngineTailor 接纳了 **3.1–4.1×** 的短 prefill 提升；直接在 SGLang 上的五次尝试没有一次被接纳 |
| SM100 上的 Qwen3-4B，并发 16 | 把来自 VLA 目标的图边界在 Qwen 上重新验证后，吞吐 **3078.6 → 4654.8 tokens/s（+51.2%）** |
| **Apple M5 Ultra 上的 MiniMax-H3**，纯 C/Metal（[案例报告](docs/cases/MINIMAX-H3-M5ULTRA.md)） | 6 镜头音视频套件 **336.41 s → 240.01 s**（**−28.66%**，**1.40×**），相对 `antirez/h3.c` 每一帧与 PCM **逐字节一致** |
| **Apple M5 Ultra 上的 Inkling-2-Mini**，原生 MLX/Metal（[案例报告](docs/cases/INKLING2-M5ULTRA.md)） | 6 档 1K–100K 长上下文套件 **703.78 s → 305.30 s**（**−56.6%**，**2.31×**），相对 oMLX 0.8.2 达可达 roofline **88.4%**，Stage 4 全程 token 完全一致 |

数值为归档样本的中位数，完整结果见论文附录。论文中的所有 campaign 都使用 Codex
`gpt-5.6-sol`、`xhigh` 推理强度，并在派发前登记了协议；Apple M5 Ultra 案例进一步验证了
`codex` / `claude` / `agy` 异构 Agent 池与 Humanize（`hmz`）执行器。

## 工作原理

<p align="center">
  <img src="docs/assets/enginetailor-architecture.png" width="100%" alt="Manager Agent 向隔离 worktree 中的 Worker Agent 派发有界任务；修改排队进入受保护的验收面，依次经过 guard、正确性、重跑和接纳，结果为 ADMIT、REJECT 或 STOP；结论沉淀到共享底座。">
</p>

1. **登记 campaign。** 固定目标、被接纳修改必须达到的收益门槛和预算。
2. **派发有界任务。** Manager 读取当前 profile，把每个瓶颈交给一个拥有独立 worktree 和
   预算的全新 Worker。
3. **串行接纳。** 每个候选依次通过 guard、正确性 gate 和独立重跑。正确且达到收益门槛的
   记为 WIN；正确、不退化且符合预先声明契约的记为 ENABLE。错误的被拒绝（REJECT），正确
   但两者都不满足的被停止（STOP），引擎保持不变。每次接纳后，其余候选会 rebase 并重新验证。
4. **沉淀经验。** 每个结论都以账本条目、可运行变体或带适用条件的 recipe 写入共享底座，
   下一个目标从这里起步。

## 支持的目标

| 模型 | 类型 | 设备 | 边缘 | 源码 | 启动配置 |
|---|---|---|:-:|---|---|
| Qwen3-4B | LLM | NVIDIA SM100 | | [`models/qwen3`](enginetailor/models/qwen3/) | [Broker 配置](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json) · [单卡本地配置](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) |
| Llama-3.1-8B | LLM | NVIDIA SM100 | | [`models/llama`](enginetailor/models/llama/) | 仅源码 |
| Oasis-500M | 世界模型 | NVIDIA SM100 | | [`models/oasis`](enginetailor/models/oasis/) | 仅源码 |
| Qwen3.5-2B | LLM | RTX 5070 Laptop | ✓ | [`models/qwen35`](enginetailor/models/qwen35/) | 仅源码 |
| Pi0.5 | VLA | Jetson AGX Orin | ✓ | [`models/pi05`](enginetailor/models/pi05/) | 仅源码 |
| Wall-OSS-0.5 | VLA | Jetson AGX Thor | ✓ | [`models/walloss`](enginetailor/models/walloss/) | 仅源码 |
| Qwen3-0.6B | LLM | Apple M4 | ✓ | [`models/mlx`](enginetailor/models/mlx/) | [Apple silicon 配置](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| MiniMax-H3 | 音视频 DiT | Apple M5 Ultra | ✓ | [`models/minimax_h3`](enginetailor/models/minimax_h3/) | [M5 Ultra 目标](targets/minimax-h3-native-m5ultra-v1/) · [案例报告](docs/cases/MINIMAX-H3-M5ULTRA.md) |
| Inkling-2-Mini | LLM（100K） | Apple M5 Ultra | ✓ | [`models/inkling2`](enginetailor/models/inkling2/) | [M5 Ultra 目标](targets/inkling2-native-m5ultra-v1/) · [案例报告](docs/cases/INKLING2-M5ULTRA.md) |

CUDA 目标是本仓库自己写的独立最小引擎。Apple 目标不是：它用 `mlx-lm` 加载 Qwen3-0.6B，
再按模型实例打上 EngineTailor 的候选代码（[`runner.py`](enginetailor/models/mlx/runner.py)）。
论文中的 Qwen3-0.6B campaign 跑在 Apple M1 Pro 上；随仓库发布的启动配置、objective 和
生态 intake 锁定的是 Apple M4，所以表中写 M4。

两个可启动目标用下面的命令评判候选：

| 启动配置 | Gate | Benchmark |
|---|---|---|
| Qwen3-0.6B，Apple M4 | `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion` | 同一条命令，输出 `median_ms_per_token` |
| Qwen3-4B，SM100 | `python -m enginetailor.models.qwen3.gate` | `python -m enginetailor.models.qwen3.bench_pp_tg --depths 4096,8192` |

gate 加 `--negative-control` 可检查它能否拒绝被破坏的输出。
每个自带启动配置都锁定了最近一次运行时的设备型号和显存，启动前请改成你自己的设备。仅源码的目标
随仓库发布模型代码、gate 和 benchmark，启动配置需要按「优化你自己的目标」自己编写。
论文各部分与代码的对应关系见 [PAPER.md](PAPER.md)。

## 快速开始

任何机器都可以运行，不下载权重，也不需要 GPU：

需要 Python 3.11 或更新。macOS 自带的 `/usr/bin/python3` 是 3.9，装不了 `torch==2.13.0`，
而它的 macOS wheel 还要求 macOS 14 或更新。在 macOS 上，把下面的 `python3 -m venv .venv`
换成 `uv venv --seed --python 3.12 .venv`（[uv](https://docs.astral.sh/uv/)），或先
`brew install python@3.12` 再用 `python3.12 -m venv .venv`。

```bash
git clone https://github.com/qhy991/EngineTailor.git
cd EngineTailor
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python -m enginetailor.smoke        # 输出 SMOKE PASS
python -m enginetailor.substrate    # 两层真实 Llama 结构 + 合成权重，输出 SUBSTRATE CHECK PASS
python -m pytest -q                 # 需要 CUDA、MLX 或特定设备的测试会自动跳过
```

这些检查只说明代码能运行，不代表模型资格或性能结论。

## 运行模型

在 Apple silicon Mac 上，先建一次锁定的 MLX 环境，用快速开始环境里的 `hf` 下载固定权重，然后提问：

```bash
uv venv --python 3.14 ~/.venvs/enginetailor-mac
uv pip install --python ~/.venvs/enginetailor-mac/bin/python -r environments/requirements-mac.lock
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
~/.venvs/enginetailor-mac/bin/python -m enginetailor run "What is the capital of France?"
```

默认变体 `fusion` 是 Mac campaign 优化的引擎；`--variant public` 运行未修改的 `mlx-lm`
参考实现，`--max-tokens N` 限制回答长度。这个锁文件就是 `scripts/optimize.sh` 为 Apple 目标
安装的那份，所以可以用 `ENGINETAILOR_PYTHON=~/.venvs/enginetailor-mac/bin/python` 在那里复用。

在 NVIDIA GPU 上，用[用户指南](docs/USER-GUIDE.md#install)里的 CUDA 环境，同一条命令运行
Qwen3-4B（`--variant eager` 是未优化的参考路径）：

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
python -m enginetailor run "What is the capital of France?"
```

## 跨引擎演示

独立的跨引擎迁移演示位于配套仓库 [`qhy991/apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo)：
在 EngineTailor 上发现并验证的优化机制被移植到独立 Metal 运行时
[`qhy991/apxinf-metal`](https://github.com/qhy991/apxinf-metal)（`clef-decide-server`）中，
在 Apple Silicon 本机通过三题视觉问答驱动 Super Mario Bros. World 1-1（一条命令 `./run.sh` 启动，
仓库不含 ROM 或权重）。在 Apple M1 Pro 上，单请求延迟从 `reference` 的 **2458 ms** 降至
`auto` 的 **1853 ms** 与 `gpu-ane-columns` 的 **1446 ms**（加速 1.70×）。

## 使用

### 复现论文目标

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --check   # 只检查环境、设备和权重
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent codex
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent claude
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent agy
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent-profile ~/.config/enginetailor/agents.json
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --status  # 查看进度
```

<details>
<summary><b>启动前的准备</b></summary>

1. 安装 tmux 与至少一个支持的编码 Agent CLI 并登录：
   - **`codex`**（支持 Goal 模式的 Codex CLI；默认后端，默认 `--model gpt-6.1-sol`、`--effort xhigh`，论文使用 `gpt-5.6-sol`）
   - **`claude`**（Claude Code CLI；`--agent claude`，默认 `--model claude-opus-5-5[1m]`）
   - **`agy`**（Antigravity CLI；`--agent agy`，默认 `--model gemini-4-neon-high`）
   - **异构 Agent 池与 Humanize（`hmz`）**：通过 `--agent-profile /abs/path/to/agents.json`（仓库外的私有 schema-1 配置，凭据使用 `0600` 权限 `env_file`）为 `manager`、`worker` 及多角色 [Humanize（`hmz`）](docs/HUMANIZE-EXECUTOR.md) 流程分配不同模型与后端。
2. 安装 uv。launcher 会按配置自动建锁定的 Python 环境（Apple 目标为 3.14，SM100 目标为 3.12）。
   `--check` 会打印它使用的解释器。如果用 `ENGINETAILOR_PYTHON` 指定自己的环境（例如
   [运行模型](#运行模型)里建的那个），Python 版本和每个包都必须与锁文件一致。
3. 按配置里的 `revision` 下载权重，`hf` 命令随 `requirements.txt` 安装：

   ```bash
   hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca  # Apple 目标
   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c   # SM100 目标
   ```

4. 运行 `--check`。launcher 逐字比对设备型号和显存；不一致时，它会列出目标目录里所有锁定该设备
   的文件，以及应当写入的 `"hardware"` 值。

5. 提交修改。campaign 只能从干净的 `main` 上启动。当前不在 `main`、有未提交的修改或找不到
   Codex CLI 时，`--check` 会给出警告。

SM100 目标支持两种资源模式：`experiment.json` 使用站点 GPU 租约 broker（`resources.mode: broker`），
而 [`experiment-local.json`](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) 使用本地文件锁
（`resources.mode: lock`），适合没有 `gpu-run` broker 的独占单卡 NVIDIA 机器。重新启动会接着原 campaign 跑；改了 `--model`、`--effort` 或预算要换
一个 `--name`，之后 `--status` 也要带同一个 `--name`。

</details>

### 优化你自己的目标

EngineTailor 不会优化一个它还不能正确运行的模型。你提供正确的基线和正确性判定，Agent
负责搜索更快的实现，验收面用你的基线检查每一个候选。

1. **接入模型**：在 `main` 的一个分支上复制 [`tasks/TEMPLATE.bringup.md`](tasks/TEMPLATE.bringup.md)，
   完成环境检查、oracle、gate、与 HF 参考实现的独立交叉验证、基线测量和 profile。这一阶段
   由你本人执行或紧密监督，因为 Agent 不能编写评判它们的 gate。
2. **补齐启动所需内容**（见下表），配置里写 `"source": {"kind": "existing", "ref": "main"}`。
3. **审阅并合并**到 `main`。
4. **先 `--check` 再启动**：`bash scripts/optimize.sh --config targets/<target-id>/<name>.json`。
5. **用 `--status` 跟踪**。所有结果（包括失败）都会归档；预算用完后按
   [TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md) 验证并晋升最终源码。

<details>
<summary><b>需要准备的内容</b></summary>

| 准备项 | 内容 | 位置 |
|---|---|---|
| 启动配置 | schema 2：模型 repo、revision 和 manifest 哈希、设备型号和显存、负载形状、预算、适配器、Python 版本、资源模式、问题集、intake。字段说明见 [PORTABLE-EXPERIMENTS.md](docs/reproduction/PORTABLE-EXPERIMENTS.md) | `targets/<target-id>/<name>.json` |
| Objective | 优化指标和方向、可接受的收益门槛、gate 和 benchmark 命令、允许 Agent 改动的范围。从 `campaigns/templates/OBJECTIVE.example.md` 开始 | `targets/<target-id>/OBJECTIVE.md` |
| 权重 | 固定 revision 的完整 HF snapshot，含 tokenizer | HF 缓存或 `--snapshot` |
| 环境锁 | 精确到 `name==version` 的依赖 | `targets/<target-id>/requirements.lock` |
| 基线模型 | 未优化但正确的 forward，即冻结的 oracle | `enginetailor/models/<family>/model.py` |
| Gate | 对比候选与 oracle，只输出一行 `GATE PASS` 或 `GATE FAIL`；加 `--negative-control` 时故意破坏输入，必须输出 `CONTROL PASS` | `enginetailor/models/<family>/gate.py` |
| Benchmark | 多次测量并保留全部样本 | `enginetailor/models/<family>/bench.py` |
| 真实问题集 | 你服务的语言的问题，优化前后的回答含义必须一致 | `targets/<target-id>/questions.json` |
| Ecosystem intake | 对该模型和设备上已有引擎与算子的调研，格式见 [ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) | `targets/<target-id>/ecosystem/` |
| 启动适配器 | 校验配置、检查设备、解析权重 | `targets/<target-id>/adapter.py`，或 `orchestrate/experiment_adapters/` 里经过评审的条目 |
| 语义运行时 | 在真实问题上运行原始实现和候选 | `orchestrate/semantic_compare.py` 中新增一个 runtime |
| 模型族 manifest | 一个 `MANIFEST`，写明该模型族的 gate、冻结的 oracle 函数、受保护路径和模型加载器。gate 注册表、guard、变更策略、导出器和运行时注册表都从这里读，不用改任何中央表。可以照抄 `enginetailor/models/llama/family.py` | `enginetailor/models/<family>/family.py` |
| Agent 环境 | 加速器所在机器上的 tmux 和已登录的 `codex` / `claude` / `agy` CLI（或 `--agent-profile`） | 你的 shell |

`enginetailor/models/llama/` 是最小的完整模型家族；两个可启动目标展示了其余每一项，
它们的适配器是 `mlx_qwen3` 和 `cuda_qwen3`。

</details>

<details>
<summary><b>最小基座 <code>base</code></b></summary>

`base` 由 `bash scripts/make_base.sh` 从 `main` 投影生成，只保留控制面、验收面、共享算子、
recipes 和 Llama，展示一个目标引擎最少需要什么。可以直接在
[`base` 分支](https://github.com/qhy991/EngineTailor/tree/base)上浏览，它的 README 是
[docs/SUBSTRATE.md](docs/SUBSTRATE.md)。

campaign 并不从 `base` 启动。launcher 每次新启动都会在本地重新生成 `base`，但两个自带配置
都写的是 `"source": {"kind": "existing", "ref": "main"}`，所以 campaign 从包含所需模型家族的
`main` 开始。自己重新生成并查看：

```bash
bash scripts/make_base.sh
git worktree add --detach ../enginetailor-base base
```

务必加 `--detach`，否则之后的 `make_base.sh` 无法更新 `base`。

</details>

## 文档

- [文档索引](docs/README.md)
- [用户指南](docs/USER-GUIDE.md)
- [Humanize 执行器与 Agent 池](docs/HUMANIZE-EXECUTOR.md)
- [M5 Ultra 案例报告：MiniMax-H3](docs/cases/MINIMAX-H3-M5ULTRA.md) · [Inkling-2-Mini](docs/cases/INKLING2-M5ULTRA.md)
- [启动配置字段说明](docs/reproduction/PORTABLE-EXPERIMENTS.md)
- [目标生命周期](docs/TARGET-LIFECYCLE.md)
- [AGENTS.md](AGENTS.md)：Agent 遵守的规则，修改验收面前请先阅读

## 许可

EngineTailor 仅限非商业用途，采用 [PolyForm Noncommercial License 1.0.0](LICENSE)
（`PolyForm-Noncommercial-1.0.0`）许可，禁止任何商业用途；如需商业授权请联系作者。
第三方派生代码沿用各自上游许可，详见 [NOTICE](NOTICE) 与 `licenses/`。
