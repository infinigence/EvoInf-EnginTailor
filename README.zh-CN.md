<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/enginetailor-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/enginetailor-banner-light.svg" />
    <img alt="EngineTailor" src="./assets/enginetailor-banner-light.svg" width="340" />
  </picture>
</p>

<p><b>在单个模型上找到瓶颈，把优化带回你使用的推理引擎。</b></p>

<p>
<a href="https://arxiv.org/abs/2611.37129"><img src="https://img.shields.io/badge/arXiv-2611.37129-b31b1b.svg" alt="arXiv:2611.37129"></a>
<a href="README.md#citation"><img src="https://img.shields.io/badge/DAI-'26-4b8bbe.svg" alt="DAI '26"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
<a href="#快速开始"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
</p>

<p>
<a href="https://enginetailor.github.io/index.zh.html">官网</a> ·
<a href="#从模型到推理引擎">从模型到推理引擎</a> ·
<a href="#快速开始">快速开始</a> ·
<a href="#运行模型">运行模型</a> ·
<a href="#跨引擎演示">演示</a> ·
<a href="#工作原理">工作原理</a> ·
<a href="#mac-studio">Mac Studio</a> ·
<a href="#论文结果">论文结果</a> ·
<a href="#使用">使用</a> ·
<a href="docs/README.md">文档</a> ·
<a href="README.md">English</a>
</p>

</div>

EngineTailor 为一个模型、一种设备和一组负载提供可独立运行的推理引擎。
编码 Agent 可以沿着一次请求查看前向计算、缓存管理和生成循环，每次只改一个地方。
独立的验证程序对照固定参考实现检查输出，再测完整请求。你可以直接使用这个引擎，也可以把通过验证的改动移植到现有推理框架。

## 从模型到推理引擎

**只为选出一个 token，为什么要读 926 MB 权重？** Inkling-2-Mini 在贪心验证时会给词表里的 201,024 个候选打分，但下游只需要分数最高的那一个。

| 步骤 | Mac Studio 上的实际结果 |
|---|---|
| 找瓶颈 | BF16 输出投影、分数变换和取最大值，每次验证合计 **1,092.5 微秒**。 |
| 改一个算子 | 用 Q8 和误差界排除不可能胜出的候选，再用[原精度重算剩余分数](enginetailor/models/inkling2/vendor/kernels.py#L4812)。无法确定结果时回到完整计算。 |
| 验证整模 | 局部耗时降到 **510.5 微秒**，[六个请求的总耗时](docs/cases/INKLING2-M5ULTRA.md)从 **320.42 秒降到 318.12 秒**。首次检查时，首 token 延迟超出限制，改动没有立即合入。 |
| 移植并复测 | [ApxInf 的移植实现](https://github.com/infinigence/ApxInf/pull/284)默认改用 Q6 筛选，同时保留 Q8。服务场景的性能要在 ApxInf 内部单独比较。 |

在仓库根目录运行下面的命令，查看[这项优化](recipes/certified-quantized-screen-for-exact-argmax.md)的实验依据、适用条件和迁移检查项。只需 Python 3.11+ 和 Git，不需要安装依赖、下载权重或使用 GPU。

```bash
python3 scripts/audit_cross_engine_transfer.py --engine apxinf \
  --recipe certified-quantized-screen-for-exact-argmax
```

命令只生成审查报告，不会修改目标引擎。把 `--engine` 改为 `sglang` 或 `vllm`，可查看对应的检查项。
[迁移指南](docs/PORT-AN-OPTIMIZATION.md)列出了两端的源码、首次检查未通过的原因，以及各引擎需要补做的验证。

这是 DAI '26 论文 [EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization](https://arxiv.org/abs/2611.37129) 的配套代码。
[论文实验索引](PAPER.md)列出了对应实现，[优化记录](recipes/INDEX.md)说明了各项优化的适用条件。

## Mac Studio

以下三组实验均在论文完成后进行，设备为 M5 Ultra，80 核 GPU，96 GB 统一内存。每行只比较同一负载下的两个版本。

| 案例 | 负载与基线 | 结果 | 输出校验 |
|---|---|---|---|
| [Inkling-2-Mini](docs/cases/INKLING2-M5ULTRA.md) | 6 个长上下文请求，输入 1K 至 100K token。基线为关闭 MTP 的 oMLX 0.8.2 | 总耗时 **703.78 → 305.30 秒**，加速 2.31 倍 | 第四阶段开关 MTP，贪心生成的 token 完全一致 |
| [Qwen4-35B-A3B-FP8](docs/cases/QWEN4-M5ULTRA.md) | 同一原生引擎，3 种上下文长度，对比稀疏注意力融合前后 | 解码 **8.773 → 8.460 毫秒/token**，配对降幅中位数 3.56% | 384 个位置的 top-1 全部匹配 |
| [MiniMax-H3](docs/cases/MINIMAX-H3-M5ULTRA.md) | 6 个 22 帧音视频镜头，基线为修复确定性问题的 `h3.c` | 总耗时 **336.41 → 240.01 秒**，加速 1.40 倍。另测 107 帧镜头，耗时降低 2.92% | 视频帧和 PCM 音频逐字节一致 |

`main` 提供 [Inkling 引擎](enginetailor/models/inkling2/)和 [H3 引擎](enginetailor/models/minimax_h3/)源码。
Qwen4 案例来自单独的 `base-metal` 快照，解码时间不含首个 token。

## 论文结果

| 目标 | 结果 |
|---|---|
| Jetson AGX Orin 上的 Pi0.5，严格 BF16 | 端到端动作延迟从 PhyAI 的 333.9 毫秒降至 190.3 毫秒，加速 1.75 倍 |
| SM100 上的 Qwen3-4B，BF16 | 在生成延迟相当时，短输入的预填充加速 3.1 至 4.1 倍。对 SGLang 的 5 次直接优化均未通过相同的验收标准 |
| SM100 上的 Qwen3-4B，并发 16 | 复用 VLA 引擎的计算图切分方式后，吞吐量从 3,078.6 提高至 4,654.8 token/s，增长 51.2% |

Apple M4 上的 GPU 与 ANE 分工见 [Clef-Flash 9B 案例](docs/cases/CLEF-FLASH-APPLE.md)。

## 工作原理

<details>
<summary>为什么先把单个模型的执行路径独立出来？</summary>

<img src="docs/assets/enginetailor-overview.png" width="100%" alt="单个模型的前向计算、缓存和生成循环可以放在一起分析。">

</details>

<p align="center">
  <img src="docs/assets/enginetailor-architecture.png" width="100%" alt="Manager Agent 向隔离 worktree 中的 Worker Agent 派发有界任务；修改排队进入受保护的验收面，依次经过 guard、正确性、重跑和接纳，结果为 ADMIT、REJECT 或 STOP；结论沉淀到共享底座。">
</p>

1. 固定负载、正确性检查、性能门槛和预算。
2. Manager 分析当前引擎的性能，把不同瓶颈分给独立的 Worker。
3. 验证程序每次检查一个改动。达到收益门槛记为 `WIN`，满足预先定义的不退化条件记为 `ENABLE`。输出错误的改动会被拒绝，其余未达标的改动不合入。
4. 每次合入后，其余候选都要基于新版本重新验证。项目记录每次尝试的结果及适用条件。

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
| Clef-Flash 9B | 多模态，4-bit | Apple M1 Pro / M4 | ✓ | [`models/clef_flash`](enginetailor/models/clef_flash/) | [M1 Pro 目标](targets/clef-flash9b-4bit-m1pro-text-b1-4k/) · [M4 目标](targets/clef-flash9b-4bit-m4-text-b1-4k-v1/) |

Qwen3-0.6B 的[运行脚本](enginetailor/models/mlx/runner.py)用 `mlx-lm` 加载模型，再替换该实例中的算子。论文使用 M1 Pro，仓库里的示例配置使用 M4。

两个 Qwen3 示例的验证命令如下：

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

`enginetailor/models/llama/` 是最小的完整模型家族；两个 Qwen3 示例展示了其余每一项，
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
- [Mac Studio 案例](#mac-studio)
- [启动配置字段说明](docs/reproduction/PORTABLE-EXPERIMENTS.md)
- [目标生命周期](docs/TARGET-LIFECYCLE.md)
- [AGENTS.md](AGENTS.md)：Agent 遵守的规则，修改验收面前请先阅读

## 致谢与许可

感谢 SGLang、DeepGEMM、LeRobot、openpi、Transformers、Open Oasis、h3.c、oMLX、MLX 和 MLX-VLM 等项目的作者。部分 CUDA 内核还使用 CUTLASS 头文件。具体来源、改动与数据集署名见 [NOTICE](NOTICE)。

EngineTailor 采用 [Apache License 2.0](LICENSE)。第三方代码和数据保留各自的许可。使用或再分发模型权重和数据集时，请另行核对对应条款。
