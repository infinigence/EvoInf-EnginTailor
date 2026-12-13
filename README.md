<div align="center">

<p>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="./assets/enginetailor-banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="./assets/enginetailor-banner-light.svg" />
    <img alt="EngineTailor" src="./assets/enginetailor-banner-light.svg" width="340" />
  </picture>
</p>

<p><b>Find a bottleneck in one model. Test the fix in your inference engine.</b></p>

<p>
<a href="https://arxiv.org/abs/2611.37129"><img src="https://img.shields.io/badge/arXiv-2611.37129-b31b1b.svg" alt="arXiv:2611.37129"></a>
<a href="#citation"><img src="https://img.shields.io/badge/DAI-'26-4b8bbe.svg" alt="DAI '26"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License: Apache-2.0"></a>
<a href="#quick-start"><img src="https://img.shields.io/badge/python-3.11%2B-blue.svg" alt="Python 3.11+"></a>
</p>

<p>
<a href="https://enginetailor.github.io/">Website</a> ·
<a href="#from-model-to-engine">Model to engine</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#run-a-model">Run a model</a> ·
<a href="#demo">Demo</a> ·
<a href="#how-it-works">How it works</a> ·
<a href="#mac-studio">Mac Studio</a> ·
<a href="#results">Results</a> ·
<a href="#usage">Usage</a> ·
<a href="docs/README.md">Docs</a> ·
<a href="#citation">Citation</a> ·
<a href="README.zh-CN.md">中文</a>
</p>

</div>

EngineTailor gives coding agents a small, runnable inference engine for one
model, device and workload. An agent can follow a request through the forward
pass, cache and generation loop, then change one thing at a time. An independent
verifier compares outputs with a fixed reference and measures the whole request.
You can keep that engine or port a verified change to the runtime you deploy.

## From model to engine

**Why read 926 MB of weights just to choose one token?** During greedy
verification on Inkling-2-Mini, the output layer scored 201,024 vocabulary
entries. Only the highest-scoring token was needed.

| Step | What happened on Mac Studio |
|---|---|
| Profile | The BF16 output projection, softcap and argmax took **1,092.5 µs** per verification call. |
| Change one operation | A Q8 pass ruled out rows that could not win. The engine [recomputed the remaining scores](enginetailor/models/inkling2/vendor/kernels.py#L4812) at full precision, falling back to the original calculation if necessary. |
| Check the whole model | The operation fell to **510.5 µs**. The [six-request suite](docs/cases/INKLING2-M5ULTRA.md) went from **320.42 to 318.12 s**. A first-token latency check initially blocked integration. |
| Port and retest | The [ApxInf implementation](https://github.com/infinigence/ApxInf/pull/284) uses a Q6 screen by default and retains Q8. Its serving tests measure a different workload. |

Inspect the [recipe](recipes/certified-quantized-screen-for-exact-argmax.md)
and the checks for a destination engine. Run this from the repository root
with Python 3.11+ and Git. It needs no model weights, GPU or Python packages.

```bash
python3 scripts/audit_cross_engine_transfer.py --engine apxinf \
  --recipe certified-quantized-screen-for-exact-argmax
```

This prints a review, not a patch. Use `--engine sglang` or `--engine vllm`
to plan the same investigation. [Follow the port](docs/PORT-AN-OPTIMIZATION.md)
for the source code, the failed check and what to measure in each engine.

This is the code for [EngineTailor: Minimal Complete Inference Engines for
Agent-Driven Optimization](https://arxiv.org/abs/2611.37129) (DAI '26).
See [PAPER.md](PAPER.md) for the experiments and [recipes](recipes/INDEX.md)
for techniques to test on a new target.

## Mac Studio

These post-paper experiments used an M5 Ultra with 80 GPU cores and 96 GB
of unified memory. Each row compares two runs of the same workload.

| Case | Workload and baseline | Result | Output check |
|---|---|---|---|
| [Inkling-2-Mini](docs/cases/INKLING2-M5ULTRA.md) | Six long-context requests, 1K to 100K input tokens. oMLX 0.8.2 with MTP off | Total time **703.78 → 305.30 s** (2.31×) | Stage 4 produced the same greedy tokens with and without MTP |
| [Qwen4-35B-A3B-FP8](docs/cases/QWEN4-M5ULTRA.md) | Sparse attention fusion off vs. on in the same native engine, three context lengths | Decode **8.773 → 8.460 ms/token** (3.56% lower, paired median) | 384/384 top-1 matches |
| [MiniMax-H3](docs/cases/MINIMAX-H3-M5ULTRA.md) | Six 22-frame shots with audio vs. `h3.c` with a determinism fix | Total time **336.41 → 240.01 s** (1.40×). A separate 107-frame shot took 2.92% less time | Identical frame and PCM bytes |

`main` includes the [Inkling engine](enginetailor/models/inkling2/) and
[H3 engine](enginetailor/models/minimax_h3/). The Qwen4 report covers a
separate `base-metal` snapshot. Its timing excludes the first token.

## Results

Selected results from the [paper](PAPER.md):

| Target | Result |
|---|---|
| Pi0.5 on Jetson AGX Orin, strict BF16 | End-to-end action latency fell from 333.9 ms (PhyAI) to 190.3 ms (1.75×) |
| Qwen3-4B on SM100, BF16 | Short prefill ran 3.1–4.1× faster at matched token-generation latency. None of five SGLang attempts passed the same acceptance criteria |
| Qwen3-4B on SM100, concurrency 16 | Reusing a graph boundary from a VLA engine raised throughput from 3,078.6 to 4,654.8 tokens/s (+51.2%) |

For an Apple M4 GPU/ANE split, see the [Clef-Flash 9B case study](docs/cases/CLEF-FLASH-APPLE.md).

## How it works

<details>
<summary>Why isolate a model before optimizing it?</summary>

<img src="docs/assets/enginetailor-overview.png" width="100%" alt="A target engine keeps one model's full execution path together.">

</details>

<p align="center">
  <img src="docs/assets/enginetailor-architecture.png" width="100%" alt="The Manager Agent dispatches bounded tasks to fresh Worker Agents in isolated worktrees. Their changes queue for a protected acceptance plane that runs guard, correctness, rerun and admit in series, and returns ADMIT, REJECT or STOP. Verdicts are curated into a shared substrate of ledger, runnable variants and conditional recipes.">
</p>

1. Set the workload, correctness checks, performance threshold and budget.
2. The manager profiles the engine and assigns each bottleneck to a worker.
3. The verifier checks one change at a time. A change can meet the gain
   threshold (`WIN`) or satisfy a predefined non-regression rule (`ENABLE`).
   Incorrect changes are rejected. Other changes stop without a merge.
4. After a merge, workers rebase and repeat the checks. The project records
   which changes worked, which failed and under what conditions.

## Supported targets

| Model | Type | Device | Edge | Source | Launch configuration |
|---|---|---|:-:|---|---|
| Qwen3-4B | LLM | NVIDIA SM100 | | [`models/qwen3`](enginetailor/models/qwen3/) | [Broker config](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment.json) · [Single-GPU local config](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json) |
| Llama-3.1-8B | LLM | NVIDIA SM100 | | [`models/llama`](enginetailor/models/llama/) | Source only |
| Oasis-500M | World model | NVIDIA SM100 | | [`models/oasis`](enginetailor/models/oasis/) | Source only |
| Qwen3.5-2B | LLM | RTX 5070 Laptop | ✓ | [`models/qwen35`](enginetailor/models/qwen35/) | Source only |
| Pi0.5 | VLA | Jetson AGX Orin | ✓ | [`models/pi05`](enginetailor/models/pi05/) | Source only |
| Wall-OSS-0.5 | VLA | Jetson AGX Thor | ✓ | [`models/walloss`](enginetailor/models/walloss/) | Source only |
| Qwen3-0.6B | LLM | Apple M4 | ✓ | [`models/mlx`](enginetailor/models/mlx/) | [Apple silicon config](targets/qwen3-06b-m4-bf16/optimization-v2.json) |
| MiniMax-H3 | Video+Audio DiT | Apple M5 Ultra | ✓ | [`models/minimax_h3`](enginetailor/models/minimax_h3/) | [M5 Ultra target](targets/minimax-h3-native-m5ultra-v1/) · [Case study](docs/cases/MINIMAX-H3-M5ULTRA.md) |
| Inkling-2-Mini | LLM (100K ctx) | Apple M5 Ultra | ✓ | [`models/inkling2`](enginetailor/models/inkling2/) | [M5 Ultra target](targets/inkling2-native-m5ultra-v1/) · [Case study](docs/cases/INKLING2-M5ULTRA.md) |
| Clef-Flash 9B | LLM (4-bit, vision) | Apple M1 Pro / M4 | ✓ | [`models/clef_flash`](enginetailor/models/clef_flash/) | [M1 Pro target](targets/clef-flash9b-4bit-m1pro-text-b1-4k/) · [M4 target](targets/clef-flash9b-4bit-m4-text-b1-4k-v1/) · [Case study](docs/cases/CLEF-FLASH-APPLE.md) |

For Qwen3-0.6B, [the runner](enginetailor/models/mlx/runner.py) loads the
model with `mlx-lm` and patches that instance. The paper used an M1 Pro;
the example configuration targets an M4.

These commands check the two Qwen3 examples:

| Launch configuration | Gate | Benchmark |
|---|---|---|
| Qwen3-0.6B, Apple M4 | `python -m enginetailor.models.mlx.gate_questions --candidate-variant fusion` | The same command; it reports `median_ms_per_token` |
| Qwen3-4B, SM100 | `python -m enginetailor.models.qwen3.gate` | `python -m enginetailor.models.qwen3.bench_pp_tg --depths 4096,8192` |

Add `--negative-control` to a gate to check that it rejects corrupted output.
Each shipped launch configuration pins the exact device name and memory it was
last run on; set your own before launching. Source-only targets ship their model code,
gates and benchmarks; you write the launch configuration as in
[Optimize your own target](#optimize-your-own-target).
[PAPER.md](PAPER.md) maps each part of the paper to its code.

## Quick start

Check the install on any machine. Nothing here downloads weights or needs a
GPU.

Python 3.11 or newer is required. On macOS, `/usr/bin/python3` is 3.9 and
cannot install `torch==2.13.0`, whose macOS wheels also need macOS 14 or
newer. There, replace the `python3 -m venv .venv` line below with
`uv venv --seed --python 3.12 .venv` ([uv](https://docs.astral.sh/uv/)), or
run `brew install python@3.12` and use `python3.12 -m venv .venv`.

```bash
git clone https://github.com/qhy991/EngineTailor.git
cd EngineTailor
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt

python -m enginetailor.smoke        # imports and the CPU operator harness
python -m enginetailor.substrate    # two real Llama layers with synthetic weights
python -m pytest -q                 # tests that need CUDA, MLX or a device skip themselves
```

`smoke` ends with `SMOKE PASS` and `substrate` with `SUBSTRATE CHECK PASS`.
They confirm the code runs; they are not a model qualification or a speed
claim.

## Run a model

On an Apple silicon Mac, build the locked MLX environment once, download the
pinned weights with `hf` from the Quick start environment, and ask a question:

```bash
uv venv --python 3.14 ~/.venvs/enginetailor-mac
uv pip install --python ~/.venvs/enginetailor-mac/bin/python -r environments/requirements-mac.lock
hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca
~/.venvs/enginetailor-mac/bin/python -m enginetailor run "What is the capital of France?"
```

The default variant, `fusion`, is the optimized engine the Mac campaign
works on. `--variant public` runs the unmodified `mlx-lm` reference, and
`--max-tokens N` caps the answer. The lock is the one `scripts/optimize.sh`
installs for the Apple target, so you can reuse this interpreter there with
`ENGINETAILOR_PYTHON=~/.venvs/enginetailor-mac/bin/python`.

On an NVIDIA GPU, in the CUDA environment from the
[user guide](docs/USER-GUIDE.md#install), the same command runs Qwen3-4B
(`--variant eager` is the unoptimized reference):

```bash
hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c
python -m enginetailor run "What is the capital of France?"
```

## Demo

The standalone cross-engine showcase lives in the companion repository
[`qhy991/apxinf-mario-demo`](https://github.com/qhy991/apxinf-mario-demo).
Mechanisms discovered on EngineTailor were ported into the standalone Metal
runtime [`qhy991/apxinf-metal`](https://github.com/qhy991/apxinf-metal)
(`clef-decide-server`), driving Super Mario Bros. World 1-1 locally on Apple
Silicon via three visual yes/no (`noul`) questions per decision (`./run.sh`;
no ROM or model weights are distributed). On Apple M1 Pro, per-request latency
drops from **2458 ms** (`reference`) to **1853 ms** (`auto`) and **1446 ms**
(`gpu-ane-columns`, 1.70× faster).

## Usage

| Goal | You need | Time |
|---|---|---|
| [Inspect a change before porting it](#from-model-to-engine) | Python and Git, no accelerator | Seconds |
| [Reproduce a paper target](#reproduce-a-paper-target) | The target device, its weights, a signed-in agent CLI (`codex`, `claude`, or `agy`), tmux | Hours |
| [Optimize your own target](#optimize-your-own-target) | A correct baseline and a gate you trust, plus the items listed below | Days |

### Reproduce a paper target

```bash
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --check
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent codex
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent claude
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent agy
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --agent-profile ~/.config/enginetailor/agents.json
bash scripts/optimize.sh --config targets/qwen3-06b-m4-bf16/optimization-v2.json --status
```

`--check` validates the environment, device and weights without starting a
campaign. The launch generates the original answers once, starts the Manager
in tmux, and returns. Prepare the machine first:

<details>
<summary><b>Before you launch</b></summary>

1. Install [tmux](https://github.com/tmux/tmux) and at least one supported
   coding-agent CLI:
   - **`codex`** ([Codex CLI](https://github.com/openai/codex) with Goal mode; default backend, default `--model gpt-6.1-sol`, `--effort xhigh`; the paper used `gpt-5.6-sol`)
   - **`claude`** (Claude Code CLI; `--agent claude`, default `--model claude-opus-5-5[1m]`)
   - **`agy`** (Antigravity CLI; `--agent agy`, default `--model gemini-4-neon-high`)
   - **Mixed agent pools & Humanize (`hmz`)**: pass `--agent-profile /abs/path/to/agents.json`
     (a private schema-1 pool file outside the repo, with mode-`0600` `env_file`
     credentials) to assign different backends/models to `manager`, `worker`,
     and multi-role [Humanize (`hmz`)](docs/HUMANIZE-EXECUTOR.md) task packages.
2. Install [uv](https://docs.astral.sh/uv/). The launcher builds the
   target's locked Python environment from the configuration: Python 3.14
   for the Apple target, 3.12 for the SM100 target, and `--check` prints the
   interpreter it used. To use your own environment, such as the one from
   [Run a model](#run-a-model), set `ENGINETAILOR_PYTHON=/path/to/env/bin/python`;
   its Python version and every package must match the lock exactly.
3. Download the pinned weights into the Hugging Face cache. The `hf` command
   comes with `requirements.txt`.

   ```bash
   hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca  # Apple target
   hf download Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c   # SM100 target
   ```

4. Run `--check`. The launcher compares the device name and memory literally.
   On a mismatch it names every file in the target directory that pins the
   device and the exact `"hardware"` value to set there.

5. Commit the edited configuration. A campaign launches only from a clean
   `main` checkout, so every input it uses is pinned to a commit. `--check`
   warns when the checkout is not on `main`, has uncommitted changes, or has
   no Codex CLI.

The SM100 target supports two resource modes: `experiment.json` uses a site GPU
lease broker (`resources.mode: broker`, configured via `ENGINETAILOR_GPU_RUN`,
`ENGINETAILOR_BROKER_SOCKET`, and `ENGINETAILOR_BROKER_OWNER`), while
[`experiment-local.json`](targets/qwen3-4b-sm100-b1-bf16-pp4k8k-tg128/experiment-local.json)
uses local file locking (`resources.mode: lock`) for dedicated single-GPU
NVIDIA hosts without `gpu-run`.

Relaunching resumes the same campaign. Changing `--model`, `--effort` or the
budget requires a new `--name`, and `--status` then takes the same `--name`.

</details>

### Optimize your own target

EngineTailor does not optimize a model it cannot already run correctly. You
supply a working baseline and a way to judge correctness. The agents search
for faster implementations, and the acceptance plane checks every candidate
against your baseline.

1. **Bring up the model** on a branch of `main`. Copy
   [`tasks/TEMPLATE.bringup.md`](tasks/TEMPLATE.bringup.md) and work through
   it: environment check, oracle, gate, an independent cross-check against the
   Hugging Face reference, baseline measurement, and profile. You run or
   closely supervise this stage yourself, because agents may not write the
   gate that judges them.
2. **Add the launch inputs** listed below. Use
   `"source": {"kind": "existing", "ref": "main"}` in the configuration.
3. **Review and merge** the change into `main`.
4. **Check and launch** with `bash scripts/optimize.sh --config targets/<target-id>/<name>.json`,
   first with `--check`.
5. **Follow** it with `--status`. Every outcome, including failures, is
   archived. When the budget runs out, qualify and promote the final source as
   described in [TARGET-LIFECYCLE.md](docs/TARGET-LIFECYCLE.md).

<details>
<summary><b>What to prepare</b></summary>

| Item | What it is | Where it goes |
|---|---|---|
| Launch configuration | Schema 2: model repo, revision and manifest hash, device name and memory, workload shape, budget, adapter, Python version, resource mode, question suite, intake. Field reference in [PORTABLE-EXPERIMENTS.md](docs/reproduction/PORTABLE-EXPERIMENTS.md) | `targets/<target-id>/<name>.json` |
| Objective | The metric, its direction, the gain worth accepting, the gate and benchmark commands, and what agents may change. Start from `campaigns/templates/OBJECTIVE.example.md` | `targets/<target-id>/OBJECTIVE.md` |
| Weights | A complete Hugging Face snapshot at the pinned revision, including the tokenizer | Hugging Face cache, or `--snapshot PATH` |
| Environment lock | Exact `name==version` pins for the target's Python | `targets/<target-id>/requirements.lock` |
| Baseline model | An unoptimized, correct forward: the frozen oracle every candidate is compared with | `enginetailor/models/<family>/model.py` |
| Gate | Compares a candidate with the oracle and prints exactly one `GATE PASS` or `GATE FAIL` line. With `--negative-control` it corrupts its own input and must print `CONTROL PASS` | `enginetailor/models/<family>/gate.py` |
| Benchmark | Measures the metric over repeated runs and keeps every sample | `enginetailor/models/<family>/bench.py` |
| Real questions | Prompts in the languages you serve. Original and optimized answers must mean the same | `targets/<target-id>/questions.json` |
| Ecosystem intake | A reviewed survey of existing engines and kernels for this model and device. Format in [ECOSYSTEM-INTAKE.md](docs/ECOSYSTEM-INTAKE.md) | `targets/<target-id>/ecosystem/` |
| Launch adapter | Validates the configuration, checks the device, resolves weights | `targets/<target-id>/adapter.py`, or a reviewed entry in `orchestrate/experiment_adapters/` |
| Semantic runtime | Runs the original and the candidate on the real questions | A runtime entry in `orchestrate/semantic_compare.py` |
| Family manifest | One `MANIFEST` naming the family's gates, frozen oracle functions, protected paths and model loader. The gate registry, guard, change policy, exporter and runtime registry read it; no central table is edited. Copy `enginetailor/models/llama/family.py` | `enginetailor/models/<family>/family.py` |
| Agent access | tmux and a signed-in `codex`, `claude`, or `agy` CLI (or `--agent-profile`) on the machine with the accelerator | Your shell |

Copy from the closest existing target instead of starting empty.
`enginetailor/models/llama/` is the smallest complete model family, and the
two Qwen3 examples show every other item. Their adapters are `mlx_qwen3`
and `cuda_qwen3`.

</details>

<details>
<summary><b>The minimal substrate (<code>base</code>)</b></summary>

`base` is a projection of `main` that keeps the control plane, the acceptance
plane, the shared operators, the recipes and Llama, and drops every other
model family. It shows exactly what a target engine needs. Browse it on the
[`base` branch](https://github.com/qhy991/EngineTailor/tree/base); its README is
[docs/SUBSTRATE.md](docs/SUBSTRATE.md).

Campaigns do not start from `base`. The launcher regenerates `base` locally
on every new launch, but both shipped configurations set
`"source": {"kind": "existing", "ref": "main"}`, so their campaigns start from
`main`, which has the model families they need. To regenerate `base` yourself
and run the CPU rehearsal in a small checkout:

```bash
bash scripts/make_base.sh
git worktree add --detach ../enginetailor-base base
```

Keep `--detach`: `make_base.sh` updates `base` in its own worktree and cannot
while another worktree has the branch checked out.

</details>

<details>
<summary><b>Terms</b></summary>

| Term | Meaning |
|---|---|
| Target | One model, device, precision and workload. Everything is measured against exactly one |
| Oracle | The frozen, unoptimized forward. Candidates are compared with its outputs |
| Gate | The trusted script that decides whether a candidate is correct. Agents cannot edit it |
| Negative control | A gate run on deliberately corrupted output. It must report `CONTROL PASS`, showing the gate catches a real error |
| Campaign | One optimization run on one target: a Manager plans, Workers each run one bounded experiment |
| Acceptance plane | Guard, gate, negative control and paired timing, run independently of the Worker that made the change |
| WIN / ENABLE | A WIN is a correct change that clears the predeclared gain bar on an independent rerun. An ENABLE is a correct, non-regressing change admitted under a predeclared contract, such as a step that later gains build on. It changes the engine but never counts as a WIN |
| `base` | The minimal substrate generated from `main`. Nobody develops on it |
| Intake | The reviewed survey of prior engines and kernels a campaign starts from |
| Recipe | A recorded optimization mechanism or failure, with the conditions under which it held |

</details>

## Repository layout

```text
enginetailor/   engine: shared operators, runtime, kernels, quantization, models/<family>/
orchestrate/    control plane: task contracts, campaign loop, guard, verification, archive, promotion
native/         standalone CUDA operators with build provenance
targets/        target definitions: model, device, workload, objective, real questions
tasks/          task templates for bring-up, optimization and quantization
recipes/        reusable mechanisms and recorded failures, indexed in recipes/INDEX.md
skills/         agent skills, mirrored into .agents/ and .claude/
scripts/        launchers, environment probes, base projection
docs/           guides and design records
```

## Documentation

- [Documentation index](docs/README.md): every guide and design record, ordered by when you need it
- [User guide](docs/USER-GUIDE.md): install, sanity checks, running and benchmarking the engine
- [Humanize executor & agent pools](docs/HUMANIZE-EXECUTOR.md): multi-agent profiles (`codex`/`claude`/`agy`) and bounded `hmz` task flows
- [Mac Studio case studies](#mac-studio)
- [Portable experiments](docs/reproduction/PORTABLE-EXPERIMENTS.md): launch configuration reference
- [Target lifecycle](docs/TARGET-LIFECYCLE.md): how `main`, `base`, campaign and target branches relate
- [AGENTS.md](AGENTS.md): the rules agents follow. Read it before changing the acceptance plane
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)

## Citation

If you use EngineTailor, please cite the DAI '26 paper
([arXiv:2611.37129](https://arxiv.org/abs/2611.37129)):

```bibtex
@inproceedings{qin2026enginetailor,
  title     = {EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization},
  author    = {Qin, Haiyan and Wan, Rui and Han, Jinchen and Zeng, Shulin and Dai, Guohao and Wang, Yu and Kang, Wang},
  booktitle = {Proceedings of the Eighth International Conference on Distributed Artificial Intelligence (DAI '26)},
  address   = {Hong Kong, China},
  year      = {2026}
}

@misc{qin2026enginetailorarXiv,
  title         = {EngineTailor: Minimal Complete Inference Engines for Agent-Driven Optimization},
  author        = {Qin, Haiyan and Wan, Rui and Han, Jinchen and Zeng, Shulin and Dai, Guohao and Wang, Yu and Kang, Wang},
  year          = {2026},
  eprint        = {2611.37129},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  url           = {https://arxiv.org/abs/2611.37129}
}
```

## Acknowledgments

We thank the authors of [SGLang](https://github.com/sgl-project/sglang),
[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM),
[LeRobot](https://github.com/huggingface/lerobot),
[openpi](https://github.com/Physical-Intelligence/openpi),
[Transformers](https://github.com/huggingface/transformers), Open Oasis,
[h3.c](https://github.com/antirez/h3.c), [oMLX](https://github.com/jundot/omlx),
[MLX](https://github.com/ml-explore/mlx) and [MLX-VLM](https://github.com/Blaizzy/mlx-vlm).
[NOTICE](NOTICE) identifies the reused code, bundled data, original authors
and licenses. The CUDA kernels also use [CUTLASS](https://github.com/NVIDIA/cutlass)
headers at build time.

## License

EngineTailor is licensed under the [Apache License, Version 2.0](LICENSE).
Third-party material retains its [original terms](NOTICE). Check the model
and dataset licenses separately before using or redistributing them.
