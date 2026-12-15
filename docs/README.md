# Documentation

Start with the [repository README](../README.md). It covers installation and
the three ways to use EngineTailor. The pages below go deeper, ordered from
what a new user needs first to what a contributor needs later.

## Use EngineTailor

| Page | Read it when |
|---|---|
| [User guide](USER-GUIDE.md) | You want the full set of commands: install, sanity checks, running the engine, benchmarking |
| [Port an optimization](PORT-AN-OPTIMIZATION.md) | Trace an Inkling change into ApxInf or plan a port to SGLang or vLLM |
| [Minimal substrate](SUBSTRATE.md) | You are starting a new target from `base`. This page becomes `base`'s own README |
| [Portable experiments](reproduction/PORTABLE-EXPERIMENTS.md) | You are writing `experiment.json` for a target. Field reference for the launcher |
| [Prepare a workload](reproduction/PREPARE-WORKLOAD.md) ([中文](reproduction/PREPARE-WORKLOAD.zh-CN.md)) | You are writing the real questions and acceptance rules for a target |
| [Target lifecycle](TARGET-LIFECYCLE.md) | You want to know how `main`, `base`, campaign, task, and target branches relate |
| [Target delivery](TARGET-DELIVERY.md) | A campaign finished and you want a deployable engine |
| [Engine export](ENGINE-EXPORT.md) | You want a standalone single-model runtime with an OpenAI-compatible server |
| [Benchmark methodology](BENCHMARK-METHODOLOGY.md) | You want to compare against SGLang or vLLM fairly |

Hardware-specific setup: [Apple MLX/Metal](MLX-METAL.md),
[Jetson Orin with Pi0.5](ENV-orin-pi05.md),
[RTX 5070 with FlashInfer](ENV-rtx5070-flashinfer-gdn.md),
[Qwen3 on SM103](reproduction/QWEN3-SM103.md),
[Mac optimization](reproduction/MAC-OPTIMIZATION.md).

## Mac Studio case studies

| Experiment | What you can inspect |
|---|---|
| [Inkling-2-Mini](cases/INKLING2-M5ULTRA.md) | Long-context generation, the MLX/Metal engine and its output checks |
| [Qwen4-35B-A3B-FP8](cases/QWEN4-M5ULTRA.md) | Historical comparison of sparse attention fusion, not a shipped engine |
| [MiniMax-H3](cases/MINIMAX-H3-M5ULTRA.md) | C/Metal weight loading and byte comparisons for short and long shots |

## Understand the design

| Page | Topic |
|---|---|
| [Philosophy](PHILOSOPHY.md) | Why one engine per target, and why the gate is sacred |
| [Architecture](ARCHITECTURE.md) | How a target engine is organized |
| [Walkthrough](WALKTHROUGH.md) | The technical story, step by step |
| [Task contract](TASK-CONTRACT.md) and [task intents](TASK-INTENTS.md) | What a task declares and what the dispatcher enforces |
| [Operator task design](OPERATOR-TASK-DESIGN.md) | How to write a bounded operator or layer task |
| [Agent optimization](AGENT-OPTIMIZATION.md) | How the Manager plans experiments and reads feedback |
| [Evidence-driven evolution](EVIDENCE-DRIVEN-EVOLUTION.md) | How the verified best advances and how handoffs are recorded |
| [Ecosystem intake](ECOSYSTEM-INTAKE.md) | How upstream engines and kernels are surveyed before a campaign |
| [Experiment protocol](EXPERIMENT.md) | The research protocol behind the paper's measurements |
| [Hashing](HASHING.md) and [naming](NAMING.md) | Conventions used across the control plane |

## Design records

These pages record specific decisions, past refactors, and per-target
studies. They explain why the code looks the way it does. You do not need
them to run EngineTailor.

[Archive policy](ARCHIVE.md),
[calibration](CALIBRATION.md),
[cross-engine transfer](CROSS-ENGINE-TRANSFER.md),
[formalization](FORMALIZATION.md),
[library vs source fusion](library-source-fusion.md),
[metric contract](METRIC-CONTRACT.md),
[optimization floor checklist](OPTIMIZATION-FLOOR-checklist.md),
[native engine floor checklist](NATIVE-ENGINE-FLOOR-checklist.md),
[quality evaluation](QUALITY-EVAL.md),
[SGLang end-to-end optimization](SGLANG-E2E-OPTIMIZATION.md),
[engine platform north star](ENGINETAILOR-ENGINE-PLATFORM.md),
[target engine migration](TARGET-ENGINE-MIGRATION.md),
[Humanize executor](HUMANIZE-EXECUTOR.md),
[Metal optimization program](METAL-OPTIMIZATION-PROGRAM.md),
[agent text evaluation](AGENT-TEXT-EVALUATION.md),
[M4 real-question gate](QWEN3-M4-REALQA-GATE.md),
[M4 real-question adapter](QWEN3-M4-REALQA-PUBLIC.md),
[Llama target design](LLAMA-TARGET-DESIGN.md),
[Llama target implementation](LLAMA-TARGET-IMPLEMENTATION.md),
[model organization refactor](REFACTOR-COMPLETION.md),
[model runtime refactor](MODEL-RUNTIME-REFACTOR.md),
[action rollout refactor](ACTION-ROLLOUT-REFACTOR.md).
Eight pages are written in Chinese:
[agent text evaluation](AGENT-TEXT-EVALUATION.md),
[Llama target design](LLAMA-TARGET-DESIGN.md),
[model organization refactor](REFACTOR-COMPLETION.md),
[Llama target implementation](LLAMA-TARGET-IMPLEMENTATION.md),
[model runtime refactor](MODEL-RUNTIME-REFACTOR.md),
[action rollout refactor](ACTION-ROLLOUT-REFACTOR.md),
[megakernel model-optimization thesis](MEGAKERNEL-AS-MODEL-OPTIMIZATION-THESIS.md) and
[experience-grounded manager direction coverage](EXPERIENCE-GROUNDED-MANAGER-DIRECTION-COVERAGE.md).
