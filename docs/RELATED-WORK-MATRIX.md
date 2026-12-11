# Related-work positioning matrix

This matrix is the evidence boundary behind the submission-length Related Work
section. It is organized by comparison coordinates that reappear in EngineTailor's
method rather than by generic topic similarity.

## Paper position

- **Research question:** When should an agent-proposed optimization become the
  next trusted state of an existing lightweight inference engine?
- **Evolution object:** The external inference-engine repository, not the
  agent policy, model parameters, or acceptance policy.
- **Starting condition:** A working, versioned engine with an oracle and
  harness, rather than a greenfield workspace.
- **Acceptance authority:** A guarded, calibrated, target-local dynamic gate
  plus independent pre-merge re-verification.
- **Persistent state:** Chronological evidence, runnable variants, and
  conditional recipes.
- **Evidence boundary:** Autonomy is supported by the pre-registered
  Qwen3-4B/SM100 campaign. Edge cells broaden performance and external validity.
  Cross-target transfer is observational re-qualification, not a causal
  search-efficiency result.

## Comparison matrix

| Work or route | Research object and starting condition | Search and persistence | Correctness or acceptance | Reported evidence | Relation to EngineTailor |
| --- | --- | --- | --- | --- | --- |
| [VibeServe](https://arxiv.org/abs/2605.06068) | Complete serving runtime synthesized from target artifacts in a greenfield workspace | Outer planner; fresh Implementer, Judge, and Evaluator; Git checkpoints, issues, long-term memory, and skills | User checker and reference are mounted read-only; an Accuracy Judge also inspects reward-hacking patterns | Six model, workload, and hardware scenarios on an SM90 GPU, L4, and M3 Pro | Closest serving-system work. EngineTailor changes the lifecycle question from target-runtime synthesis to guarded transitions of an existing engine repository. Multi-agent roles, Git state, and an independent judge are shared mechanisms, not EngineTailor novelty. |
| [Glia](https://arxiv.org/abs/2510.27176) | Interpretable systems mechanisms and policies | Agents specialize in reasoning, experimentation, and analysis | Empirical evaluation framework scores generated policies | LLM request routing, scheduling, autoscaling, and other networked-systems problems | Closest multi-agent systems-design route; its primary output is a policy or heuristic rather than a persistent inference-engine repository. |
| [Engram](https://arxiv.org/abs/2603.21321) | Long-horizon system-heuristic design | Sequence of fresh agents; persistent Archive of code, logs, and results plus a Research Digest | Task benchmark evaluates each heuristic | Nine systems problems including LLM routing and KV reuse | Closest persistence mechanism. EngineTailor must distinguish itself through the evolution object, protected acceptance authority, executable variant portfolio, and target re-qualification—not merely through fresh agents or persistent memory. |
| [SWE-EVO](https://arxiv.org/abs/2512.18470) and [Git Context Controller](https://arxiv.org/abs/2508.00031) | Long-horizon repository evolution and context management | Multi-file tasks; version-control-inspired checkpoints and handoffs | Comprehensive software tests or SWE-bench tests | Repository-level coding benchmarks | Motivate the capability gap and context problem. They are not inference-performance baselines. |
| [KernelBench](https://arxiv.org/abs/2502.10517), [KernelFoundry](https://arxiv.org/abs/2603.12440), KernelSkill, FlashInfer-Bench, AgentCompile | A kernel, marked code region, or bounded inference module | Prompting, multi-agent iteration, evolutionary search, or compiler-guided generation | Paired correctness and performance harnesses | Kernel and module benchmarks | Directly relevant to agentic performance engineering, but the editable surface and acceptance unit are smaller than a complete engine state. |
| [Self-evolving-agent survey](https://arxiv.org/abs/2507.21046), [SkillRL](https://arxiv.org/abs/2602.08234), [MemEvolve](https://arxiv.org/abs/2512.18746), DGM | Agent policy, skills, memory architecture, or executable agent code | Experience distillation, recursive update, meta-evolution, or code evolution | Downstream agent-task reward or benchmark accuracy | Web, embodied, search, and coding-agent tasks | Establish the modern meaning of self-evolution. EngineTailor uses an external software artifact as the evolution object while keeping orchestration and acceptance outside candidate state. |
| vLLM, SGLang, llama.cpp, Ollama, MLX, FlashInfer, FlashAttention, TVM, Ansor | General serving stacks, local runtimes, kernel libraries, or tensor programs | Hand engineering or bounded autotuning | Framework tests and per-component checks | Datacenter and local inference systems | Supply baselines and reusable implementations. EngineTailor studies which agent-proposed cross-component changes may persist under one target contract. |
| **EngineTailor** | Existing lightweight inference-engine repository specialized to one registered model--device--workload target | Persistent Manager, fresh Workers, isolated worktrees, evidence ledger, runnable variants, conditional recipes | Oracle tamper guard, calibrated target gate, standing broken control, measured win bar, independent re-verification | Pre-registered SM100 autonomy campaign; SM100, RTX 5070, Orin, and M1 Pro performance cells; observational transfer traces | Scoped claim: verified repository-seeded self-evolution and target-local re-qualification, not formal equivalence, universal portability, or a causal reduction in search cost. |

## Baseline implications

- VibeSys is a realized-system comparison under its unchanged HTTP checker and
  benchmark. It is not an equal-budget comparison of agentic search methods.
- Glia and Engram should receive direct qualitative comparison, but their
  policy/heuristic outputs do not make them drop-in engine baselines.
- Kernel-generation systems establish the bounded-scope frontier; they are not
  substitutes for vLLM, SGLang, Ollama, PhyAI, or VibeSys system boards.
- SWE-EVO and Git Context Controller motivate long-horizon difficulty and
  persistence; they do not evaluate inference specialization.

## Claims this matrix does not authorize

- EngineTailor is not the first multi-agent system with fresh roles, persistent memory,
  Git checkpoints, or an independent correctness judge.
- VibeServe also reports results on hardware beyond SM90 GPUs, including a MacBook.
- Passing EngineTailor's dynamic gate is not formal semantic equivalence.
- A transferred optimization that passes one fresh target gate is not
  universally portable.
- The reported transfer traces do not establish lower search cost or higher
  success probability without controlled memory ablations.
