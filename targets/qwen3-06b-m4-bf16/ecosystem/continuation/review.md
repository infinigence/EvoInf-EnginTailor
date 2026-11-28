# M4 BF16 continuation discovery review — 2026-10-03

Exact tuple and dependency versions match the first campaign. Online discovery
was refreshed against the official MLX and MLX-LM repositories, with coverage
recorded as partial, not an exhaustive search of every inference project.
Reuse is restricted to the already installed MLX 0.31.2 / MLX-LM 0.31.3 stack;
current documentation or upstream main does not authorize a package upgrade.

Reviewed primary sources:

- https://raw.githubusercontent.com/ml-explore/mlx/68cf2fddd8de5edd8ab3d926391772b2e2cedad8/docs/src/usage/compile.rst
- https://raw.githubusercontent.com/ml-explore/mlx-lm/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd/mlx_lm/models/qwen3.py
- https://ml-explore.github.io/mlx/build/html/usage/compile.html
- https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/models/cache.py
- https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/generate.py

MLX is admitted for bounded compiler, graph and Metal consumer trials; MLX-LM
is admitted as the pinned model/cache implementation to reuse and inspect.
Neither admission is a measured win. Preserve BF16 arithmetic and current state
inputs; captured Python state, changing shapes and graph retention are risks.
Check actual installed APIs before using claims from newer documentation.

Runtime, compiler, scheduler, memory, kernel/DSL, quantization, model and
benchmark mechanisms were considered within these two projects. Single-device
communication is out of scope. Quantization, speculative generation and
multi-request scheduling alter this target's precision/execution contract and
are excluded from this continuation. External CUDA engines require another
hardware target; their advertised performance is not evidence for M4.

The previous six rejected source directions and all archived recipes remain
binding negative evidence. In particular, do not retry wider attention merely
because it was close to 1%, and do not infer a usable speedup from the diagnostic
host/control share. New source dispatch requires fresh measured consumer
evidence plus a source-distinct mechanism. Decoder-block construction is a
discovery hypothesis only; dynamic KV shape and mask behavior may defeat it.
