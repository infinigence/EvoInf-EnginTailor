# Paper-to-code map

Paper: [*EngineTailor: Minimal Complete Inference Engines for Agent-Driven
Optimization*](https://arxiv.org/abs/2611.37129), DAI 2026
([arXiv:2611.37129](https://arxiv.org/abs/2611.37129)).

This release is derived from the last stable paper-era `main`
snapshot, commit `89b4f3358966dca1772fbe493044e1e5ef28223d` (2026-10-14).
Later research is outside this release.

| Paper element | Primary code |
|---|---|
| Minimal-complete target abstraction | `enginetailor/engine_plan.py`, `enginetailor/substrate.py`, `enginetailor/models/` |
| Manager and Worker campaign lifecycle | `orchestrate/`, `orchestrate/campaign/` |
| Protected correctness and performance gate | `orchestrate/acceptance_runner.py`, target `gate*.py` and `bench*.py` |
| Shared substrate and conditional recipes | `recipes/` |
| Qwen3-4B on SM100 | `enginetailor/models/qwen3/`, `enginetailor/kernels/`, `native/` |
| Llama-3.1-8B on SM100 | `enginetailor/models/llama/` |
| Oasis-500M on SM100 | `enginetailor/models/oasis/` |
| Qwen3.5-2B on RTX 5070 | `enginetailor/models/qwen35/`, `enginetailor/ops/gdn.py` |
| Pi0.5 on Jetson AGX Orin | `enginetailor/models/pi05/`, `enginetailor/backends/pi05_*` |
| Wall-OSS-0.5 on Jetson AGX Thor | `enginetailor/models/walloss/`, `enginetailor/ops/walloss_rmsnorm.py` |
| Qwen3-0.6B on Apple M1 Pro | `enginetailor/models/mlx/` |

## Evidence boundary

The code, workload definitions, gates, and selected recipes are included.
Model weights, private run ledgers, later research, and unrelated experimental
lanes are not. Recipes and docs cite run and campaign records (`runs/<slug>/`,
`campaigns/<name>/`) as provenance; only the inputs that tracked code reads by
path are distributed.

Device-specific results must be reproduced on the declared hardware. A source
checkout alone is not a performance claim or a hardware qualification.

