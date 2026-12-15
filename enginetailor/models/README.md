# Model implementations

Paper targets:

- `qwen3`: Qwen3-4B on SM100 and Qwen3-0.6B consumers
- `llama`: Llama-3.1-8B on SM100
- `oasis`: Oasis-500M on SM100
- `qwen35`: Qwen3.5-2B workloads
- `pi05`: Pi0.5 on Jetson AGX Orin
- `walloss`: Wall-OSS-0.5 on Jetson AGX Thor
- `mlx`: Apple M-series execution

Additional Metal implementations:

- `clef_flash`: CLEF-Flash 9B with M1 Pro and M4 execution paths
- `inkling2`: Inkling-2 native inference and verification
- `minimax_h3`: MiniMax-H3 native Metal engine

`main` retains every registered family. The generated bases are smaller
starting points, not the support list. Register new families with their
implementation and verification inputs. Keep raw trials and weights outside Git.

## Registration

Each family directory ships a `family.py` that exports one module-level
`MANIFEST` (a `FamilyManifest` from `enginetailor.models._manifest`). It is the
single place a family declares what the control plane otherwise hard-codes:

- `gates`: the family's acceptance-gate modules and their `GateCapability`
  (precision, allowed flags, control invocation).
- `oracles`: the frozen oracle functions per guarded module (the guard spec).
- `protected_paths`: extra whole-file protected paths for the change policy.
- `model_family`: the Runtime Host registry name and its `module:attribute`
  loader.
- `exporter_profiles`: reviewed source closures, only for exportable families.

The gate registry, oracle guard, change policy, exporter and runtime registry
all read these manifests instead of a central table, so adding a model family
plus its `targets/<id>/` needs no edit to any `orchestrate/` table. Importing a
manifest must stay dependency-light: it never imports torch or mlx. An
unclaimed `enginetailor/models/<lane>/model*.py`, or a gate module absent from
the registry, still fails closed.
