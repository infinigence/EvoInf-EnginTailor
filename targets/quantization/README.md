# Training-free quantization contracts

This directory holds immutable, reviewable inputs for quantization tasks. The
runtime Interface is `enginetailor.quantization`; task contract v3 embeds the file
hashes so a worker cannot silently change either the artifact or the quality
bar after dispatch.

## Contracts

| file | decides |
|---|---|
| quant artifact | source revision, storage format, W/A/KV/compute dtypes, quant scheme and scope, calibration/search provenance |
| quality contract | parity, bounded-loss, or absolute-floor policy and user-selected limits |
| compiled TASK v3 | target, exact benchmark/gate, CUDA or Metal, same-quant oracle, quality oracle, and hardware-only resource policy |

Accepted artifact formats are `awq`, `gptq`, `gguf`, `mlx-packed`,
`fp8-safetensors`, and `derived-ptq`. This is an artifact vocabulary, not an
execution claim. `select_execution_adapter` accepts a pair only when a real
registered in-tree Implementation supports the format, dtype, scheme, platform,
and detected hardware features.

All methods must declare:

```json
{
  "training_free": true,
  "uses_gradients": false,
  "optimizer_steps": 0
}
```

Calibration, activation-statistics collection, scale/zero-point selection,
clipping search, and role/layer search are allowed and recorded. QAT, fine
tuning, backward passes, and optimizer updates are rejected.

## Quality profiles

- `parity`: compare with the exact base-model revision. The repository default
  is relative perplexity increase `<=1.0%` on every pinned slice.
- `bounded`: the user supplies a different maximum drop for this deployment.
- `absolute-floor`: for imported weights whose exact BF16 parent cannot be
  proved; require absolute task-score floors and do not claim BF16 parity.

Teacher-forced top-1 remains the execution gate required by the repository. For
quantization it is not, by itself, a semantic-quality proof. Final admission
joins the same-quant implementation receipt, quality verdict, current hardware
fit, and pinned performance verdict.

## Missing weights

`ensure_artifact_snapshot()` resolves a local `source.path` first. If it is
missing, it calls Hugging Face `snapshot_download` with the artifact's immutable
40-hex commit, downloads only the relevant model/tokenizer files, and returns a
receipt containing every file size/hash plus a manifest hash. Large weights
remain in the external cache and must not be committed.

```bash
# Validate both contracts without loading weights.
python -m enginetailor.quantization validate \
  --artifact targets/quantization/<artifact>.json \
  --quality targets/quantization/<quality>.json

# Resolve locally or download the exact pinned revision and print its receipt.
python -m enginetailor.quantization fetch \
  --artifact targets/quantization/<artifact>.json

# Apply the user quality SLA to a metric JSON artifact.
python -m enginetailor.quantization quality \
  --contract targets/quantization/<quality>.json \
  --observations runs/eval/<slug>/metrics.json
```

See the example files here and [the v3 task template](../../tasks/TEMPLATE.quantization.md).
