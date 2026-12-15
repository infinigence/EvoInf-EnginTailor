# d3-lite on Apple GPUs (MLX)

[vllm-sr/d3-lite](https://huggingface.co/vllm-sr/d3-lite) is a 0.85B decision
model on the Qwen3.5-0.8B backbone: 18 Gated DeltaNet layers, 6 non-causal full
attention layers, and an FP32 readout over 255 option codes at the last
position. One request is one forward pass. There is no decode and no cache.
This package runs the text path. The vision tower is not loaded.

The executor, oracle, workload, gate and promoted point come from Graft's
rule-layer and layer-5 runs on the Apple M1 Pro (2026-10-22/23,
`graft@2e54f7f`). This port gives byte-identical probabilities to Graft's
receipts on all 48 gate cases for the oracle, stock and the promoted point.

## Files

| File | Role |
| --- | --- |
| `engine.py` | `load`, `Arm(model, options)`, `arm.probabilities(ids, count)`; `PROMOTED` |
| `kernels.py`, `native/` | ApxInf GDN recurrence, causal conv and half-split RoPE (Apache-2.0, pin `f140b11`), and Graft's `gdn_fused_prep`; every source is pinned by SHA-256 |
| `vendor/mlx_lm_gated_delta.py` | mlx-lm 0.31.3 GDN kernel (MIT), byte-identical body |
| `collect.py` | one execution over the gate or timing set, writes `probs.json` |
| `gate.py` | R1 decisions, R2 drift, R3 sanity against the FP32 oracle with stock as the anchor |
| `bench.py` | paired ABBA/BAAB timing with an optional A/A twin, `rank_stats.timing_verdict` |
| `testdata/workload.json` | 48 real prompts in 4 length buckets (150, 400, 1000, 2400 tokens), 8 timing cases |

## Options

Absent keys take the first value.

| Key | Values |
| --- | --- |
| `gdn_core` | `stock` (mlx-lm kernel), `apxinf_four_values`, `apxinf_eight_lanes` |
| `conv1d` | `stock`, `apxinf` |
| `rope` | `stock`, `apxinf` |
| `gemm_dtype` | `bf16`, `f16` (F16 weight copies of the projections) |
| `compile` | `none`, `layer`, `model` |
| `gdn_block` | `separate`, `fused_prep` (needs `conv1d=apxinf`) |

`PROMOTED` is `gdn_core=apxinf_eight_lanes`, `conv1d=apxinf`, `rope=apxinf`,
`gemm_dtype=f16`, `compile=model`, `gdn_block=fused_prep`.

## Commands

Every model process must hold both Metal locks.

```bash
L="python -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock --lock ~/.cache/enginetailor/metal-measure.lock --"
$L python -m enginetailor.models.d3lite.collect --set gate --model $D3 --out runs/oracle --options '{}' --oracle
$L python -m enginetailor.models.d3lite.collect --set gate --model $D3 --out runs/stock --options '{}' --repeat 2
$L python -m enginetailor.models.d3lite.collect --set gate --model $D3 --out runs/promoted --options promoted --repeat 2
python -m enginetailor.models.d3lite.gate --oracle runs/oracle --stock runs/stock --candidate runs/promoted --out gate.json
$L python -m enginetailor.models.d3lite.bench --model $D3 --out runs/bench --candidate promoted --twin
```

## Limits

- The workload is the checkpoint README's quickstart request and local
  documents, not the public Jev Decision Index suite. The gate holds for these
  prompts only.
- The stock GDN q/k l2norm follows the official model's epsilon on the sum of
  squares, not mlx-lm's epsilon on the mean (up to 7e-4 in the probabilities).
- The gate is Graft's COMPOSITION 8.6 rule. It is not yet a registered
  EngineTailor task gate.
- The process memory limit is 8 GiB of MLX memory with a 1 GiB cache.
