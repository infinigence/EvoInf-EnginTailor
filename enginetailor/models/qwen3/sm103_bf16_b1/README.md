# Qwen3 BF16 / SM103 / one request

This is a code-only extraction, not a GPU-qualified release or a speedup claim.
The Python API supports tiny CPU fixtures; the deployment CLI requires SM103.
Only bias-free, unscaled, full-attention dense Qwen3 with BF16 weights is accepted.

## Read the execution

- `weights.py`: validate checkpoint geometry and pack QKV/gate-up without consuming
  the caller's dictionary. Both Q/K head-norm weights remain explicit.
- `forward.py`: prefill uses three contiguous projection GEMMs, decode uses packed
  QKV. Both preserve the residual/delta stream and selected add-norm arithmetic.
  Static decode writes KV at `idx`, with the original additive position mask.
- `engine.py`: immutable kernel choices, one active standalone request, cache
  storage identity and capacity checks, optional shared CUDA graph capture.
- `generate.py`: greedy generation, EOS handling and pending-token accounting.
- `run.py`: local snapshot/tokenizer only; no registry, legacy model or serving import.

`cache.len` is the only committed length. Static forward never advances it.
Prefill retains the original commitment point before final norm/LM head. A failed
standalone call invalidates its request. Graph output is borrowed and is overwritten
on the next replay; copy it if retaining logits. Requests must stay on their CUDA
stream; closing synchronizes before releasing cache and graph ownership.

```python
from enginetailor.models.qwen3.sm103_bf16_b1 import Binding, Qwen3B1, generate

engine = Qwen3B1.load("/local/qwen3-snapshot", binding=Binding(
    norm="flashinfer", rope="flashinfer", qk="sgl-fused",
    prefill_mlp="flashinfer-swiglu", decode_mlp="flashinfer-swiglu",
    prefill_qk_store=True, decode_graph=True,
))
# generate(engine, prompt_ids, max_new_tokens=64)
```

```bash
python -m enginetailor.models.qwen3.sm103_bf16_b1.run \
  --snapshot /local/qwen3-snapshot --sha256-manifest /local/checkpoint-sha256.json \
  --prompt 'Explain grouped-query attention.'
```

The CLI selects separate Q/K normalization by default; pass `--qk sgl-fused` and
`--prefill-qk-store` explicitly to choose the existing fused implementations.
Bindings never discover a different implementation from environment variables.
Kernel libraries retain their own documented implementation/fallback contracts.
The native SwiGLU binding specifically retains its shared backend's optional-native
fallback behavior; it does not certify that a native artifact was loaded.

## Compatibility boundary

The old model's candidate entrypoints use `target_adapter.py`. Existing BF16,
SDPA, torch-GEMM choices reach this target, including fused prefill QK/RoPE/store
and decode SGL QK. Existing constructor choices and mutable norm/activation
instrumentation remain visible at that boundary. `legacy_reason(model)` explains
why a call instead uses `standalone_b1.py`: FP8, source-fused prefill SwiGLU, non-SDPA
attention, alternative GEMM, or unrecognized activation functions. Those original
implementations are retained, never replaced by narrower BF16 behavior. Batched
and serving orchestration stay with their existing owners; compatible paged
prefill views retain their existing append/decode-attention protocol.

The old constructor still prepares legacy portfolios. The standalone `.load()`
entry owns only this target's weights and does not depend on the old constructor.
No model gate, GPU latency, or target qualification was run for this refactor.

The CLI requires a content-SHA256 inventory covering config, shards and tokenizer
assets; the shared checker is `enginetailor.checkpoint.verify_snapshot`. Llama and Qwen3
share `enginetailor.sequence` for request lifetime and greedy generation, while their
weight layouts and actual forward computations remain model-specific.
