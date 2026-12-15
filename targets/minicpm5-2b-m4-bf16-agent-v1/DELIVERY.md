# MiniCPM5 M4 public interface and validation data

This interface selects the accepted MiniCPM candidate in BF16 for
openbmb/MiniCPM5-2B revision f97400052a43d642bbc6e9975e2397e3ae6a6b52 on Apple M4,
16 GiB unified memory, macOS arm64. The accepted implementation has independent
exact-tip source qualification; the generated public entry needs its own
exact-commit M4 qualification. Consult `python run.py status` for that receipt;
these instructions alone do not certify public hardware qualification.

Prepare the pinned Python3.14 environment from the included dependency lock and
supply a complete local snapshot whose directory binds the revision. No weights
are included or downloaded by the public entry. Use `python run.py check
--snapshot /path/to/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52` to check
hardware, environment and checkpoint contents. The entry owns the common Metal
lock; do not put another lock runner around it.

`python run.py infer --snapshot <snapshot> --prompt '请用三句话解释缓存的作用。'`
uses the single selected candidate implementation. The interface preserves
original BF16, native checkpoint messages/chat template, greedy non-thinking,
context4096, output256 and checkpoint EOS. `--questions` accepts the declared
sixteen-case bilingual real-question suite, including native tool declarations
and full multi-turn history. Generated tool calls are returned as native XML;
they are never executed. `--output /outside/target/answers.json` writes complete
text, raw text, prompt/output IDs, finish reasons and generation/checkpoint data.
Other precision, hardware, batch or generation modes fail explicitly.

Numerical validation and fixed-trajectory benchmarking require the experiment's
original reference JSON as external data. It is deliberately absent from this
source-only deployment. Obtain the unchanged artifact from the EngineTailor main
campaign archive, then set:

```
export ENGINETAILOR_MINICPM_REFERENCE_CORPUS=/path/to/minicpm5-m4-agent-18h/reference/oracle.json
python run.py gate --snapshot <snapshot>
python run.py control --snapshot <snapshot>
python run.py bench --snapshot <snapshot>
```

The exact trusted corpus SHA256 is
490237f1d57776d0a4f3f02b50316999eb884dd6010add899fec7c62f1fd04f0.
The adapter configures only this raw data location; unchanged protected scorer,
reference teacher forcing, per-language>=98% thresholds, negative control,
suite/template/checkpoint binding and benchmark implementation remain in use.
Missing or changed data is rejected. No model source is imported from the
research checkout. Ordinary inference/check needs only this source and weights.
Benchmark reports five repeats, fresh KV per real request and equal-category
geometric mean synchronized end-to-end latency; TTFT/decode/peak are separate.

Qualification compares complete answers against the experiment's frozen originals
outside this tree. It records a hash-bound receipt and exact-commit Git note on
main. Fetch `refs/notes/enginetailor-target-qualification` with the target branch
to retain status when cloning. Read the repository LICENSE/NOTICE and the pinned
upstream MLX/MLX-LM/Transformers dependency licenses; model weight licensing remains
the checkpoint provider's license. No external-engine parity, changed-precision
quality, speculative decoding or B>1 serving support is implied.

THIRD-PARTY-NOTICES.md identifies the fixed OpenBMB checkpoint's Apache-2.0
declaration and the retained exact MLX, MLX-LM, Transformers, PyTorch and
Safetensors wheel license/notice files. The source projection also includes the
repository's full Apache-2.0 text so NOTICE references remain usable offline.
