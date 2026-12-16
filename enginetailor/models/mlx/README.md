# MLX / Metal target

This adapter runs the pinned Qwen3-0.6B snapshot through public `mlx-lm` model
and cache APIs. The independent PyTorch Qwen3 path remains the reference.
It is an Apple Metal target, not the SM103 CUDA engine.

## Choose an entry point

| Purpose | Entry point | Selection |
| --- | --- | --- |
| Reproduce the Qwen3 M4 launch preset | `gate_questions.py` | Use the preset’s `fusion` selection and frozen bilingual suite. |
| Check the standalone M4 delivery | `gate_m4.py`, `bench_m4.py` | The M4 package has its own imports. Its registered gate accepts `public` and `fusion`. |
| Measure decode for a research variant | `bench.py` | See `DEFAULT_MLX_VARIANT` in `variants.py`. A benchmark alone cannot qualify a variant. |
| Compare an accepted product with a candidate | `bench_product_ab.py` | Arm A uses an accepted implementation. Arm B may carry external candidate provenance. |

The runner also exposes historical experiments for replay. Check each
verdict in `variants.py` before using a name from the parser. In particular,
`attention-kv` reserves a worker module that the public checkout does not
supply. `family.py` limits the choices that a registered gate can accept.

## Source map

| Source | Responsibility |
| --- | --- |
| `contracts.py` | Immutable workload, snapshot identity, agreement and timing results |
| `snapshot.py` | Immutable revision/content checks, BF16 storage validation and tokenizer loading |
| `variants.py` | Existing candidate declarations, verdicts and the single shared registry |
| `runtime.py` | One session's cache, chunked prefill, raw lazy logits and synchronized top-1 |
| `runner.py` | Model load/close, per-instance candidate installation/restore, arithmetic seams and trusted evaluation/measurement functions |
| `candidate_*.py` | Specific candidate implementations and their installation protocol |
| `gate.py`, `bench.py`, `profile.py` | Quality, timed execution and diagnostic entry points |

Existing imports from `runner` remain available. Reexports reference the same
classes, functions and mutable registry objects; there is no copied portfolio
or second execution algorithm. Candidate installation still resolves helpers
from `runner`, and `MlxRunner.new_session()` still resolves its public
`MlxSession` binding. Snapshot helpers and immutable contract constants are
owned by their dedicated modules. Rebinding a copied constant or private helper
on `runner` does not patch its new owner; instrumentation of those internals
should use `snapshot`, `contracts` or `variants` directly. Existing in-repository
runner installation/import hooks and in-place registry edits remain supported.

A runner owns the loaded model and private-class restore stack. Each session
owns a fresh cache; prefill evaluates preceding chunks cache-only and leaves
final logits lazy. `top1` evaluates the prediction and cache, synchronizes,
then reads the scalar. Benchmark timing and teacher-forced trajectories remain
in their original functions. Importing these modules does not import MLX or
load a model.

The default and all historical variant verdicts are preserved. This source
reorganization has CPU/fake contract coverage only; it does not establish new
Metal correctness or performance qualification. Run the existing gate and
bench in the pinned target environment when qualification is required.
