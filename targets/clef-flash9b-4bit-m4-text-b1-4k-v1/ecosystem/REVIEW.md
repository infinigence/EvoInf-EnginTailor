# CLEF Flash9B M4 ecosystem review

Reviewed 2026-10-13 by the campaign manager. This review binds source facts and
trial eligibility only; it contains no M4 performance claim.

The target is the exact local `b5adbe2` affine-Q4/group-64 checkpoint, unchanged
BF16 joint head, MLX 0.32.3 stack, one Apple M4 Metal device, serial batch-one
text-only SystemOne decisions, and complete logits/probabilities for inputs of at
most 4096 encoded tokens with truncation disabled.

The earlier M1 Pro retrieval remains within its declared validity window and its
immutable source revisions were rechecked locally. A fresh online open of the
pinned sources was attempted; one GitHub source was reachable while other exact
URLs returned tool cache/access failures. Coverage is therefore `partial`, not
silently promoted to complete. No download or mutable latest-branch claim is
used.

`clef-mlx-stock` is the sole reference implementation. `mlx-core` and
`mlx-vlm` are admitted as the installed execution substrate. The reviewed
EngineTailor transfer package is admitted only for one profile-supported,
bounded source trial; this does not admit its M1 timings or rejected r01-r06.
`mlx-lm` is deferred because switching the loader or normalization semantics
would alter the trusted path. The official BF16 PyTorch model is rejected for
this fixed quantized 16-GiB target.

The current best transfer hypothesis is the same-model per-call dense MLP at
commit `343936c1`, but it may be selected only if fresh M4 preparation shows the
complete 32-layer MLP consumer has material recoverable share. It preserves Q4
storage and performs required BF16 dequantization inside each call. Resident
BF16 weights, unchanged r01-r06, repeated compile/stream variants, the old GDN
b/a packing failure, and the screened MSL recurrence are not eligible substitutes.

The broad snapshot intentionally records serial single-device scheduling,
communication, model-conversion and serving searches as scope-mismatched. The
campaign still must assess local/block/whole-forward MLX graph compilation and
host synchronization separately in optimization coverage; absence of CUDA does
not close those mechanisms.
