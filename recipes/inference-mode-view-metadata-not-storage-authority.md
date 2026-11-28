---
id:          inference-mode-view-metadata-not-storage-authority
op:          e2e.pipeline
technique:   storage-alias-validation
bottleneck:  capture-incompatibility
hardware:    any (PyTorch semantics; observed with torch 2.11 on sm_100 / SM100)
regime:      inference-mode graph paths using zero-copy metadata views
verdict:     ANTI
effect:      normal -> inference_mode changed `_base is original` true -> false and `_is_view()` true -> false while data/storage pointers, offset, nbytes, layout, bytes, and shared mutation stayed identical; a Qwen B16 candidate warm aborted before its first fused call and produced no e2e metric
evidence:    production B16/B32 storage/view and A,A,B,B,C,C gate PASS; terminal real-model warm STOP in runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/RESULT.md and evidence/evidence/inference-mode-view-alias-adjudication.md
source:      runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3
date:        2026-08-11
model-scope: any PyTorch inference path that validates zero-copy tensor aliases
preconditions: an alias guard executes under torch.inference_mode() or otherwise relies on private autograd view-tracking metadata
failure-modes: accepting data_ptr alone even though offset/span/layout can differ; checking storage identity without byte identity before mutation; proving metadata but not observing shared mutation; treating this validation rule as evidence that a downstream kernel is correct or fast
---

## Mechanism

`Tensor._base` and `Tensor._is_view()` describe PyTorch's private view-tracking
state; they are not storage ownership. In the pinned PyTorch 2.11 build, a
contiguous `view()` normally reported `_base is original` and `_is_view()` true,
but the same operation inside `torch.inference_mode()` reported `_base is None`
and `_is_view()` false. The view still addressed exactly the same storage and
mutations remained visible through both tensor objects.

Making those private fields an acceptance guard therefore creates a false
capture/integration failure precisely in the inference context where the guard
is intended to protect a zero-copy path.

## Transfer rule

Prove the actual storage contract from public observable facts:

1. identical `data_ptr()` and `untyped_storage().data_ptr()`;
2. identical `storage_offset()` and logical `nbytes`/span;
3. the required shape, stride, dtype, device, and contiguity;
4. full byte identity immediately before the consumer mutation; and
5. the expected mutation observed through both tensor handles.

Also prove that constructing the view performs no allocation, copy, adapter, or
device kernel when that is part of the optimization contract. A data pointer by
itself is insufficient, and storage identity does not waive downstream
correctness, graph replay, performance, or end-to-end gates.

## Deciding instance

Qwen3.5-122B-A10B-FP8 on SM100 passed the exact checkpoint-backed B16/B32
storage/view contract and production `A,A,B,B,C,C` CUDA-graph replay. The first
full-model B16 candidate warm then failed before any fused call solely because
its guard additionally required `_base`. The task's no-retry rule made that
failure a verified STOP, so this recipe prevents the validation error; it does
not claim that the archived runtime candidate would have passed paired timing
or the unchanged FP8 gate.

V4 transferred the rule on the same target with a stricter selective proof:
B16/B32 public pointer, storage, offset/span, layout, full bytes, shared
mutation, allocator/copy evidence, all 96 exact weights, and captured
`A,A,B,B,C,C` were green while `_base is None` and `_is_view()` was false. The
later one-load product process exited abruptly before its first durable graph
report, so this transfer strengthens only the alias-validation rule; it adds no
product performance or correctness conclusion. Evidence:
`runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/RESULT.md`.
