---
id:          zeros-like-preserve-format-keeps-stride-permutation
op:          kv-cache
technique:   layout-allocation
bottleneck:  numerics-acceptance
hardware:    any (PyTorch semantics; measured on sm_100 / SM100, torch 2.11)
regime:      deleting an upstream `.contiguous()` whose result is also used to SHAPE a persistent allocation via `zeros_like` / `empty_like` / `ones_like`
verdict:     ANTI
effect:      Eliding a `.contiguous()` is a local, provably bit-identical copy deletion -- but if the elided tensor also feeds a `*_like` allocator, the allocation SILENTLY changes layout. `torch.zeros_like` defaults to `memory_format=torch.preserve_format`, which preserves the stride PERMUTATION and re-densifies; it does NOT fall back to contiguous for a non-dense input. Measured on Oasis-500M's temporal K/V cache: dense `v` stride [32768,2048,64,1] -> `zeros_like` [32768,2048,64,1] contiguous; strided chunk view `v` stride [3072,64,442368,1] -> `zeros_like` **[1024,64,147456,1]**, `is_contiguous()` **False**. The cache silently became T-major, in a buffer two captured CUDA graphs hold baked pointers into
evidence:    runs/oasis-residual-launch-config-and-copy-elision/evidence/{copy-exactness.json,arm-audit.json}; enginetailor.models.oasis.gate 200f GATE PASS rel-L2 0.000e+00 on all four arms
source:      task/oasis-residual-launch-config-and-copy-elision
date:        2026-08-02
model-scope: any engine with a persistent K/V or activation cache allocated from a live tensor by `*_like`, where an optimization removes a `.contiguous()` upstream of that allocation
preconditions: the elided tensor is BOTH copied from AND used to shape a persistent allocation; the allocation is long-lived (cache, graph-captured buffer, workspace) rather than per-call scratch
failure-modes: probing only the degenerate shape -- at T=1 the permutation collapses and `zeros_like` DOES return contiguous ([1024,64,64,1]), so an incremental-body-only probe reports the lever CLEAN and the defect appears only at the fill/prefill shape; and trusting `torch.equal` alone, which stays True because the layout change is semantically invisible until a downstream kernel's performance or capture assumptions depend on it
supersedes:
transfer:
---

The elision is right. The allocator is the trap.

## What happened

`oasis_context.py` had `q, k, v = map(lambda t: t.contiguous(), (q, k, v))`.
Only `v` actually launched a copy — `q` and `k` arrive contiguous from the fused
rope kernel, and `v` is the third `.chunk(3, dim=-1)` of a fused `to_qkv` output,
so it carries a row pitch of 3072 over 64 elements.

Deleting that `.contiguous()` is worth **0.490 ms/frame (1.74%)** and is
bit-identical three ways: the scatter into the cache is `torch.equal` from the
strided view (9.575 µs vs 22.624), SDPA accepts the raw pitch-3072 view firing
the **identical kernel**, and the full 200-frame rollout produces `torch.equal`
latents at max |Δ| 0.000e+00.

But the same `v` is the argument to the cache allocator:

```python
def ensure(self, k, v):
    ...
    self.K = torch.zeros_like(k)
    self.V = torch.zeros_like(v)      # <-- shapes a PERSISTENT buffer from a live tensor
```

## The measurement

| | `v.stride()` | `zeros_like(v).stride()` | `is_contiguous()` |
|---|---|---|---|
| `fill` incumbent (dense `v`) | `[32768, 2048, 64, 1]` | `[32768, 2048, 64, 1]` | True |
| `fill` elided (strided `v`) | `[3072, 64, 442368, 1]` | **`[1024, 64, 147456, 1]`** | **False** |
| `incr` elided (strided `v`) | `[3072, 64, 64, 1]` | `[1024, 64, 64, 1]` | True |

`preserve_format` is documented as preserving the format of the input; the part
that bites is that for a **non-dense** input it does not degrade to
`contiguous_format` — it keeps the *permutation implied by the strides* and
re-densifies against it. The result is a legal, dense, **differently-ordered**
buffer.

Confirmed in the engine, not only standalone: the arms carrying the elision
report `cache V stride [1024, 64, 147456, 1]`, `contiguous False`, while the
incumbent arms report `[32768, 2048, 64, 1]`, contiguous.

## Why it matters even though every gate passes

Nothing here is *observably* wrong: rel-L2 is 0.000e+00 over 200 frames and the
arm is 1.74% faster. The reasons to refuse it anyway are structural, and they are
the transferable part:

1. Both captured CUDA graph bodies bake pointers into that buffer.
2. The incremental body reads all of `V` through SDPA on **every DDIM step**, so
   the layout is on the hot path forever after.
3. `ensure`'s reuse test keys on **`k`'s** shape alone, so nothing would ever
   reallocate the buffer to correct it.

A 1.74% lever does not buy a silent permanent layout change to a graph-captured
persistent buffer.

## The rule

When you delete a `.contiguous()`, ask **what else consumes that tensor**. If the
answer includes a `*_like` allocator, either:

- pass `memory_format=torch.contiguous_format` explicitly at the allocation (one
  line, makes the elision a pure copy deletion), or
- adjudicate the new layout deliberately as its own change, with its own
  measurement.

Do not let an allocator inherit a layout decision from an optimization that was
only ever reasoned about as a copy deletion.

**And probe the widest shape.** At `T=1` the permutation is degenerate and
`zeros_like` returns contiguous. A probe that only exercised the incremental body
would have reported this lever completely clean.
