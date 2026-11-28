---
id: graph-replayed-autocast-weight-casts
op: gemm.projection
technique: weight-fusion
bottleneck: memory-bandwidth
hardware: sm_100 (SM100)
regime: any fp32 checkpoint executed under torch.autocast, batch class irrelevant, worst under CUDA graph replay
verdict: WIN
effect: Oasis-500M DiT saturated forward — 300 of 432 `float16_copy_kernel` launches deleted, 15.833 -> 4.967 ms/frame in that kernel group (~10.5 ms/frame, 4.7% of a 222.38 ms/frame captured region); bit-identical (gate rel-L2 0.000e+00)
evidence: enginetailor.models.oasis.gate GATE PASS rel-L2 0.000e+00 / cosine 1.000000, CONTROL PASS convicts at 6.700e-01; runs/oasis-pointwise-kernel-count-floor/evidence/kernels-graph-{baseline,candA}.json; re-verified from scratch in runs/oasis-pointwise-guard-clean-redelivery/evidence/{gate.log,kernels.json} (float16_copy_kernel 432/fwd @ 15.814 ms/frame -> out of the top-18 at <3.19 ms/frame)
source: task/oasis-pointwise-kernel-count-floor
date: 2026-08-01
model-scope: any
preconditions: checkpoint parameters are fp32 while autocast runs the GEMMs in a lower precision; the consuming module reads its weight through ordinary attribute lookup (nn.Linear/nn.Conv2d do); enough spare VRAM for a second, half-width copy of the weights
failure-modes: replacing the Parameter itself changes `named_parameters()` and will (correctly) trip a "weights untouched" gate stage — shadow the instance `__dict__` instead; a module that reads `self._parameters['weight']` directly, or that is later `.to()`-ed / re-materialized, will not see the shadow; the shadow must outlive any captured graph that baked its pointer
transfer: complements host-constant-hoist-unblocks-denoise-capture — same instance-attribute-shadow seam, but the constant being hoisted is the WEIGHT CAST rather than a helper library's table
---

# An fp32 checkpoint under autocast pays for its own weights every forward

## Mechanism

`torch.autocast` casts fp32 weights to fp16/bf16 on entry to every autocast-listed
op. It has a cache for exactly this, but the cache is **per autocast context** —
`autocast.__exit__` clears it when nesting returns to zero. A denoise/rollout
loop that wraps each forward in its own `with autocast(...)` therefore re-casts
the entire model once per forward.

CUDA graph replay does not fix this; it *freezes* it. Capture records the casts
issued during the capture pass, and replay re-issues them forever. So the cost
survives precisely the optimization that was supposed to remove per-call
overhead, and it survives invisibly: the kernels are inside the graph, so a
host-side launch count or a `wall - GPU busy` ledger shows nothing.

The size is easy to predict and worth predicting before writing any code:

    bytes/forward = 6 * (fp32 parameter bytes)      # 4 read + 2 written

For Oasis-500M's 607.9M fp32 parameters that is 3.6 GB per denoiser forward,
36 GB per frame, and it measured as 300 launches costing ~10.5 ms/frame — 4.7%
of the whole captured region, spent copying numbers that never change.

## The fix, and the one detail that matters

Install `param.detach().to(half)` into the module's **instance `__dict__`**:

```python
for module in model.modules():
    if isinstance(module, (nn.Linear, nn.Conv2d)):
        for name in ("weight", "bias"):
            tensor = getattr(module, name, None)
            if tensor is not None and tensor.dtype == torch.float32:
                module.__dict__[name] = tensor.detach().to(torch.half)   # reversible
```

`nn.Module` keeps Parameters in `_parameters` and only reaches them through
`__getattr__`, which normal attribute lookup never calls once the instance dict
has the name. So `self.weight` inside `nn.Linear.forward` picks up the fp16
table while `named_parameters()`, `state_dict()` and any parameter fingerprint
still see the untouched fp32 Parameter. Removal is `__dict__.pop(name, None)`.

That distinction is not cosmetic. The obvious implementation — `model.half()`,
or assigning a new Parameter — changes what the checkpoint *is*, and any gate
stage that fingerprints parameters will convict it. Here stage 5 ("candidate
seam left all 302 parameter tensors untouched") stayed green only because of
the instance-dict shadow.

**This is bit-identical, not approximately equal.** The tensor handed to the
GEMM is literally the tensor `cached_cast` would have produced (`.to(half)`,
same rounding), so the GEMM sees identical inputs and emits identical outputs.
Measured rel-L2 exactly 0.000e+00 over a 36-frame rollout including the decoded
uint8 frames (0 of 24,883,200 bytes differ).

## How to spot it

In a kernel-level profile look for a cast kernel whose launch count equals the
number of weight+bias tensors in the model. Oasis: 432 `float16_copy_kernel`
launches per forward, of which exactly 300 = 16 blocks x 18 + 12 top-level
tensors. That equality is the tell — activation casts do not land on a round
architectural count.

## Gotchas

- Budget the VRAM: you now hold fp32 + fp16 weights.
- If the same engine keeps several variants alive (an A/B baseline arm, a
  negative control), each needs its own table and its own captured graph.
- Do not "optimize" further by also casting LayerNorm/RMSNorm affine weights
  that autocast deliberately keeps in fp32 — that is a numerics change, not a
  hoist. Here the norms are `elementwise_affine=False`, so the question did not
  arise.
