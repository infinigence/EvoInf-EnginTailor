---
id: host-constant-hoist-unblocks-denoise-capture
op: e2e.pipeline
technique: host-sync-elimination
bottleneck: host-sync
hardware: sm_100 (SM100)
regime: diffusion/world-model denoise rollout, batch=1, fixed saturated window, 10 DDIM steps/frame
verdict: WIN
effect: Oasis-500M DiT saturated rollout — device->host syncs 32 -> 0 per denoiser forward (the residual 2 host scalar reads are CPU-tensor, not syncs), host launches 2447 -> 2206, ms_per_frame_saturated PENDING_MEDIAN5; bit-identical (gate rel-L2 0.000e+00). It is also what made CUDA graph capture legal at all.
evidence: enginetailor.models.oasis.gate GATE PASS (rel-L2 0.000e+00, cosine 1.000000, negative control CONVICTS at 6.700e-01); runs/oasis500m-sm100-bringup/profile-ledger.json, contract-median5.json
source: task/oasis500m-sm100-bringup
date: 2026-07-31
model-scope: any reused third-party denoiser whose helper libraries build constants per call
preconditions: the hoisted values depend only on frozen shapes/schedule, never on x_t; the ORIGINAL callable is available to produce the table so the hoist is a memoization rather than a re-derivation; the library object is reachable for an instance-attribute shadow
failure-modes: a shadow that recomputes the constant itself silently becomes a second source of truth (build the table by CALLING the original); rebuilding tables on re-enable frees memory a captured graph still points at; hoisting something that is secretly data-dependent turns a bit-identical change into a numerics change
transfer: extends iterative-denoise-graph-replay's "a step with a genuine per-step host-sync is not replayable until the sync is removed" from a stated failure mode into a concrete, reusable removal procedure
---

Reused upstream research code is where graph capture goes to die, and the reason
is almost never the model — it is the *helper libraries* rebuilding constants on
every call. In Oasis-500M three separate ones sat inside the DiT forward:

1. `rotary_embedding_torch.RotaryEmbedding.forward` guards its own freq cache
   with `(offset + seq_len) <= self.cached_freqs_seq_len.item()`. The buffer is
   on the GPU, so **the cache probe is a device->host sync** — and the temporal
   attention hits it twice (q and k) in each of 16 blocks. Measured: **32 per
   denoiser forward**, i.e. 320 pipeline drains per frame and ~541k over the
   200-frame rollout, every one of them for a cache that then hits.
2. `get_axial_freqs` cannot use that cache at all when `freqs_for="pixel"`
   (`forward`'s `should_cache` explicitly excludes it), so the spatial rotary
   freqs are rebuilt from `linspace`/`einsum`/`broadcast_tensors` in all 16
   blocks of every forward — for a tensor that depends only on (H, W).
3. `TimestepEmbedder.timestep_embedding` builds its sinusoid frequency vector
   with `torch.arange(...)` **on the CPU** and then `.to(t.device)`.

## The procedure

**Build the table by calling the original.** The temptation is to reimplement
the closed form — that is how you acquire a second source of truth that
disagrees with upstream in the third decimal and costs a day. Call the original
bound method once, `.clone()` the result, and serve that forever. The change is
then bit-identical *by construction*, not by re-derivation: measured rel-L2
exactly 0.000e+00 against the frozen oracle.

**Shadow the instance, not the class.** Writing the replacement into
`obj.__dict__[name]` shadows the bound method for that object only, leaves the
registered submodule graph untouched, keeps one copy of the weights in memory,
and makes removal exact (`__dict__.pop`) — so the same process can run the
oracle arm and the candidate arm, and a paired A/B can flip arms every round
instead of every process. Note `nn.Module.__setattr__` *rejects* assigning a
non-Module over a registered submodule, so replacing the whole rotary object is
the harder path, not the easier one.

**Cache the shadows per variant, not per enable.** A captured graph replays
kernels holding baked pointers into the tables that were live at capture time.
If flipping arms rebuilds the tables, the originals become garbage-collectable
and the graph quietly reads freed memory. Cache the shadow closures and the
graph together, keyed by variant, and have the captured object hold a reference
to the shadows that own its inputs.

## Why it is worth doing even when it looks small

On its own the hoist bought a modest fraction of the frame time — the host gap
it removes is real but it is only part of a much larger one. Its actual value is
categorical: **it is what makes the step capturable.** `.item()` and an unpinned
host->device copy are both illegal inside CUDA graph capture, and each produced
a hard error. Treat this class of change as a *prerequisite* with a bonus, not
as a candidate that has to justify itself on its own delta — otherwise the
"only 12%" reading gets it deprioritized and the 3.5x behind it never lands.

Sizing rule before you start: count `aten::_local_scalar_dense` per step from
`torch.profiler.key_averages()`. If that number is a multiple of your layer
count, a library is syncing per layer and you have found the blocker. Count that
key ALONE — `Tensor.item()` also records an `aten::item` event that dispatches
into it, so summing the pair doubles every number you are about to publish; and
a scalar read off a CPU tensor lands in the same bucket without being a device
sync at all, so confirm against the source before attributing it.
