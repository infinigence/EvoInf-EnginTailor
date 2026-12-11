---
id:          flux-vae-host-cudagraph-sm100
op:          e2e.pipeline
technique:   graph-capture
bottleneck:  launch-bound
hardware:    sm_100 (SM100)
regime:      fixed-shape convolutional decoder, batch=1, BF16, one persistent model instance, torch.compile fullgraph body
verdict:     CONDITIONAL
effect:      real replay reduced launch gaps, but three final safe same-process pairs saved only 0.580816-0.919904 ms / 3.02-4.67% and missed the >=5% or >=1 ms acceptance bar
evidence:    trial gate/control/explicit-OFF gate PASS; runs/flux1-vae-sm100-currenttip-host-cudagraph; one steady nsys trace proves graphId=5 with 221 child kernels
source:      runs/flux1-vae-sm100-currenttip-host-cudagraph
date:        2026-08-04
model-scope: fixed-shape convolutional or diffusion decoder already lowered by torch.compile but still submitted as direct launches
preconditions: a paired same-process projection proves recoverable launch gaps exceed the current e2e bar after charging fail-closed per-call model checks and caller-owned output; one model/input/overlay contract is fixed; Inductor logs and graph/node trace prove replay; every input and output copy is charged to the metric
failure-modes: process-separated literal timing can overstate the gain; a validation cache alone may be neutral once fail-closed model checks are charged; Inductor graph outputs are overwritten unless cloned outside compile; trusting the compile mode without graph IDs can silently retain direct launches; returning a static output violates caller lifetime; a manual graph is forbidden once reduce-overhead actually captures
transfer:
---

A fullgraph Inductor body is not necessarily a CUDA graph.  On the measured
FLUX VAE tip, `torch.compile(fullgraph=True, dynamic=False, mode="default")`
still submitted 221 direct kernels.  The production trace measured
`1.307--1.577 ms` of CUDA-free host time before the first launch plus
`0.612--0.918 ms` of internal gaps, enough to reopen graph replay after earlier
kernel wins lowered the e2e bar.

Use a two-rung ladder, because the safe host cache and the graph attack
different terms.  Treat both as exploratory until a final safe, order-balanced
same-process comparison clears the registered bar:

1. Build a fail-closed fixed-contract receipt.  Cache package/device/topology
   validation, but on every call still compare input shape/dtype/layout/device,
   overlay selection, runtime knobs and loaded-source receipts, module slots,
   every parameter/buffer identity, pointer, metadata, and version, and the
   selected compiled callable.  A mismatch invalidates the receipt before use
   and rebuilds through the original validators.  Flatten the prebound mapping
   and tensor records; a generic Python walk over every module's public
   attributes cost about `0.98 ms/call`, more than the original `0.64 ms`
   validator.  The optimized safe receipt was only a small A-rung result:
   `19.477856 -> 19.423920 ms` (`0.28%`).
2. Give the same closure a distinct `mode="reduce-overhead"` compile cache.
   Compiler logs must show a cudagraphable partition and recording, and a
   timeline must show a real graph launch with child node IDs.  If it captures,
   keep it as the only graph route; do not also add a manual CUDAGraph.

The steady trial trace showed one graph (`graphId=5`) containing 221 child
kernels on the graph stream, plus one external input-copy kernel and one
6,291,456-byte D2D output clone.  There were no allocation/free calls.  Across
the last four traced repeats, wall was `18.317--18.502 ms`, active time was
`17.037--17.143 ms`, and internal gaps were only `0.140--0.204 ms`.  The graph
therefore preserved the accepted native SM100 attention and up3 kernels while
collapsing submission gaps; it did not rewrite device arithmetic.

Inductor CUDAGraph Trees accepts arbitrary values by copying a non-static caller
input into graph-owned storage, but its returned output uses a static allocation
that the next replay overwrites.  Clone that output **outside** the compiled
body before returning.  The 6 MiB clone must remain inside the CUDA-event
metric.  Verify two different inputs reach the graph, neither input mutates,
the two outputs do not alias, and the first output remains stable after the
second replay.

The process-separated literal command appeared to win, `19.332640 ->
18.114368 ms` (`-1.218271 ms`, `-6.30%`), and one pre-audit pair barely crossed
one millisecond.  The audit then found a module-order invalidation hole and a
rollback-order mismatch.  After both were fixed, three clean, noise-qualified
six-sample pairs measured:

- `20.004560 -> 19.126896 ms` (`-0.877665 ms`, `-4.39%`);
- `19.703664 -> 18.783760 ms` (`-0.919904 ms`, `-4.67%`);
- `19.243984 -> 18.663168 ms` (`-0.580816 ms`, `-3.02%`).

All missed both the `>=5%` and `>=1 ms` bars, so the runtime route was removed.
The mechanism remains conditional: ship default ON only when the final safe
pair clears the target's current bar.  The OFF arm must retain the original
full validator and `mode="default"` callable in a separate cache.  Graph
capture/setup stays outside steady timing; input transfer, replay, output
ownership, and every fail-closed check stay inside it.
