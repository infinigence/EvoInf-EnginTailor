"""The one primitive this whole teaching engine is built on: the ``Op``.

If you take one idea away from `enginetailor`, take this one.

Optimizing a kernel safely is always the same four-verb loop:

    comprehend -> change -> verify -> measure

In production SGLang each verb is expensive: you must read 590k lines to
*comprehend*, touch ~6 coupled files to *change* one attention backend, spin up
a GPU + multi-process server with real weights to *verify*, and run a whole
benchmark harness to *measure*. The loop takes minutes-to-hours and needs a
cluster.

An ``Op`` collapses that loop to seconds, on your laptop CPU, by bundling the
four things the loop actually needs:

    reference    the obviously-correct, slow implementation. The ORACLE.
                 Read it to *comprehend* what the op computes.
    variants     {name: fn} alternative implementations. This is where you
                 *change* things -- add a variant, leave the reference alone.
    make_inputs  a deterministic (seeded) input generator, so runs repeat.
    check/bench  *verify* against the reference / *measure* the speed.

That is the entire "AI-native" trick, shrunk to something you can hold in your
head. Everything in ops/ is just an ``Op`` with the math filled in.
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional

import torch


class Op:
    def __init__(
        self,
        name: str,
        reference: Callable,
        make_inputs: Callable,
        variants: Optional[Dict[str, Callable]] = None,
        atol: float = 1e-4,
        rtol: float = 1e-4,
    ):
        # `reference` and every `variant` take the SAME keyword arguments -- the
        # dict that `make_inputs` returns, splatted in with **. That uniformity
        # is what lets check()/bench() treat any implementation the same way.
        self.name = name
        self.reference = reference
        self.make_inputs = make_inputs
        self.variants = variants or {}
        self.atol = atol
        self.rtol = rtol

    def _impl(self, variant: str) -> Callable:
        # "reference" is a legal variant name so you can bench the oracle itself.
        return self.reference if variant == "reference" else self.variants[variant]

    def check(self, variant: str, shape: Optional[dict] = None, seed: int = 0):
        """Verify a variant against the reference. Returns (ok, max_abs_error)."""
        inp = self.make_inputs(seed=seed, **(shape or {}))
        expected = self.reference(**inp)
        got = self._impl(variant)(**inp)
        # Shapes must match exactly first -- otherwise (got - expected) broadcasts
        # and a wrong-but-broadcastable output (e.g. a dropped/extra dim) would
        # sail through allclose. A shape mismatch is always a failure.
        if got.shape != expected.shape:
            raise ValueError(
                f"shape mismatch: {variant} -> {tuple(got.shape)} vs reference "
                f"{tuple(expected.shape)}"
            )
        max_err = (got - expected).abs().max().item()
        ok = torch.allclose(got, expected, atol=self.atol, rtol=self.rtol)
        return ok, max_err

    def bench(
        self,
        variant: str,
        shape: Optional[dict] = None,
        seed: int = 0,
        warmup: int = 3,
        iters: int = 20,
    ) -> float:
        """Measure one implementation. Returns milliseconds per call."""
        inp = self.make_inputs(seed=seed, **(shape or {}))
        fn = self._impl(variant)
        # GPU kernels launch asynchronously: without a sync the timer would
        # measure how fast Python *queued* the work, not how fast the GPU *did*
        # it. sync() before the timer (drain warmup) and again before stopping.
        on_cuda = any(
            isinstance(t, torch.Tensor) and t.is_cuda for t in inp.values()
        )
        for _ in range(warmup):
            fn(**inp)
        if on_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(**inp)
        if on_cuda:
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1e3

    def report(self, shape: Optional[dict] = None):
        """The whole loop in one call: check + bench every variant vs the reference.

        This is what you run after editing an op. Green + a speedup > 1.0 means
        you made it faster *and* it still computes the right thing -- the two
        questions every kernel change has to answer, in one line of output.
        """
        title = f"  op: {self.name}"
        if shape:
            title += f"    shape={shape}"
        print(title)
        ref_ms = self.bench("reference", shape)
        print(f"    {'reference':<16} {'(oracle)':>8}   {ref_ms:8.3f} ms   {'1.00x':>7}")
        for variant_name in self.variants:
            # A kept variant may not run in every environment (a GPU-only kernel
            # scanned on CPU, a compile backend that isn't installed). Report it
            # as ERR and keep scanning -- one un-runnable variant must not abort
            # the portfolio, or "keep every variant and re-score" is unusable.
            try:
                ok, err = self.check(variant_name, shape)
                ms = self.bench(variant_name, shape)
            except Exception as e:
                reason = str(e).splitlines()[0][:60]
                print(f"    {variant_name:<16} {'ERR':>8}   {reason}")
                continue
            status = "OK  " if ok else "FAIL"
            speedup = f"{ref_ms / ms:.2f}x"
            print(
                f"    {variant_name:<16} {status:>8}   {ms:8.3f} ms   {speedup:>7}"
                f"   max_err={err:.2e}"
            )
