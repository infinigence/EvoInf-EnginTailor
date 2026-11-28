"""Tests for the Oasis-500M temporal K/V context cache (`enginetailor/oasis_context.py`).

TASK §2.1 asks for the falsification probe to live in the repo as a test,
because it is the load-bearing claim of the whole direction: *frame `T-1`
cannot influence frames `0..T-2` at any layer, and the context slice plus its
conditioning do not move across the 10 DDIM steps of a frame.*  If either is
false the cache is not a memoization, it is a wrong answer that then compounds
for the rest of the rollout.

The suite is in two halves:

  * **CPU, no weights** — builds one randomly-initialised upstream
    `TemporalAxialAttention` and pins causality, the bit-identity of the `fill`
    transcription against upstream's own `forward`, the rotary last-row
    identity, the `off` passthrough, and the reuse key's fail-safe direction.
  * **CUDA + weights** — the same causality claim on the REAL model at the REAL
    saturated shape, plus a fill/incr replay whose output must match
    `forward_eager` on identical inputs.  Skipped when the box has no GPU or
    the checkpoint is not present, so `python -m enginetailor.smoke` stays GPU-free.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from enginetailor.models.oasis.context import (
    ContextRuntime,
    build_context_runtime,
    context_enabled,
)


def _reference():
    """The open-oasis checkout, or None when it is not on this box."""
    try:
        from enginetailor.models.oasis.loader import import_reference

        return import_reference()
    except Exception:  # noqa: BLE001 — absence is a skip, not a failure
        return None


REFERENCE = _reference()
HAVE_CUDA = torch.cuda.is_available()


def _install(shadows):
    """Install shadows the way `enable_candidate` does, returning an undo."""
    previous = [(owner, name, owner.__dict__.get(name, KeyError))
                for owner, name, _ in shadows]
    for owner, name, function in shadows:
        owner.__dict__[name] = function

    def undo():
        for owner, name, old in previous:
            if old is KeyError:
                owner.__dict__.pop(name, None)
            else:
                owner.__dict__[name] = old

    return undo


@unittest.skipIf(REFERENCE is None, "open-oasis reference checkout not available")
class TemporalContextCacheTest(unittest.TestCase):
    """CPU-only: one tiny upstream temporal-attention block, random weights."""

    T, H, W, HEADS, HEAD_DIM = 6, 2, 3, 2, 32

    def setUp(self):
        torch.manual_seed(0)
        dim = self.HEADS * self.HEAD_DIM
        self.attn = REFERENCE.attention.TemporalAxialAttention(
            dim=dim, heads=self.HEADS, dim_head=self.HEAD_DIM,
            rotary_emb=REFERENCE.rotary_embedding_torch.RotaryEmbedding(
                dim=self.HEAD_DIM),
            is_causal=True,
        ).eval()
        self.original = self.attn.forward
        self.x = torch.randn(1, self.T, self.H, self.W, dim)
        engine = SimpleNamespace(
            dit=SimpleNamespace(blocks=[SimpleNamespace(t_attn=self.attn)]),
            max_frames=self.T,
        )
        self.runtime, self.shadows = build_context_runtime(engine, pointwise=False)
        self.slot = self.runtime.slots[0]

    def _run(self, x, mode):
        undo = _install(self.shadows)
        self.runtime.mode = mode
        try:
            with torch.no_grad():
                return self.attn(x)
        finally:
            self.runtime.mode = ContextRuntime.OFF
            undo()

    # -------------------------------------------------- the load-bearing claim

    def test_last_frame_cannot_influence_the_context(self):
        """TASK §2.1: perturb ONLY `x[:, -1:]`; `[:, :-1]` must be bit-identical."""
        with torch.no_grad():
            base = self.original(self.x)
        for scale in (1.0, 25.0):
            perturbed = self.x.clone()
            perturbed[:, -1:] += scale * torch.randn_like(perturbed[:, -1:])
            with torch.no_grad():
                got = self.original(perturbed)
            self.assertTrue(
                torch.equal(got[:, :-1], base[:, :-1]),
                f"temporal attention is NOT causal over the frame axis at "
                f"scale {scale}: max|d| "
                f"{float((got[:, :-1] - base[:, :-1]).abs().max()):.3e}",
            )
            # ... and not vacuously so: the last frame itself must move.
            self.assertFalse(torch.equal(got[:, -1:], base[:, -1:]))

    def test_a_context_frame_does_influence_the_last_frame(self):
        """The converse: causality must not have been achieved by isolation."""
        with torch.no_grad():
            base = self.original(self.x)
            perturbed = self.x.clone()
            perturbed[:, -2:-1] += torch.randn_like(perturbed[:, -2:-1])
            got = self.original(perturbed)
        self.assertFalse(torch.equal(got[:, -1:], base[:, -1:]))

    # ------------------------------------------------------------ the shadow

    def test_off_mode_is_the_original_forward(self):
        with torch.no_grad():
            want = self.original(self.x)
        self.assertTrue(torch.equal(self._run(self.x, ContextRuntime.OFF), want))

    def test_fill_mode_is_bit_identical_to_upstream(self):
        """The fill branch transcribes upstream's body; prove the transcription."""
        with torch.no_grad():
            want = self.original(self.x)
        got = self._run(self.x, ContextRuntime.FILL)
        self.assertTrue(torch.equal(got, want),
                        f"fill max|d| {float((got - want).abs().max()):.3e}")
        self.assertEqual(tuple(self.slot.K.shape),
                         (self.H * self.W, self.HEADS, self.T, self.HEAD_DIM))

    def test_fill_caches_the_post_rotary_context_keys(self):
        """What is cached must be exactly what a recompute would produce."""
        from einops import rearrange

        self._run(self.x, ContextRuntime.FILL)
        with torch.no_grad():
            q, k, v = self.attn.to_qkv(self.x).chunk(3, dim=-1)
            k = rearrange(k, "B T H W (h d) -> (B H W) h T d", h=self.HEADS)
            v = rearrange(v, "B T H W (h d) -> (B H W) h T d", h=self.HEADS)
            k = self.attn.rotary_emb.rotate_queries_or_keys(
                k, self.attn.rotary_emb.freqs).contiguous()
            v = v.contiguous()
        self.assertTrue(torch.equal(self.slot.K[:, :, :-1], k[:, :, :-1]))
        self.assertTrue(torch.equal(self.slot.V[:, :, :-1], v[:, :, :-1]))

    def test_incremental_reproduces_the_last_frame(self):
        """Steps 2..N: only `x[:, -1:]` is forwarded; the output must match."""
        self._run(self.x, ContextRuntime.FILL)          # fill the context
        moved = self.x.clone()
        moved[:, -1:] += 0.5 * torch.randn_like(moved[:, -1:])
        with torch.no_grad():
            want = self.original(moved)[:, -1:]
        self.runtime.prepare()
        got = self._run(moved[:, -1:], ContextRuntime.INCR)
        self.assertEqual(tuple(got.shape), tuple(want.shape))
        self.assertTrue(
            torch.allclose(got, want, rtol=1e-5, atol=1e-6),
            f"incremental max|d| {float((got - want).abs().max()):.3e}",
        )

    def test_rotary_last_row_equals_the_full_table_last_row(self):
        """`apply_rotary_emb` is elementwise per position, so a sliced table row
        must give the same phase as rotating the whole sequence and slicing."""
        rotary = self.attn.rotary_emb
        q = torch.randn(self.H * self.W, self.HEADS, self.T, self.HEAD_DIM)
        with torch.no_grad():
            full = rotary.rotate_queries_or_keys(q, rotary.freqs)
            self.runtime.prepare()
            last = self.runtime.rotate_last(rotary, q[:, :, -1:].contiguous())
        self.assertTrue(torch.equal(last, full[:, :, -1:].contiguous()))

    # --------------------------------------------------------- the reuse key

    def test_reuse_key_rejects_a_changed_context(self):
        """A cache that is wrong once compounds; the key must fail SAFE."""
        runtime = self.runtime
        runtime.incr = object()                      # pretend a capture exists
        x = torch.randn(1, self.T, 4, 3, 5)
        t = torch.full((1, self.T), 14, dtype=torch.long)
        actions = torch.randn(1, self.T, 25)
        runtime._remember(x, t, actions)

        self.assertTrue(runtime._matches(x, t, actions)[0])

        moved_last = x.clone()
        moved_last[:, -1:] += 1.0                     # only the denoised frame
        self.assertTrue(runtime._matches(moved_last, t, actions)[0])

        def changed_context():
            moved = x.clone()
            moved[:, 0] += 1.0                        # a context frame moved
            return moved, t, actions

        def changed_t_ctx():
            level = t.clone()
            level[:, 0] = 13                          # the context noise level
            return x, level, actions

        for mutate, label in (
            (changed_context, "context frame"),
            (changed_t_ctx, "t_ctx"),
            (lambda: (x, t, actions + 1.0), "action window"),
            (lambda: (x[:, 1:], t[:, 1:], actions[:, 1:]), "slid window"),
        ):
            self.assertFalse(runtime._matches(*mutate())[0],
                             f"key wrongly reused after a changed {label}")

    def test_nan_in_the_context_fails_safe(self):
        runtime = self.runtime
        runtime.incr = object()
        x = torch.randn(1, self.T, 4, 3, 5)
        t = torch.full((1, self.T), 14, dtype=torch.long)
        actions = torch.randn(1, self.T, 25)
        runtime._remember(x, t, actions)
        poisoned = x.clone()
        poisoned[0, 0, 0, 0, 0] = float("nan")
        self.assertFalse(runtime._matches(poisoned, t, actions)[0])


class ContextKillSwitchTest(unittest.TestCase):
    def test_default_on_and_env_gated_off(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ENGINETAILOR_OASIS_CONTEXT", None)
            self.assertTrue(context_enabled())
        for value in ("0", "off", "false", ""):
            with mock.patch.dict(os.environ, {"ENGINETAILOR_OASIS_CONTEXT": value}):
                self.assertFalse(context_enabled())
        with mock.patch.dict(os.environ, {"ENGINETAILOR_OASIS_CONTEXT": "1"}):
            self.assertTrue(context_enabled())

    def test_variant_registry_and_notes(self):
        from enginetailor.models.oasis.context import EXTRA_VARIANTS, all_variants, annotate_note

        self.assertIn("graph_nocontext", all_variants(("eager", "graph")))
        self.assertIn("VERDICT", annotate_note("graph_nocontext", lambda: ""))
        self.assertIn("Context layer", annotate_note("graph", lambda: "base"))
        self.assertEqual(annotate_note("eager", lambda: "base"), "base")
        self.assertEqual(EXTRA_VARIANTS, ("graph_nocontext",))


@unittest.skipUnless(HAVE_CUDA, "needs a CUDA device")
@unittest.skipIf(REFERENCE is None, "open-oasis reference checkout not available")
@unittest.skipUnless(os.environ.get("ENGINETAILOR_MODEL_DIR"), "needs ENGINETAILOR_MODEL_DIR weights")
class OasisRealModelContextTest(unittest.TestCase):
    """The §2.1 probe on the real DiT at the real saturated window shape."""

    engine = None

    @classmethod
    def setUpClass(cls):
        from enginetailor.models.oasis.loader import load_oasis
        from enginetailor.models.oasis.model import OasisRollout

        dit, vae, _ = load_oasis(device="cuda")
        cls.engine = OasisRollout(dit, vae, device="cuda")

    @classmethod
    def _window(cls, seed=0):
        """A synthetic but shape-exact saturated window, built the way the
        frozen rollout builds one (constant `t_ctx`, the real noise levels)."""
        engine = cls.engine
        torch.manual_seed(seed)
        T = engine.max_frames
        x = torch.randn(1, T, 16, 18, 32, device="cuda")
        t_ctx = torch.full((1, T - 1), engine.STABILIZATION_LEVEL - 1,
                           dtype=torch.long, device="cuda")
        t = torch.cat([t_ctx, torch.full((1, 1), 999, dtype=torch.long,
                                         device="cuda")], dim=1)
        actions = torch.randn(1, T, 25, device="cuda")
        return x, t, actions

    def test_context_is_causally_independent_on_the_real_model(self):
        x, t, actions = self._window()
        base = self.engine.forward_eager(x, t, actions)
        for scale in (1.0, 7.5):
            perturbed = x.clone()
            perturbed[:, -1:] += scale * torch.randn_like(perturbed[:, -1:])
            got = self.engine.forward_eager(perturbed, t, actions)
            self.assertTrue(
                torch.equal(got[:, :-1], base[:, :-1]),
                f"real model: context moved by "
                f"{float((got[:, :-1] - base[:, :-1]).abs().max()):.3e}",
            )
            self.assertFalse(torch.equal(got[:, -1:], base[:, -1:]))

    def test_rollout_context_slice_is_step_invariant(self):
        """The other half of §2.1, read off the FROZEN rollout itself."""
        engine = self.engine
        seen = []

        def spy(x_curr, t, actions):
            seen.append((x_curr.clone(), t.clone(), actions.clone()))
            return engine.forward_eager(x_curr, t, actions)

        x0 = torch.randn(1, 1, 16, 18, 32, device="cuda") * 0.1
        actions = torch.randn(1, 6, 25, device="cuda")
        engine.rollout(x=x0, actions=actions, total_frames=3, ddim_steps=10,
                       n_prompt_frames=1, seed=0, forward=spy)
        self.assertEqual(len(seen), 20)
        for frame in (seen[:10], seen[10:]):
            x_ref, t_ref, a_ref = frame[0]
            for x_s, t_s, a_s in frame[1:]:
                self.assertTrue(torch.equal(x_s[:, :-1], x_ref[:, :-1]))
                self.assertTrue(torch.equal(t_s[:, :-1], t_ref[:, :-1]))
                self.assertTrue(torch.equal(a_s, a_ref))
                self.assertFalse(torch.equal(x_s[:, -1:], x_ref[:, -1:]))

    def _real_window_steps(self):
        """The 10 real `(x_curr, t, actions)` of the first saturated frame."""
        from enginetailor.models.oasis.loader import import_reference, load_inputs

        engine = self.engine
        frames, actions = load_inputs(import_reference(), n_prompt_frames=1,
                                      total_frames=engine.max_frames + 2)
        frames, actions = frames.to("cuda"), actions.to("cuda")
        x0 = engine.encode_prompt(frames, n_prompt_frames=1)
        captured = []

        def spy(x_curr, t, act):
            if x_curr.shape[1] == engine.max_frames and len(captured) < 10:
                captured.append((x_curr.clone(), t.clone(), act.clone()))
            return engine.forward_eager(x_curr, t, act)

        engine.rollout(x=x0, actions=actions,
                       total_frames=engine.max_frames + 1, ddim_steps=10,
                       n_prompt_frames=1, seed=0, forward=spy)
        self.assertEqual(len(captured), 10)
        return captured

    def _replay(self, steps):
        """(bit-identical count, worst max|Δ|) for fill -> incr x9 over `steps`."""
        engine = self.engine
        want = [engine.forward_eager(*args)[:, -1:].clone() for args in steps]
        engine.enable_candidate("graph")
        try:
            runtime = engine._context
            self.assertIsNotNone(runtime, "context runtime was not installed")
            # The runtime is a per-key singleton reused across tests, so the
            # dispatch counters are read as DELTAS, not absolutes.
            before = dict(runtime.stats)
            exact, worst = 0, 0.0
            for args, expected in zip(steps, want):
                got = engine.forward_candidate(*args)[:, -1:]
                if torch.equal(got, expected):
                    exact += 1
                else:
                    worst = max(worst, float(
                        (got.float() - expected.float()).abs().max()))
            self.assertEqual(runtime.stats["fill"] - before["fill"], 1,
                             "the window should have been filled exactly once")
            self.assertEqual(runtime.stats["incr"] - before["incr"], 9,
                             "steps 2-10 should all have reused the cache")
            return exact, worst
        finally:
            engine.disable_candidate()

    def test_candidate_denoiser_is_bit_identical_on_the_real_workload(self):
        """The acceptance claim: on the TARGET workload every step is exact.

        This is the same property `enginetailor.models.oasis.gate` measures end to end (rel-L2
        0.000e+00, 0/24,883,200 decoded bytes), localized to the denoiser so a
        regression names the step instead of the rollout.
        """
        exact, worst = self._replay(self._real_window_steps())
        self.assertEqual(exact, 10, f"worst max|d| {worst:.3e}")

    def test_out_of_distribution_window_stays_within_one_ulp(self):
        """...but NOT bit-identical *by construction*, and the bound is the point.

        The context REUSE is exact by construction — those are the fill step's
        own tensors.  The last frame's OWN kernels are not: dropping `T` from 32
        to 1 retiles the GEMMs, and on a synthetic window (i.i.d. latents, dense
        random action vectors) that surfaces as a ~1 fp16 ULP difference at an
        intermediate of magnitude ~16-32.  Measured worst over the scale sweep
        in `runs/oasis-context-frame-redundant-recompute/ulp-scope.json` was
        1.819e-02; the bar here is one fp16 ULP at 64 and is a REGRESSION
        detector, not a licence — the acceptance authority remains the gate.
        """
        one_ulp_at_64 = 2.0 ** -10 * 64
        x, t, actions = self._window(seed=3)
        steps = []
        for index in range(10):
            moved = x.clone()
            torch.manual_seed(100 + index)
            moved[:, -1:] += 0.05 * index * torch.randn_like(moved[:, -1:])
            level = torch.full((1, 1), 999 - 100 * index, dtype=torch.long,
                               device="cuda")
            steps.append((moved, torch.cat([t[:, :-1], level], dim=1), actions))
        exact, worst = self._replay(steps)
        self.assertGreaterEqual(exact, 1, "not even the fill step was exact")
        self.assertLessEqual(
            worst, one_ulp_at_64,
            f"T=1 body drifted {worst:.3e} > {one_ulp_at_64:.3e} — more than a "
            "retiling ULP; re-run enginetailor.models.oasis.gate before trusting this branch",
        )


if __name__ == "__main__":
    unittest.main()
