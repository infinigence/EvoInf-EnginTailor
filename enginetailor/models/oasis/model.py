"""Oasis-500M rollout: the frozen eager oracle, plus the candidate dispatch seam.

    from enginetailor.models.oasis.loader import load_oasis, load_inputs
    from enginetailor.models.oasis.model import OasisRollout

    dit, vae, prov = load_oasis()
    engine = OasisRollout(dit, vae)
    latents = engine.rollout(x=x0, actions=actions, total_frames=200, ddim_steps=10)

## What is frozen and why

``open-oasis/generate.py`` is not a model — it is a *rollout*: a sliding-window
diffusion-forcing loop whose per-frame noise draw, timestep construction, DDIM
update, and window slice all have to be exactly right or the trajectory walks
away from upstream for reasons that are not numerical error.  That loop is what
this repo wrote, so that loop is the oracle: ``rollout`` and the helpers it
reaches are AST-frozen by ``orchestrate/guard.py``.

The DiT and VAE themselves are upstream's own ``nn.Module``s, reused unmodified
through ``enginetailor/loader_oasis.py`` (see that module's header for why retyping them
would have been the worse choice).

## The candidate seam

``rollout`` takes a ``forward`` callable.  The oracle passes ``forward_eager``
(``generate.py``'s ``autocast(half) -> model(...)``, verbatim).  A candidate
passes ``forward_candidate``, which dispatches to whatever variant is enabled.
Everything a candidate may change lives behind that one parameter and behind
``enable_candidate`` / ``disable_candidate``; the DDIM arithmetic is shared, so
``enginetailor/gate_oasis.py`` is comparing *denoiser against denoiser* under identical
rollout math and identical pinned noise.

``enable_candidate`` installs **instance-attribute shadows** on the shared
``RotaryEmbedding`` objects rather than rebuilding the DiT.  That makes the
patch exactly reversible (``disable_candidate``), keeps one set of weights in
memory, and — because the shadow tables are produced by calling the *original*
bound methods once — bit-identical by construction rather than by re-derivation.
"""

from __future__ import annotations

# Compatibility exports for existing benchmark, context and gate callers.
from enginetailor.models.oasis.graphs import _CapturedDenoiser
from enginetailor.models.oasis.runtime import OasisDenoiserRuntime, VARIANTS, _VARIANT_NOTES


class OasisRollout(OasisDenoiserRuntime):
    """Action-conditioned Oasis rollout over a sliding latent window."""

    # generate.py:53-57 — sampling constants, quoted rather than re-derived.
    MAX_NOISE_LEVEL = 1000
    NOISE_ABS_MAX = 20
    STABILIZATION_LEVEL = 15
    SCALING_FACTOR = 0.07843137255

    def __init__(self, dit, vae=None, device="cuda"):
        self.dit = dit
        self.vae = vae
        self.device = device
        self.max_frames = int(dit.max_frames)
        self.variant = "eager"
        self._installed = []
        # Shadows and captured graphs are cached PER VARIANT and reused across
        # enable/disable cycles, which the A/B bench does once per round.  This
        # is not just an optimization: a captured graph replays kernels holding
        # baked pointers to the constant tables that were live at capture time,
        # so rebuilding those tables on re-enable would let the originals be
        # collected and leave the graph reading freed memory.
        self._shadow_cache = {}
        self._graph_cache = {}
        self._graph_key = ("eager", False)
        self._compiled = None

    # ---------------------------------------------------------------- oracle

    def alphas_cumprod(self):
        """FROZEN ORACLE — generate.py:84-87, the diffusion-forcing schedule."""
        import torch
        from einops import rearrange

        from enginetailor.models.oasis.loader import import_reference

        betas = (
            import_reference()
            .utils.sigmoid_beta_schedule(self.MAX_NOISE_LEVEL)
            .float()
            .to(self.device)
        )
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        return rearrange(alphas_cumprod, "T -> T 1 1 1")

    def pinned_noise(self, shape, count, seed=0):
        """FROZEN ORACLE — the per-frame noise stream, drawn once and pinned.

        generate.py:91 draws one `torch.randn` per frame from the *default*
        CUDA generator, seeded by `torch.manual_seed(0)` / `torch.cuda.
        manual_seed(0)` at generate.py:27-28.  Between those draws nothing
        consumes CUDA RNG (eval mode, no dropout, deterministic VAE `.mean`),
        so drawing all of them up front reproduces the identical sequence.

        Pinning matters for more than tidiness: TASK §4 — a candidate that
        changes the number or order of RNG draws diverges for reasons that are
        not numerical error, and the gate could not tell the two apart.  Here
        both arms are handed the same list of tensors.
        """
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        return [
            torch.clamp(
                torch.randn(shape, device=self.device),
                -self.NOISE_ABS_MAX,
                +self.NOISE_ABS_MAX,
            )
            for _ in range(count)
        ]

    def encode_prompt(self, frames, n_prompt_frames=1):
        """FROZEN ORACLE — generate.py:72-81, VAE encode of the prompt frames."""
        import torch
        from einops import rearrange

        H, W = frames.shape[-2:]
        x = rearrange(frames, "b t c h w -> (b t) c h w")
        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.half):
                x = self.vae.encode(x * 2 - 1).mean * self.SCALING_FACTOR
        x = rearrange(
            x,
            "(b t) (h w) c -> b t c h w",
            t=n_prompt_frames,
            h=H // self.vae.patch_size,
            w=W // self.vae.patch_size,
        )
        return x[:, :n_prompt_frames]

    def forward_eager(self, x_curr, t, actions):
        """FROZEN ORACLE — generate.py:112-114, one denoiser call."""
        import torch

        with torch.no_grad():
            with torch.autocast("cuda", dtype=torch.half):
                return self.dit(x_curr, t, actions)

    def rollout(
        self,
        *,
        x,
        actions,
        total_frames,
        ddim_steps,
        n_prompt_frames=1,
        seed=0,
        forward=None,
        frame_hook=None,
    ):
        """FROZEN ORACLE — generate.py:89-125, the sliding-window DDIM rollout.

        `forward` is the candidate dispatch seam (default: the eager oracle).
        `frame_hook(i, start_frame)` is called after each completed frame so
        `enginetailor/bench_oasis.py` can time the ramp and the saturated region apart
        without a timing concern living inside the frozen arithmetic.
        """
        import torch

        forward = self.forward_eager if forward is None else forward
        device = self.device
        B = x.shape[0]
        noise_range = torch.linspace(-1, self.MAX_NOISE_LEVEL - 1, ddim_steps + 1)
        alphas_cumprod = self.alphas_cumprod()
        noise = self.pinned_noise(
            (B, 1, *x.shape[-3:]), total_frames - n_prompt_frames, seed=seed
        )

        for i in range(n_prompt_frames, total_frames):
            chunk = noise[i - n_prompt_frames]
            x = torch.cat([x, chunk], dim=1)
            start_frame = max(0, i + 1 - self.max_frames)

            for noise_idx in reversed(range(1, ddim_steps + 1)):
                t_ctx = torch.full(
                    (B, i), self.STABILIZATION_LEVEL - 1, dtype=torch.long, device=device
                )
                t = torch.full(
                    (B, 1), noise_range[noise_idx], dtype=torch.long, device=device
                )
                t_next = torch.full(
                    (B, 1), noise_range[noise_idx - 1], dtype=torch.long, device=device
                )
                t_next = torch.where(t_next < 0, t, t_next)
                t = torch.cat([t_ctx, t], dim=1)
                t_next = torch.cat([t_ctx, t_next], dim=1)

                x_curr = x.clone()
                x_curr = x_curr[:, start_frame:]
                t = t[:, start_frame:]
                t_next = t_next[:, start_frame:]

                v = forward(x_curr, t, actions[:, start_frame : i + 1])

                x_start = (
                    alphas_cumprod[t].sqrt() * x_curr
                    - (1 - alphas_cumprod[t]).sqrt() * v
                )
                x_noise = (
                    (1 / alphas_cumprod[t]).sqrt() * x_curr - x_start
                ) / (1 / alphas_cumprod[t] - 1).sqrt()

                alpha_next = alphas_cumprod[t_next]
                alpha_next[:, :-1] = torch.ones_like(alpha_next[:, :-1])
                if noise_idx == 1:
                    alpha_next[:, -1:] = torch.ones_like(alpha_next[:, -1:])
                x_pred = alpha_next.sqrt() * x_start + x_noise * (1 - alpha_next).sqrt()
                x[:, -1:] = x_pred[:, -1:]

            if frame_hook is not None:
                frame_hook(i, start_frame)
        return x

    def decode(self, x, total_frames):
        """FROZEN ORACLE — generate.py:127-135, latents -> uint8 frames."""
        import torch
        from einops import rearrange

        x = rearrange(x, "b t c h w -> (b t) (h w) c")
        with torch.no_grad():
            x = (self.vae.decode(x / self.SCALING_FACTOR) + 1) / 2
        x = rearrange(x, "(b t) c h w -> b t h w c", t=total_frames)
        x = torch.clamp(x, 0, 1)
        return (x * 255).byte()
