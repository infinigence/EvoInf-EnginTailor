# Focused cache-store review, 2026-10-02

Keep the exact Qwen3-0.6B revision, M4/16GiB, BF16, MLX0.31.2/mlx-lm0.31.3,
and synchronized B1 P512 O128 context2048 target. No new library is discovered
or installed. The accepted tip and complete cache consumer must be measured.

Admit existing pinned MLX for bounded pure explicit-array store compilation.
The installed slice_update declaration accepts array start_indices and returns
the same shape/type; compile accepts explicit arrays and conditional shapeless
reuse. Local0.31.2 governs availability. Latest online0.32.3 documentation is
advisory, and no package upgrade is authorized. No speed or alias guarantee
is assumed; capacity changes, offsets, copies and ownership need direct tests.

Admit pinned MLX-LM for the existing ordered KVCache implementation. Preserve
step256 growth, capacity, offset advance, BF16 K/V bytes, return slices, masks,
fallbacks and caller-owned request state. Keep Python allocation/growth and
offset mutation outside the pure store function; pass all changing arrays and
the current write offset explicitly. No global class patch, cache policy or
generation/synchronization rewrite. Unchanged pure attention prefix reuse is
conditional on new measured store recovery and the original E2E rule.

Primary sources: [MLX slice_update](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.slice_update.html),
[MLX compile](https://ml-explore.github.io/mlx/build/html/usage/compile.html),
and [pinned MLX-LM cache](https://raw.githubusercontent.com/ml-explore/mlx-lm/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd/mlx_lm/models/cache.py).
The installed0.31.2 docstring and cache source were read locally; official
slice-update and pinned cache sources were retrieved online. Local evidence:
runs/m4-attention-consumer-compile/RESULT.md and campaign after-attention/RESULT.md.
