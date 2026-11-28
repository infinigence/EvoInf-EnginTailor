# Focused attention review, 2026-10-02

Exact target remains Qwen3-0.6B/c1899de, Apple M4/16GiB, official BF16,
standalone synchronized B1 P512 O128 context2048, pinned MLX0.31.2/mlx-lm0.31.3.
This review introduces no dependency, precision, schedule or runtime policy.

Both discovered candidates are the already admitted installed libraries:

- mlx: admit for bounded pure attention-boundary compilation trials. Pinned
  API supports explicit array state and conditional shapeless compilation.
  Online docs are0.32.3; the installed0.31.2 declaration controls availability.
  Tagv0.31.2 was independently resolved to68cf2fddd8de5edd8ab3d926391772b2e2cedad8.
- mlx-lm: admit for reuse of installed Qwen3 attention arithmetic and ordered
  KVCache operations. Keep state mutation outside a pure compiled consumer
  unless every dynamic array/offset and update is explicitly correct. Preserve
  selected implementation, masks, BF16 boundaries, cache and instance cleanup.

No speedup is established. Current host/control ceiling and archived attention
construction cost justify measurement, not integration. Joint-QK disposition
must precede an autonomous task; later source changes require refreshed profile,
recipe assessment, exact contract and independent qualification. Current active
worker keeps its original intake hash; register this new intake only afterward.

Evidence: campaign ATTENTION-FRONTIER.DRAFT.md, after-projection/profile.json,
runs/m4-projection-fusion/RESULT.md, immutable installed package inventory.
Primary sources are the official [MLX compile documentation](https://ml-explore.github.io/mlx/build/html/usage/compile.html),
[pinned Qwen3](https://raw.githubusercontent.com/ml-explore/mlx-lm/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd/mlx_lm/models/qwen3.py)
and [pinned cache](https://raw.githubusercontent.com/ml-explore/mlx-lm/ed1fca4cef15a824c5f1702c80f70b4cffc8e4dd/mlx_lm/models/cache.py).
The focused snapshot records partial retrieval; a pinned MLX documentation URL
returned a cache miss, so no unobserved compiler behavior is assumed.
