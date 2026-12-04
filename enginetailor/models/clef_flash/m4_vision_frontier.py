"""Clef M4 vision-tower frontier (M4 vision run `vis009-sdpa-native-head-dim`) for image requests.

The stock vision tower (patch embed, position embeddings, 27 ViT blocks, merger; BF16 weights, unchanged) with
two changes that keep stock's arithmetic bit for bit:
- the rope of q and k as one fused Metal kernel (FP32 math, MLX's own BF16 rounding), carried from vis008;
- the fused SDPA at the native head dim 72 (`force_fused=True`) instead of padding q, k and v to 80.
No Neural Engine program and no weight copy. `create(stock_tower)` returns the module `engine.load` puts in
`model.backbone.vision_tower`; `Model.get_input_embeddings` calls it only for requests with images.

Below the line is the frontier source byte for byte, its own notes included: harness
clef-vision-m4-20261018, evidence/vis009-vis009-sdpa-native-head-dim/kernel.py (2026-10-18).
No digest is pinned here: docs/HASHING.md keeps repository source identified by its commit,
and nothing in this repo holds that harness workspace to verify a pin against.

Owner evidence (M4 mini 16 GB, 2026-10-18): unit quality 16/16 cases bitwise equal to stock against the FP32
oracle; tower +7.99% weighted (p 9.5e-7); transfer gate with the M4 MLP frontier: text invariance
identical (0 tower calls), 48-row image watch 0 confident flips, 0 set losses; paired in-process complete image
requests with the stock decoder 0.9818x of stock weighted (rows 0.9940 / 0.9816 / 0.9795 / 0.9803).
The run's later vis014 frontier is not used: its Neural Engine MLP split caps its bytes on the process-wide
`ane.COUNTS`, which already holds the M4 MLP frontier's ~3.2 GB, so next to the M4 MLP frontier it builds no
program and computes this frontier's outputs.
"""
# ---- frontier source below, byte for byte ----
"""Clef vision tower, M4: SDPA at the native head dim 72, plus the fused rope carried from vis008.

Parent: `candidates/rope-fused-exact.py` (vis008, `admitted`, the campaign's first unit win,
never resubmit it). The rope half of this file is the parent's, carried over unchanged and
untouched; the one new mechanism is the attention call.

**The mechanism.** `mlx_vlm.models.base.ensure_fused_sdpa` pads q, k and v from the native head
dim 72 up to 80 before calling `mx.fast.scaled_dot_product_attention`, because of a hardcoded
list in that function:

    fused_dims = (64, 80, 128)  # supported by MLX's fused SDPA kernel
    target = next((t for t in fused_dims if d <= t), d)

That list is stale. The installed MLX 0.32.3 `mlx/lib/mlx.metallib` instantiates the fused
prefill kernel (`steel_attention`) for head dims 64, **72**, 80, 96, 128, 192, 256 and 512, in
all three dtypes. Verified by reading the kernel symbols out of the metallib:

    steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbool_
    steel_attention_bfloat16_bq32_bk32_bd72_bv72_wm4_wn1_maskbfloat16
    steel_attention_float16_bq32_bk32_bd72_bv72_wm4_wn1_...
    steel_attention_float32_bq32_bk32_bd72_bv72_wm4_wn1_...

and the d=72 kernel carries **exactly the same tile configuration** as the d=80 kernel this
tower is currently padded into (`bq32_bk32_wm4_wn1`; the d=72 config is the only one
instantiated for that dim, and the only one for d=80 too). So the candidate drops the pad and
calls the fused kernel at d = 72 directly:

    mx.fast.scaled_dot_product_attention(q, k, v, scale=attn.scale, force_fused=True)

`force_fused=True` is deliberate: MLX's docstring says it raises when no fused kernel is
available instead of silently taking the unfused path. Without it, a miss would materialise a
[16, 6336, 6336] fp32 score matrix (2.5 GB) at q4 and hang the job; with it, a miss is an error
in about a minute. A fast, loud failure is the failure mode to choose.

**Why the result should be stock's arithmetic exactly.** The pad only ever added zeros:
`mx.pad` fills with 0.0, and the padded q/k/v are BF16, so the 8 extra head dims contribute
exactly 0.0 to every product. QK^T contracts over the head dim: the d=80 kernel runs 10
eight-wide MMA steps where d=72 runs 9, and the tenth adds 0.0 to an fp32 accumulator, which is
exact. P@V contracts over the key dim and produces one output column per value dim; columns
0..71 do not depend on columns 72..79, and stock slices `[..., :d]` anyway. The softmax is over
keys, not over the head dim, and the scores are unchanged, so the probabilities are unchanged.
Both kernels share the same `bq32_bk32_wm4_wn1` tiling, so the online-softmax key-block walk is
identical. Under `vision-set-level-1.25x-v1` the decisive check is
`median over cases of (candidate L2 / stock L2) <= 1.0`, which admits only a candidate that is
bit-exact to stock or strictly more accurate -- so bit-exactness is the whole bet, and it is
structural here rather than lucky.

**Stages it shrinks** (`reference/breakdown.json`, `shares_of_block.sdpa` x
`blocks_share_of_tower`; the pad and the output slice both live inside the measured `sdpa`
stage): SDPA is 9.8% of the tower at q1, 20.6% at q2, 38.5% at q3 and 47.4% at q4. Dropping the
pad removes 8 of the kernel's 80 head dims from both matmuls and from the K/V tile loads, so
the stage should shrink by about 72/80 = 10%, plus the pad/slice traffic that disappears with
it:

| cell | sdpa share of tower | gain at -10% | at -12% |
|---|---|---|---|
| q1 | 9.8% | 0.98% | 1.18% |
| q2 | 20.6% | 2.06% | 2.48% |
| q3 | 38.5% | 3.85% | 4.62% |
| q4 | 47.4% | 4.74% | 5.69% |

Weighted over the four cells at -10%: **~2.9% of the tower**, on top of the parent's measured
+4.99%. Together ~7.8% of the tower, and the tower is ~39.5% of the complete request
(8762 ms of 22 194 ms over the four cell rows), so **~0.969x weighted on the complete request**
-- inside the 0.98x promotion threshold with room, and inside the 0.985x all-four-rows-faster
threshold by a wide margin. Unit forecast: q1 ~0.99x, q2 ~0.98x, q3 ~0.96x, q4 ~0.95x,
~0.971x weighted.

ANE bytes: 0. No Core ML program, no `import ane`, no `create_vision` compile. Peak MLX memory
should *fall*: the pad allocates three extra tensors per block per image and the slice copies
the output back down, and both go away.

**Risks.** (1) `force_fused=True` raises if MLX's dispatch does not in fact cover d = 72 -- the
kernel symbol exists in the metallib, but whether the dispatch table keys on it cannot be
executed from this workspace. That is the main risk and it costs one job and about a minute.
(2) If the d=72 kernel is dispatched but its accumulation is not bit-identical to the d=80
kernel's (a different fragment layout for a 72-wide head dim would do it), the per-case ratios
land at ~1.0 and the median rule becomes a coin flip -- the exact failure mode of vis007.
(3) The d=72 kernel is *slower* than d=80 for some reason, e.g. a worse vectorisation of a
non-power-of-two head dim; then the unit medians come back at or above 1.0.
(4) Everything else is the parent, which was `admitted` with all five cells faster and
`bitwise_equal_to_base: 16`.

**The result that rejects it:** an error from `force_fused` (mechanism unavailable -- then the
padding is right and this direction is closed), or `quality_failed` with per-case ratios at
1.0 (not bit-exact), or per-cell medians at or above 1.0 (the kernel is slower).

**What is NOT claimed.** This does not touch the fused rope, the qkv/proj GEMMs, the MLPs, the
LayerNorms, the patch embed, the position embeddings or the merger, all of which are the
parent's or stock's. It removes padding work only.
"""
import mlx.core as mx
import mlx.nn as nn

_ROPE_SOURCE = r"""
    const uint P = uint(D) / 2u;
    const uint n = uint(qkv_shape[0]);
    const uint gid = thread_position_in_grid.x;
    if (gid >= n * uint(H) * P) {
        return;
    }
    const uint j = gid % P;
    const uint h = (gid / P) % uint(H);
    const uint t = gid / (P * uint(H));
    const uint stride = uint(H) * uint(D);
    const float c = float(cosv[t * P + j]);
    const float s = float(sinv[t * P + j]);
    const uint qb = t * (3u * stride) + h * uint(D);
    const float q0 = float(qkv[qb + j]);
    const float q1 = float(qkv[qb + j + P]);
    const float k0 = float(qkv[qb + stride + j]);
    const float k1 = float(qkv[qb + stride + j + P]);
    const uint ob = t * (2u * stride) + h * uint(D);
    const float qp = q0 * c;
    const float qm = q1 * s;
    const float qr = q1 * c;
    const float qs = q0 * s;
    const float kp = k0 * c;
    const float km = k1 * s;
    const float kr = k1 * c;
    const float ks = k0 * s;
    out[ob + j] = qp - qm;
    out[ob + j + P] = qr + qs;
    out[ob + stride + j] = kp - km;
    out[ob + stride + j + P] = kr + ks;
"""


def _rope_program(heads, head_dim):
    """One kernel for the whole model: H and D are the only template values and both are fixed."""
    return mx.fast.metal_kernel(
        name="vrope_exact_%dx%d" % (heads, head_dim),
        input_names=["qkv", "cosv", "sinv"],
        output_names=["out"],
        source=_ROPE_SOURCE,
        ensure_row_contiguous=True,
    )


def _rope(qkv, cosv, sinv, tokens, heads, head_dim, kernel):
    """Rotate q and k in place of the [T, 3*H*D] qkv projection output; v is left in qkv.

    The kernel returns FP32 and stock's own `astype(orig_dtype)` does the BF16 rounding, so
    the rounding is MLX's on both sides and cannot differ from stock's.
    """
    out = kernel(
        inputs=[qkv, cosv, sinv],
        template=[("H", heads), ("D", head_dim)],
        grid=(tokens * heads * (head_dim // 2), 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(tokens, 2 * heads * head_dim)],
        output_dtypes=[mx.float32],
    )[0]
    return out.astype(mx.bfloat16)


def _sdpa(q, k, v, scale):
    """The fused kernel at the native head dim: no pad to 80, no output slice.

    `ensure_fused_sdpa` (the stock path) pads to 80 first because of a hardcoded
    `fused_dims = (64, 80, 128)` list that predates MLX instantiating a d=72 kernel; this MLX
    has `steel_attention_<dtype>_bq32_bk32_bd72_bv72_wm4_wn1`, the same tile config as its
    d=80 kernel, so the pad is pure overhead. `force_fused=True` turns an unavailable kernel
    into an immediate error rather than a 2.5 GB unfused score matrix at q4.
    """
    return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, force_fused=True)


def _attention(attn, kernel, x, cu_seqlens, rotary_pos_emb):
    """Stock `Attention.__call__` with the rope chain fused and the SDPA pad dropped."""
    tokens = x.shape[0]
    heads = attn.num_heads
    head_dim = attn.head_dim
    freqs = rotary_pos_emb.reshape(tokens, -1)
    if freqs.shape[-1] != head_dim // 2 or tokens != freqs.shape[0]:
        return attn(x, cu_seqlens, rotary_pos_emb)      # unexpected layout: stay stock
    qkv = attn.qkv(x)
    qk = _rope(qkv, mx.cos(freqs), mx.sin(freqs), tokens, heads, head_dim, kernel)
    qk = qk.reshape(tokens, 2, heads, head_dim).transpose(1, 0, 2, 3)
    q = qk[0][None].transpose(0, 2, 1, 3)
    k = qk[1][None].transpose(0, 2, 1, 3)
    v = (
        qkv.reshape(tokens, 3, heads, head_dim)
        .transpose(1, 0, 2, 3)[2][None]
        .transpose(0, 2, 1, 3)
    )
    splits = [mx.split(t, cu_seqlens[1:-1].tolist(), axis=2) for t in (q, k, v)]
    outputs = [_sdpa(a, b, c, attn.scale) for a, b, c in zip(*splits)]
    output = mx.concatenate(outputs, axis=2)
    return attn.proj(output.transpose(0, 2, 1, 3).reshape(tokens, -1))


class _RopeSdpaAttention(nn.Module):
    """Stand-in for a block's Attention; the fused forward is bound in create_vision."""

    def __init__(self, attn, run):
        super().__init__()
        self.attn = attn
        self._run = run

    def __call__(self, x, cu_seqlens, rotary_pos_emb=None):
        return self._run(self.attn, x, cu_seqlens, rotary_pos_emb)


def create_vision(vision):
    attn0 = vision.blocks[0].attn
    heads = attn0.num_heads
    head_dim = attn0.head_dim
    kernel = _rope_program(heads, head_dim)

    def run_attn(attn, x, cu_seqlens, rotary_pos_emb):
        return _attention(attn, kernel, x, cu_seqlens, rotary_pos_emb)

    for block in vision.blocks:
        block.attn = _RopeSdpaAttention(block.attn, run_attn)

    def run(pixel_values, grid_thw):
        return vision(pixel_values, grid_thw)[0]

    return run


# ---- fixed by TASK.md: do not edit below this line ----
class _Tower(nn.Module):
    def __init__(self, vision, run):
        super().__init__()
        self.patch_embed = vision.patch_embed   # Model.get_input_embeddings reads patch_embed.proj.weight.dtype
        self._run = run

    def __call__(self, pixel_values, grid_thw, **kwargs):
        return self._run(pixel_values, grid_thw), []


def create(vision):
    return _Tower(vision, create_vision(vision))
