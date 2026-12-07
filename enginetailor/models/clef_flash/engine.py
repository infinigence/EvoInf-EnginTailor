"""Clef GPU+ANE frontier on all 32 layers (MLPs on GPU + Neural Engine, GDN mixers, attention projections).

`load` installs the frontier qualified for this chip (`chip.frontier`): `m1pro_mlp_frontier.py` on the Apple M1 Pro,
`m4_mlp_frontier.py` on the Apple M4. Any other chip raises.

Image requests additionally reach the vision tower, which has its own frontier per chip
(`VISION_FRONTIERS`): `m4_vision_frontier.py` beside the M4 decoder frontier on the Apple M4. The M1 Pro has no
qualified vision frontier and keeps the stock tower -- a frontier is installed where it was
measured, never where it merely imports.
"""
from .loader import load_stock

# The harness's persistent-memory guard for each frontier, with its install-check label.
# m1pro_mlp_frontier: measured install growth 128 bytes (2026-10-17): the GPU share's Q4 slices are lazy and the ANE share's
# int8 weights (~2.2 GB over 32 layers) live in Core ML, outside MLX. The down-projection column slices
# materialize on the first request; the gate's repeated-request memory plateau probe covers growth after that.
# m4_mlp_frontier: decodes its GPU share's up and down weights once at install (FP16, GPU_NEURONS x 4096 each per
# layer) and keeps the gathered Q4 rows of up (GPU_NEURONS rows of 512 words plus BF16 scales and biases).
# The ANE share's weights live in Core ML, outside MLX. The gate's Q4 rows materialize on the first
# request; the gate's repeated-request memory plateau probe covers growth after that.
# The bound is derived from the frontier's own split rather than written as a literal keyed to one
# share: the split can move (#300's CLEF_ANE_INT8 override and #599's opt-in 7168 measurement,
# GPU 5408 -> 3872, 2688 or 12288), and a literal keyed to the old share would silently stop
# bounding anything, since a smaller GPU share only ever grows less.
def _m4_slack(frontier):
    gpu_neurons = 12288 - frontier._ANE_INT8 - frontier._ANE_FP16
    return 32 * (2 * gpu_neurons * 4096 * 2 + gpu_neurons * (512 * 4 + 2 * 64 * 2)) + (64 << 20)


PERSISTENT_SLACK = {
    "m1pro_mlp_frontier": lambda frontier: 64 << 20,
    "m4_mlp_frontier": _m4_slack,
}
LABELS = {"m1pro_mlp_frontier": "M1PRO_MLP_FRONTIER", "m4_mlp_frontier": "M4_MLP_FRONTIER"}

# The vision-tower frontier that ships beside each decoder frontier, keyed by the decoder's name.
# m4_vision_frontier is qualified on the Apple M4 only (owner evidence 2026-10-18, M4 mini 16 GB): unit quality
# 16/16 cases bitwise equal to stock against the FP32 oracle, and the transfer gate beside m4_mlp_frontier
# kept text invariance identical with 0 tower calls. The M1 Pro lane has no entry because no such run exists on
# the M1 Pro -- an absent measurement is an absent frontier, not a default-on one.
VISION_FRONTIERS = {"m4_mlp_frontier": "m4_vision_frontier"}


class _Layers:
    """The `stack` that a frontier's create expects: the model's decoder layers."""

    def __init__(self, layers):
        self.layers = layers

    def run(self, x):
        raise RuntimeError("the engine calls the model, not the stack")


def prefill_or_stock_gdn_type():
    """The frontier's (C14's) GDN mixer for one-sequence BF16 GPU prefill without mask or cache, else the stock mixer."""
    import mlx.core as mx
    import mlx.nn as nn

    class PrefillOrStockGDN(nn.Module):
        def __init__(self, fast, stock):
            super().__init__()
            self.fast, self.stock = fast, stock

        def __call__(self, inputs, mask=None, cache=None):
            if (
                cache is not None or mask is not None or self.stock.training
                or inputs.shape[0] != 1 or not 1 < inputs.shape[1] <= 4096
                or inputs.dtype != mx.bfloat16 or mx.default_device() != mx.gpu
            ):
                return self.stock(inputs, mask=mask, cache=cache)
            return self.fast(inputs)

    return PrefillOrStockGDN


def load(snapshot):
    import importlib
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from . import chip

    name = chip.frontier()   # before the Core ML import: an unqualified chip gets the chip error
    from . import ane
    frontier = importlib.import_module(f"{__package__}.{name}")
    label, slack = LABELS[name], PERSISTENT_SLACK[name](frontier)

    previous_cache_limit = mx.set_cache_limit(1 << 30)
    print(f"CLEF CACHE LIMIT old={previous_cache_limit} new={1 << 30}", flush=True)
    model, identity = load_stock(snapshot)
    layers = model._text_model.layers
    stock_gdn = {i: layer.linear_attn for i, layer in enumerate(layers) if layer.is_linear}
    before = {id(v) for _, v in tree_flatten(model.backbone.parameters())}
    mx.synchronize()
    active = mx.get_active_memory()
    frontier.create(_Layers(layers))
    ane.seal()
    gdn_type = prefill_or_stock_gdn_type()
    for i, stock in stock_gdn.items():
        layers[i].linear_attn = gdn_type(layers[i].linear_attn, stock)
    mx.synchronize()
    after = {id(v) for _, v in tree_flatten(model.backbone.parameters())}
    grown = mx.get_active_memory() - active
    if len(stock_gdn) != 24 or not after <= before or grown > slack:
        raise ValueError(f"Clef {label} install copied parameters or kept {grown} bytes")
    print(f"CLEF {label.upper()} STACK SELECTED", len(layers), "LAYERS", len(stock_gdn), "GDN; MLX persistent growth", grown,
          "ANE programs", ane.COUNTS["programs"], "compiled", ane.COUNTS["compiles"], "cached", ane.COUNTS["cache_hits"],
          "ANE weight bytes", ane.COUNTS["weight_bytes"], flush=True)
    # The vision tower is a separate frontier on a separate schedule: it wraps the stock tower's
    # blocks in place, with no weight copy and no Neural Engine program, and only requests carrying
    # images reach it (Model.get_input_embeddings with pixel values). A chip without a qualified
    # vision run keeps the stock tower untouched.
    vision_name = VISION_FRONTIERS.get(name)
    if vision_name:
        vision = importlib.import_module(f"{__package__}.{vision_name}")
        tower = model.backbone.vision_tower
        tower_parameters = {id(v) for _, v in tree_flatten(tower.parameters())}
        model.backbone.vision_tower = vision.create(tower)
        # The same check the decoder install gets: the frontier may rebind the forward, never the
        # weights. An id-set change here means a copy, and a copied tower is a different model.
        if {id(v) for _, v in tree_flatten(tower.parameters())} != tower_parameters:
            raise ValueError(f"Clef {vision_name} install changed the vision tower's parameters")
        print(f"CLEF {vision_name.upper()} VISION TOWER SELECTED", len(tower.blocks), "BLOCKS", flush=True)
    return model, identity
