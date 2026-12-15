"""Trusted, separately frozen MiniCPM5 official BF16 DSpark experiment pins."""
from __future__ import annotations

import json
import math
from pathlib import Path
import struct

from .contract import ROOT, sha256_file

TARGET_DIR = ROOT / "targets/minicpm5-2b-m4-bf16-agent-v1/dspark"
REFERENCE_PATH = TARGET_DIR / "reference/oracle.json"
REFERENCE_SHA256 = "173a02d294dc5317acd5001b08e04aa1c8426cedf1c2fd68052f00d989f8ecfe"
ORIGINAL_SHA256 = "36609a05864fa86fcb2a7d94aabfef4c41b239ea8fa282b42c3e59f1d07cf412"
ORIGINAL_WORKER_SHA256 = "1a59c6a3b930472f2772a9624fb5ac30f0063cc882483bb8ab9ce0c611f76497"
DRAFT_MODEL = "openbmb/MiniCPM5-2B-DSpark"
DRAFT_REVISION = "114a20fdbf53220712c7fbdd7dccddbf1dedebb4"
DRAFT_SHA256 = "ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97"
DRAFT_CONFIG_SHA256 = "bfbcab77ce2b466928deeb23109e7ff7738639c499d45f2c15941743b475d14b"
DRAFT_SIZE = 647558522
BLOCK_SIZE = 7
TAPS = [1, 10, 20, 30, 39]
# BLOCK_SIZE is the official drafter's trained geometry and is checked against
# its config.json, so forward_block always feeds seven rows. How many of those
# rows the Markov head turns into proposals is separate and selectable; the
# round then verifies that many plus the pending token.
SUPPORTED_PROPOSALS = (1, 3, 7)
# The count offered per round when a caller does not select one. Three, because
# of the width it implies rather than the proposals themselves: a round verifies
# proposals + 1 target rows, and row width alone decides whether the target
# agrees with one-row greedy decoding. Widths 2 and 4 are bit-identical to it;
# width 8 is not, and reproduces four diverging suite cases on its own even with
# proposals removed from the loop entirely, which places the cause in the M=8
# path rather than in drafting. Three therefore stays on a width measured exact,
# where seven sits on the one width measured not to be, and the two run within
# noise of each other (33.01 vs 33.13 ms/token median, IQR 0.65 vs 0.89). See
# runs/minicpm5-244-dspark-width-20261109/ for the width isolation.
DEFAULT_PROPOSALS = 3
# How the Markov head's [130560, 256] output projection is carried at runtime.
# This is a kernel choice applied to the loaded network, not a checkpoint
# choice: the official BF16 weights are still the only ones admitted, still
# verified byte for byte, and `draft_identity` still rejects any checkpoint
# carrying quantization metadata.
SUPPORTED_MARKOV_W2_PRECISIONS = ("bf16", "q8")
MARKOV_W2_GROUP_SIZE = 64
# Eight-bit, because it is free in behaviour and not merely cheap. `propose`
# reads this whole projection once per proposal in a serial loop, which is more
# weight traffic per round than the drafter's own five transformer layers, and
# 8-bit affine quantization of it flipped zero argmaxes: the drafter's proposals
# were bit-identical to BF16 on all 160 measured (case, repeat) pairs, with
# identical accepted/proposed/rounds counts. The 4-bit arm is the faster kernel
# and the worse drafter, giving its extra 0.76 ms/round back as a 1.38%
# acceptance drop. Correctness never rested on this: `DSparkEngine.generate`
# publishes only tokens the target verified, so the projection's precision can
# cost acceptance rate and nothing else. See
# runs/minicpm5-274-markov-quant-20261110/ for the measurement.
DEFAULT_MARKOV_W2_PRECISION = "q8"


def verify_width(proposals):
    """Target rows one round verifies: the proposals plus the pending token.

    Derived from the selected count rather than fixed to the drafter geometry,
    because the drafter always computes seven rows while only `proposals` of
    them are offered.
    """
    if proposals not in SUPPORTED_PROPOSALS:
        raise ValueError("unsupported proposal count")
    return proposals + 1


def expected_tensor_shapes():
    shapes = {"fc.weight": [2048, 10240], "hidden_norm.weight": [2048],
              "norm.weight": [2048], "confidence_head.proj.weight": [1, 2304],
              "confidence_head.proj.bias": [1],
              "markov_head.markov_w1.weight": [130560, 256],
              "markov_head.markov_w2.weight": [130560, 256]}
    layer = {"input_layernorm.weight": [2048], "post_attention_layernorm.weight": [2048],
             "self_attn.q_norm.weight": [128], "self_attn.k_norm.weight": [128],
             "self_attn.q_proj.weight": [2048, 2048], "self_attn.k_proj.weight": [256, 2048],
             "self_attn.v_proj.weight": [256, 2048], "self_attn.o_proj.weight": [2048, 2048],
             "mlp.gate_proj.weight": [6144, 2048], "mlp.up_proj.weight": [6144, 2048],
             "mlp.down_proj.weight": [2048, 6144]}
    for i in range(5):
        shapes.update({f"layers.{i}.{name}": shape for name, shape in layer.items()})
    return shapes


def validate_draft_header(header):
    tensors = {k: v for k, v in header.items() if k != "__metadata__"}
    shapes = expected_tensor_shapes()
    if set(tensors) != set(shapes):
        raise ValueError("official drafter tensor inventory mismatch")
    end = 0
    for name, shape in shapes.items():
        row = tensors[name]
        lo, hi = row.get("data_offsets", [None, None])
        if row.get("dtype") != "BF16" or row.get("shape") != shape:
            raise ValueError(f"official BF16 drafter geometry mismatch: {name}")
        if type(lo) is not int or type(hi) is not int or hi - lo != 2 * math.prod(shape):
            raise ValueError(f"official drafter byte range mismatch: {name}")
    for row in sorted(tensors.values(), key=lambda row: row["data_offsets"][0]):
        lo, hi = row["data_offsets"]
        if lo != end:
            raise ValueError("official drafter tensor byte ranges overlap or leave gaps")
        end = hi
    if end != 647552002 or sum(math.prod(s) for s in shapes.values()) != 323776001:
        raise ValueError("official drafter parameter count mismatch")
    return tensors


def draft_identity(path):
    """CPU validation; never load weights, quantize, install or access a device."""
    path = Path(path).expanduser().resolve(strict=True)
    config_path = path / "config.json"
    if sha256_file(config_path) != DRAFT_CONFIG_SHA256:
        raise ValueError("official DSpark exact config identity mismatch")
    config = json.loads(config_path.read_text())
    pins = {"architectures": ["Qwen3DSparkModel"], "model_type": "qwen3",
            "hidden_size": 2048, "intermediate_size": 6144, "num_hidden_layers": 5,
            "num_attention_heads": 16, "num_key_value_heads": 2, "head_dim": 128,
            "vocab_size": 130560, "draft_vocab_size": 130560, "block_size": BLOCK_SIZE,
            "target_layer_ids": TAPS, "num_target_layers": 42, "dtype": "bfloat16",
            "mask_token_id": 75982, "markov_rank": 256, "markov_head_type": "vanilla",
            "projector_type": "dspark", "rms_norm_eps": 1e-6,
            "rope_parameters": {"rope_theta": 5000000, "rope_type": "default"}}
    if any(config.get(k) != v for k, v in pins.items()) or any(
            key in config for key in ("quantization", "quantization_config")):
        raise ValueError("official unquantized DSpark config mismatch")
    weights = path / "model.safetensors"
    if weights.stat().st_size != DRAFT_SIZE or sha256_file(weights) != DRAFT_SHA256:
        raise ValueError("official DSpark full weight identity mismatch")
    with weights.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        if not 0 < length < 1024 * 1024:
            raise ValueError("invalid DSpark safetensors header size")
        header = json.loads(stream.read(length))
    tensors = validate_draft_header(header)
    if 8 + length + 647552002 != DRAFT_SIZE:
        raise ValueError("official DSpark payload size mismatch")
    # Content hash binds this exact official revision even in an isolated cache.
    return {"model": DRAFT_MODEL, "revision": DRAFT_REVISION, "path": str(path),
            "weights_sha256": DRAFT_SHA256, "config_sha256": sha256_file(path / "config.json"),
            "bytes": DRAFT_SIZE, "parameters": 323776001, "tensors": len(tensors),
            "dtype": "BF16", "block_size": BLOCK_SIZE, "target_layer_ids": TAPS}
