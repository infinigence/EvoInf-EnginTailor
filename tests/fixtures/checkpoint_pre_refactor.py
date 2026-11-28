# Frozen qualification fixture from cde9bd5768029ba830facf0eab862b6dba03ba51:enginetailor/models/qwen3/loader.py
# Original source SHA256: 0dac6788f77a94df6d491a5cb62340d06b55879c72f983c64723b8a3c04ce0ba
# Deliberately unchanged baseline, never imported by the runtime.
"""Load a Hugging Face Qwen3 checkpoint: config + safetensors weights.

No `transformers` dependency -- we read config.json ourselves and pull the raw
tensors straight out of the .safetensors shards. That is deliberately legible:
you can see exactly which tensors exist and where they go. A real engine adds
sharded/streamed/quantized loading on top, but this is the whole idea.
"""

from __future__ import annotations

import glob
import json
import os

import torch
from safetensors.torch import load_file


def find_model_dir(repo="Qwen/Qwen3-4B"):
    """Resolve a local model directory (no hub import).

    Order:
      1. ``ENGINETAILOR_MODEL_DIR`` (explicit path, e.g. /data/models/Qwen3-4B)
      2. ``repo`` itself if it is an existing directory with config.json
      3. Hugging Face hub cache under ``~/.cache/huggingface/hub/...``
    """
    candidates = []
    env = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip()
    if env:
        candidates.append(os.path.expanduser(env))
    if repo and os.path.isdir(os.path.expanduser(repo)):
        candidates.append(os.path.expanduser(repo))

    for path in candidates:
        if os.path.isfile(os.path.join(path, "config.json")):
            return path

    if "/" in repo and not repo.startswith((".", "/")):
        org, name = repo.split("/", 1)
        base = os.path.expanduser(
            f"~/.cache/huggingface/hub/models--{org}--{name}/snapshots"
        )
        snaps = sorted(glob.glob(os.path.join(base, "*")))
        if snaps:
            return snaps[-1]

    tried = candidates + ([f"HF cache for {repo}"] if "/" in repo else [])
    raise FileNotFoundError(
        f"{repo} not found (tried: {tried}). "
        f"Set ENGINETAILOR_MODEL_DIR=/path/to/weights or run: hf download {repo}"
    )


def load_qwen3(model_dir, device="cuda", dtype=torch.bfloat16):
    with open(os.path.join(model_dir, "config.json")) as f:
        cfg = json.load(f)

    weights = {}
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no .safetensors in {model_dir}")
    for shard in shards:
        for name, tensor in load_file(shard).items():
            weights[name] = tensor.to(device=device, dtype=dtype)

    # Small models tie the output projection to the input embedding.
    if cfg.get("tie_word_embeddings") and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]

    return cfg, weights
