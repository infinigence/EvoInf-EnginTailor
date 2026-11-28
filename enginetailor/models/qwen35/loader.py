"""Load Qwen3.5 checkpoints (text backbone only).

Strips ``model.language_model.*`` → ``model.*`` and ignores vision / MTP.
"""

from __future__ import annotations

import glob
import json
import os

import torch
from safetensors.torch import load_file

from enginetailor.models.qwen3.loader import find_model_dir as _find


def find_model_dir(repo="Qwen/Qwen3.5-2B"):
    return _find(repo)


def _text_config(cfg: dict) -> dict:
    if "text_config" in cfg:
        tc = dict(cfg["text_config"])
        # flatten rope for enginetailor readers
        if "rope_parameters" in tc:
            tc.setdefault("rope_theta", tc["rope_parameters"].get("rope_theta", 10_000_000))
        return tc
    return cfg


def _remap_language_model(weights: dict) -> dict:
    out = {}
    for name, tensor in weights.items():
        if name.startswith("model.language_model."):
            out["model." + name[len("model.language_model.") :]] = tensor
        elif name.startswith("model.visual.") or name.startswith("mtp."):
            continue
        elif name.startswith("model."):
            out[name] = tensor
    return out


def load_qwen35(model_dir, device="cuda", dtype=torch.bfloat16):
    with open(os.path.join(model_dir, "config.json")) as f:
        raw = json.load(f)
    cfg = _text_config(raw)

    weights = {}
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no .safetensors in {model_dir}")
    for shard in shards:
        for name, tensor in load_file(shard).items():
            weights[name] = tensor

    weights = _remap_language_model(weights)
    for name, tensor in list(weights.items()):
        weights[name] = tensor.to(device=device, dtype=dtype)

    if raw.get("tie_word_embeddings", cfg.get("tie_word_embeddings")) and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]

    return cfg, weights
