"""Shared Hugging Face config/safetensors I/O, without model-family policy.

The reader preserves the existing Qwen/Llama loader's tensor conversion and
embedding-tying behavior. Target callers pass a pinned directory explicitly;
``find_model_dir`` is only the legacy CLI's environment/cache convenience.
Checkpoint identity verification and target-specific packing belong to the
caller, not to this reader.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file


def find_model_dir(repo="Qwen/Qwen3-4B"):
    """Preserve the legacy explicit-path, local-path, then HF-cache lookup."""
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
        snapshots = sorted(glob.glob(os.path.join(base, "*")))
        if snapshots:
            return snapshots[-1]
    tried = candidates + ([f"HF cache for {repo}"] if "/" in repo else [])
    raise FileNotFoundError(
        f"{repo} not found (tried: {tried}). "
        f"Set ENGINETAILOR_MODEL_DIR=/path/to/weights or run: hf download {repo}"
    )


def load_safetensors_checkpoint(
    model_dir: str | os.PathLike[str],
    device="cuda",
    dtype=torch.bfloat16,
):
    """Read config and sorted shards, returning an independently owned mapping.

    Tensors are converted exactly as in the legacy loader. Missing tied output
    weights alias the embedding tensor; an explicit output tensor is retained.
    This function does not resolve a model name, download files, mutate the
    checkpoint, or select a runtime implementation.
    """
    model_dir = os.fspath(model_dir)
    with (Path(model_dir) / "config.json").open() as stream:
        config = json.load(stream)
    weights = {}
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"no .safetensors in {model_dir}")
    for shard in shards:
        for name, tensor in load_file(shard).items():
            weights[name] = tensor.to(device=device, dtype=dtype)
    if config.get("tie_word_embeddings") and "lm_head.weight" not in weights:
        weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
    return config, weights


def verify_snapshot(snapshot, manifest):
    """Require a user-provided SHA256 inventory; never discover/download weights."""
    root = Path(snapshot).expanduser().resolve(strict=True)
    expected = json.loads(Path(manifest).read_text())
    if not isinstance(expected, dict) or not expected:
        raise ValueError("snapshot manifest must map relative filenames to SHA256")
    required = {"config.json"} | {p.name for p in root.glob("*.safetensors")}
    required |= {
        p.name
        for p in root.iterdir()
        if p.is_file()
        and (
            p.name.startswith(
                ("tokenizer", "special_tokens", "added_tokens", "generation_config")
            )
            or p.name in ("chat_template.jinja", "vocab.json", "merges.txt")
            or p.name.endswith(".model")
        )
    }
    required |= {
        str(p.relative_to(root))
        for p in (root / "chat_templates").glob("**/*")
        if p.is_file()
    }
    if (
        not any(name.endswith(".safetensors") for name in required)
        or not required <= expected.keys()
    ):
        raise ValueError(
            "manifest must cover config, all weight shards and tokenizer assets"
        )
    for name, digest in expected.items():
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("manifest names must be relative paths without traversal")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"invalid SHA256: {name}")
        h = hashlib.sha256()
        with (root / name).open("rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        if h.hexdigest() != digest.lower():
            raise ValueError(f"snapshot hash mismatch: {name}")
    return root
