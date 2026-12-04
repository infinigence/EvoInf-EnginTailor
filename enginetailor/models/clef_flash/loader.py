"""Validate and load the unchanged local stock model with its VLM backbone."""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

from .contract import DEFAULT_SNAPSHOT, MODEL, REVISION, REFERENCE_SHA256, sha256, snapshot_path
from .snapshot_contract import ASSETS

VERSIONS = {"mlx": "0.32.3", "mlx-lm": "0.32.0", "mlx-vlm": "0.7.4"}


def validate_snapshot(snapshot=DEFAULT_SNAPSHOT):
    root = snapshot_path(snapshot)
    files = {}
    for name, expected in ASSETS.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != expected["size"]:
            raise ValueError(f"missing or wrong-sized pinned asset: {name}")
        digest = sha256(path)
        if expected["sha256"]:
            if digest != expected["sha256"]:
                raise ValueError(f"asset hash mismatch: {name}")
        else:
            payload = path.read_bytes()
            git_blob = hashlib.sha1(f"blob {len(payload)}\0".encode() + payload).hexdigest()
            if git_blob != expected["git_blob"]:
                raise ValueError(f"asset Git blob mismatch: {name}")
        files[name] = {"sha256": digest, "size": path.stat().st_size}
    reference = Path(__file__).with_name("reference.py")
    if sha256(reference) != REFERENCE_SHA256:
        raise ValueError("protected upstream reference changed")
    if files["clef_mlx.py"]["sha256"] != REFERENCE_SHA256:
        raise ValueError("snapshot loader differs from protected reference")
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    if not any(k.startswith(("vision_tower", "model.visual")) for k in index):
        raise ValueError("pinned VLM checkpoint lost its vision tower")
    return root, {"model": MODEL, "revision": REVISION, "files": files, "backbone_weight_keys": sorted(index)}


def load_stock(snapshot=DEFAULT_SNAPSHOT):
    root, identity = validate_snapshot(snapshot)
    versions = {name: importlib.metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS:
        raise ValueError(f"runtime version mismatch: {versions}")
    from . import reference
    import mlx.core as mx
    from mlx.utils import tree_flatten

    model = reference.load(root, backend="vlm", head_dtype=mx.bfloat16)
    mx.eval(model.backbone.parameters(), model.head.parameters())
    identity.update(versions=versions, backend="vlm", head_dtype="bfloat16",
                    reference_sha256=REFERENCE_SHA256,
                    head_weight_keys=sorted(k for k, _ in tree_flatten(model.head.parameters())),
                    callables={"model": type(model).__module__ + "." + type(model).__qualname__,
                               "backbone": type(model.backbone).__module__ + "." + type(model.backbone).__qualname__,
                               "text_model": type(model._text_model).__module__ + "." + type(model._text_model).__qualname__,
                               "joint_head": type(model.head).__module__ + "." + type(model.head).__qualname__})
    return model, identity
