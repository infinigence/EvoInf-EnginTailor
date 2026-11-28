"""Selective Qwen3.5-MoE checkpoint loader and capacity estimator.

The manifest path deliberately has no torch import and reads only JSON plus the
safetensors headers.  Runtime loading is shard indexed and yields one requested
tensor at a time; it never materializes the checkpoint as a CPU state dict and
never creates a BF16 mirror of the native FP8 weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator


_DTYPE_BYTES = {
    "BOOL": 1,
    "I8": 1,
    "U8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

TEXT_PREFIX = "model.language_model."
LM_HEAD = "lm_head.weight"
EXCLUDED_PREFIXES = ("model.visual.", "mtp.")
PINNED_REVISION = "a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9"
PINNED_CONFIG_SHA256 = "008eaf274520a2bacb88cecce50988685f4887643c8bc760514dac2c54f4cca9"
PINNED_INDEX_SHA256 = "bd24760f446be23cbae265215375ce0f08cec6c2be00149931631b3981f59d23"
PINNED_TEXT_TENSORS = 74_763
PINNED_TEXT_NBYTES = 123_706_066_944


def tensor_role(name: str) -> str:
    if name == LM_HEAD:
        return "lm_head"
    if "embed_tokens" in name:
        return "embedding"
    if ".experts." in name:
        return "routed_experts"
    if "shared_expert" in name:
        return "shared_expert"
    if ".self_attn." in name:
        return "full_attention"
    if ".linear_attn." in name:
        return "gdn"
    if ".mlp.gate.weight" in name:
        return "router"
    return "norms_misc"


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shard: str
    shape: tuple[int, ...]
    dtype: str
    nbytes: int

    def to_json(self) -> dict:
        row = asdict(self)
        row["shape"] = list(self.shape)
        return row


@dataclass(frozen=True)
class CheckpointManifest:
    model_dir: str
    revision: str
    config_sha256: str
    index_sha256: str
    tensors: tuple[TensorSpec, ...]
    excluded_tensor_count: int
    excluded_nbytes: int
    excluded_prefix_counts: tuple[tuple[str, int], ...]

    @property
    def tensor_count(self) -> int:
        return len(self.tensors)

    @property
    def total_nbytes(self) -> int:
        return sum(row.nbytes for row in self.tensors)

    @property
    def dtype_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(row.dtype for row in self.tensors).items()))

    @property
    def dtype_nbytes(self) -> dict[str, int]:
        totals: defaultdict[str, int] = defaultdict(int)
        for row in self.tensors:
            totals[row.dtype] += row.nbytes
        return dict(sorted(totals.items()))

    @property
    def role_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(tensor_role(row.name) for row in self.tensors).items()))

    @property
    def role_nbytes(self) -> dict[str, int]:
        totals: defaultdict[str, int] = defaultdict(int)
        for row in self.tensors:
            totals[tensor_role(row.name)] += row.nbytes
        return dict(sorted(totals.items()))

    def to_json(self) -> dict:
        return {
            "schema_version": 1,
            "model_dir": self.model_dir,
            "revision": self.revision,
            "config_sha256": self.config_sha256,
            "index_sha256": self.index_sha256,
            "tensor_count": self.tensor_count,
            "total_nbytes": self.total_nbytes,
            "dtype_counts": self.dtype_counts,
            "dtype_nbytes": self.dtype_nbytes,
            "role_counts": self.role_counts,
            "role_nbytes": self.role_nbytes,
            "excluded_tensor_count": self.excluded_tensor_count,
            "excluded_nbytes": self.excluded_nbytes,
            "excluded_prefix_counts": dict(self.excluded_prefix_counts),
            "tensors": [row.to_json() for row in self.tensors],
        }


def find_model_dir(model_dir: str | os.PathLike[str] | None = None) -> Path:
    raw = str(model_dir or os.environ.get("ENGINETAILOR_MODEL_DIR", "")).strip()
    if not raw:
        raise FileNotFoundError("set ENGINETAILOR_MODEL_DIR to the pinned Qwen3.5 checkpoint")
    path = Path(raw).expanduser().resolve()
    for required in ("config.json", "model.safetensors.index.json"):
        if not (path / required).is_file():
            raise FileNotFoundError(f"missing {required} under {path}")
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_header(path: Path) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(8)
        if len(raw) != 8:
            raise ValueError(f"truncated safetensors prefix: {path}")
        header_len = struct.unpack("<Q", raw)[0]
        if header_len <= 0 or header_len > path.stat().st_size - 8:
            raise ValueError(f"invalid safetensors header length in {path}")
        raw_header = stream.read(header_len)
    try:
        header = json.loads(raw_header)
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid safetensors header JSON in {path}") from error
    if not isinstance(header, dict):
        raise ValueError(f"non-object safetensors header in {path}")
    return header


def is_text_tensor(name: str) -> bool:
    return name == LM_HEAD or name.startswith(TEXT_PREFIX)


def _prefix_class(name: str) -> str:
    for prefix in EXCLUDED_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return "other"


def build_manifest(model_dir: str | os.PathLike[str] | None = None) -> CheckpointManifest:
    root = find_model_dir(model_dir)
    config_path = root / "config.json"
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("model.safetensors.index.json has no non-empty weight_map")

    headers: dict[str, dict] = {}
    for shard in sorted(set(weight_map.values())):
        shard_path = root / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"index references missing shard {shard}")
        headers[shard] = _read_header(shard_path)

    rows: list[TensorSpec] = []
    excluded_count = 0
    excluded_nbytes = 0
    excluded_prefix_counts: Counter[str] = Counter()
    header_names: set[str] = set()
    for shard, header in headers.items():
        header_names.update(name for name in header if name != "__metadata__")

    index_names = set(weight_map)
    if header_names != index_names:
        missing = sorted(index_names - header_names)[:5]
        extra = sorted(header_names - index_names)[:5]
        raise ValueError(f"index/header name mismatch: missing={missing}, extra={extra}")

    for name in sorted(weight_map):
        shard = weight_map[name]
        raw = headers[shard][name]
        dtype = raw.get("dtype")
        shape = tuple(int(dim) for dim in raw.get("shape", ()))
        offsets = raw.get("data_offsets")
        if dtype not in _DTYPE_BYTES or not shape or len(offsets or ()) != 2:
            raise ValueError(f"invalid tensor header for {name}: {raw}")
        nbytes = int(offsets[1]) - int(offsets[0])
        expected = math.prod(shape) * _DTYPE_BYTES[dtype]
        if nbytes != expected:
            raise ValueError(f"byte accounting mismatch for {name}: {nbytes} != {expected}")
        if is_text_tensor(name):
            rows.append(TensorSpec(name, shard, shape, dtype, nbytes))
        else:
            excluded_count += 1
            excluded_nbytes += nbytes
            excluded_prefix_counts[_prefix_class(name)] += 1

    unexpected = [key for key in excluded_prefix_counts if key == "other"]
    if unexpected:
        names = sorted(name for name in index_names if not is_text_tensor(name) and _prefix_class(name) == "other")
        raise ValueError(f"unclassified non-text tensors: {names[:10]}")

    manifest = CheckpointManifest(
        model_dir=str(root),
        revision=root.name,
        config_sha256=_sha256(config_path),
        index_sha256=_sha256(index_path),
        tensors=tuple(rows),
        excluded_tensor_count=excluded_count,
        excluded_nbytes=excluded_nbytes,
        excluded_prefix_counts=tuple(sorted(excluded_prefix_counts.items())),
    )
    pinned = (
        manifest.revision == PINNED_REVISION
        and manifest.config_sha256 == PINNED_CONFIG_SHA256
        and manifest.index_sha256 == PINNED_INDEX_SHA256
        and manifest.tensor_count == PINNED_TEXT_TENSORS
        and manifest.total_nbytes == PINNED_TEXT_NBYTES
    )
    if not pinned:
        raise ValueError(
            "checkpoint does not match the pinned Qwen3.5-122B-A10B-FP8 closure: "
            f"revision={manifest.revision}, config={manifest.config_sha256}, "
            f"index={manifest.index_sha256}, tensors={manifest.tensor_count}, "
            f"bytes={manifest.total_nbytes}"
        )
    return manifest


def load_config(model_dir: str | os.PathLike[str] | None = None) -> dict:
    """Return only the text config plus quantization metadata."""
    root = find_model_dir(model_dir)
    config = json.loads((root / "config.json").read_text())
    text = dict(config["text_config"])
    text["quantization_config"] = dict(config["quantization_config"])
    text["checkpoint_architectures"] = tuple(config.get("architectures", ()))
    text["tie_word_embeddings"] = bool(config.get("tie_word_embeddings", False))
    return text


def iter_tensors(
    names: Iterable[str],
    model_dir: str | os.PathLike[str] | None = None,
    *,
    device: str = "cpu",
) -> Iterator[tuple[str, object]]:
    """Yield requested tensors in shard order without a checkpoint-sized dict.

    Dtypes are preserved, including E4M3 and BF16 inverse-scale blocks.  The
    safetensors module is imported lazily so manifest-only use never imports
    torch and never initializes CUDA.
    """
    from safetensors import safe_open  # noqa: PLC0415

    root = find_model_dir(model_dir)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    requested = tuple(dict.fromkeys(names))
    unknown = sorted(set(requested) - set(index))
    if unknown:
        raise KeyError(f"unknown checkpoint tensors: {unknown[:8]}")
    by_shard: defaultdict[str, list[str]] = defaultdict(list)
    for name in requested:
        if not is_text_tensor(name):
            raise ValueError(f"refusing excluded tensor {name}")
        by_shard[index[name]].append(name)
    for shard in sorted(by_shard):
        with safe_open(root / shard, framework="pt", device=device) as handle:
            for name in by_shard[shard]:
                yield name, handle.get_tensor(name)


def estimate_memory(
    manifest: CheckpointManifest,
    *,
    batch_size: int,
    context: int = 32768,
    decode_steps: int = 128,
    graph_private_pool_mib: int = 8192,
    allocator_reserve_mib: int = 4096,
) -> dict:
    """Conservative static capacity ledger for one B16 or B32 engine."""
    bf16 = 2
    n_full, n_linear = 12, 36
    n_kv, head_dim = 2, 256
    linear_heads, linear_dim, conv_channels, conv_width = 64, 128, 12288, 4
    scale_widening = sum(
        row.nbytes
        for row in manifest.tensors
        if row.dtype == "BF16" and row.name.endswith(".weight_scale_inv")
    )
    weights = manifest.total_nbytes + scale_widening
    max_tokens = context + decode_steps
    full_kv = n_full * 2 * batch_size * max_tokens * n_kv * head_dim * bf16
    conv_state = n_linear * batch_size * conv_channels * conv_width * bf16
    recurrent_state = n_linear * batch_size * linear_heads * linear_dim * linear_dim * bf16

    # Largest bounded live workspaces: one prefill chunk, route expansion,
    # dense/expert GEMM outputs, logits/feedback, and attention temporaries.
    prefill_chunk_tokens = batch_size * 1024
    hidden = 3072
    route_slots = prefill_chunk_tokens * 8
    routing = prefill_chunk_tokens * 256 * 4 + route_slots * (2 + 4)
    permutation = route_slots * hidden * bf16
    gemm = route_slots * 2048 * bf16 + route_slots * 1024 * bf16
    attention = batch_size * 32 * 1024 * head_dim * bf16
    logits = batch_size * 248320 * bf16 + batch_size * 128 * 8
    workspaces = routing + permutation + gemm + attention + logits
    graph_pool = graph_private_pool_mib * 2**20
    reserve = allocator_reserve_mib * 2**20
    total = weights + full_kv + conv_state + recurrent_state + workspaces + graph_pool + reserve
    device = 183359 * 2**20
    return {
        "batch_size": batch_size,
        "context": context,
        "decode_steps": decode_steps,
        "state_capacity_tokens": max_tokens,
        "loaded_text_tensors_checkpoint": manifest.total_nbytes,
        "loaded_text_tensors_by_role": manifest.role_nbytes,
        "fp32_inverse_scale_widening": scale_widening,
        "loaded_text_tensors_runtime": weights,
        "full_attention_kv": full_kv,
        "gdn_convolution_state": conv_state,
        "gdn_recurrent_state": recurrent_state,
        "routing_permutation_gemm_attention_logits_workspaces": workspaces,
        "cuda_graph_private_pool": graph_pool,
        "allocator_reserve": reserve,
        "estimated_total": total,
        "device_capacity": device,
        "safety_margin": device - total,
        "fits": total < device,
    }


_EXPERT_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
    r"(gate_proj|up_proj|down_proj)\.(weight|weight_scale_inv)$"
)


def load_qwen35_weights(
    model_dir: str | os.PathLike[str] | None = None,
    *,
    device: str = "cuda",
    progress: bool = True,
):
    """Stream the exact text closure into its final native runtime layout.

    Expert tensors are copied directly into per-layer fused-MoE storage.  The
    only dictionary retained contains the few hundred non-expert tensors; no
    74k-entry CPU state dict and no dequantized weight mirror ever exists.
    """
    import torch  # noqa: PLC0415

    from enginetailor.backends.qwen35_moe import (  # noqa: PLC0415
        DenseFP8Weight,
        ExpertFP8Weight,
    )
    from enginetailor.models.qwen35.model_moe import Qwen35Weights  # noqa: PLC0415

    manifest = build_manifest(model_dir)
    config = load_config(model_dir)
    specs = {row.name: row for row in manifest.tensors}
    names = tuple(specs)
    raw: dict[str, torch.Tensor] = {}
    experts: list[dict[str, torch.Tensor] | None] = [None] * 48
    loaded_nbytes = 0

    def expert_storage(layer: int) -> dict[str, torch.Tensor]:
        storage = experts[layer]
        if storage is None:
            storage = {
                "w13": torch.empty((256, 2048, 3072), dtype=torch.float8_e4m3fn, device=device),
                "w13s": torch.empty((256, 16, 24), dtype=torch.float32, device=device),
                "w2": torch.empty((256, 3072, 1024), dtype=torch.float8_e4m3fn, device=device),
                "w2s": torch.empty((256, 24, 8), dtype=torch.float32, device=device),
            }
            experts[layer] = storage
        return storage

    for count, (name, value) in enumerate(iter_tensors(names, model_dir, device="cpu"), 1):
        match = _EXPERT_RE.match(name)
        if match:
            layer, expert = int(match[1]), int(match[2])
            role, field = match[3], match[4]
            storage = expert_storage(layer)
            if role == "down_proj":
                target = storage["w2s" if field == "weight_scale_inv" else "w2"][expert]
            else:
                offset = 0 if role == "up_proj" else 1024
                key = "w13s" if field == "weight_scale_inv" else "w13"
                width = 8 if field == "weight_scale_inv" else 1024
                divisor = 128 if field == "weight_scale_inv" else 1
                start = offset // divisor
                target = storage[key][expert, start : start + width]
            target.copy_(value)
        else:
            raw[name] = value.to(device=device)
        loaded_nbytes += specs[name].nbytes
        if progress and count % 4096 == 0:
            print(f"[qwen35 loader] {count}/{len(names)} tensors, {loaded_nbytes / 2**30:.2f} GiB source")

    if loaded_nbytes != manifest.total_nbytes:
        raise RuntimeError(f"incomplete load: {loaded_nbytes} != {manifest.total_nbytes}")
    if any(storage is None for storage in experts):
        missing = [i for i, storage in enumerate(experts) if storage is None]
        raise RuntimeError(f"missing expert layers: {missing}")

    # Bind every non-expert E4M3 weight to its exact floating inverse-scale
    # tensor and precompute only the backend scale layout (not a weight copy).
    for scale_name in sorted(name for name in tuple(raw) if name.endswith(".weight_scale_inv")):
        weight_name = scale_name.removesuffix("_scale_inv")
        weight = raw.get(weight_name)
        if weight is None:
            raise RuntimeError(f"scale without weight: {scale_name}")
        raw[weight_name] = DenseFP8Weight.from_checkpoint(weight, raw.pop(scale_name))

    bound_experts = tuple(
        ExpertFP8Weight(storage["w13"], storage["w13s"], storage["w2"], storage["w2s"])
        for storage in experts
        if storage is not None
    )
    weights = Qwen35Weights(raw, bound_experts, loaded_nbytes)
    if progress:
        print(f"[qwen35 loader] COMPLETE {manifest.tensor_count} tensors, {loaded_nbytes / 2**30:.3f} GiB")
    return config, weights


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir")
    parser.add_argument("--manifest-out", type=Path)
    parser.add_argument("--memory-out", type=Path)
    args = parser.parse_args(argv)
    manifest = build_manifest(args.model_dir)
    payload = manifest.to_json()
    if args.manifest_out:
        _write_json(args.manifest_out, payload)
    memory = {f"b{batch}": estimate_memory(manifest, batch_size=batch) for batch in (16, 32)}
    if args.memory_out:
        _write_json(args.memory_out, memory)
    print(json.dumps({key: payload[key] for key in payload if key != "tensors"}, indent=2, sort_keys=True))
    print(json.dumps(memory, indent=2, sort_keys=True))
    return 0 if all(row["fits"] and row["safety_margin"] > 0 for row in memory.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
