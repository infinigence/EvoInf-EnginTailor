"""Exact Wall-OSS-0.5 loader built on the official Wall-X harrix adapter.

This module deliberately contains no eager imports from Torch, Transformers, or
Wall-X.  ``python -m enginetailor.smoke`` must remain CPU-only; the heavyweight stack is
imported only by :func:`load_walloss` or :func:`make_seeded_inputs`.

The loader is target-specific.  It fails closed unless it sees the pinned
Wall-X checkout, Hugging Face snapshot, checkpoint shapes/configuration, mixed
attention backends, and CUDA/BF16 parameter layout declared by TASK.md.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


_SOURCE_ROOT = Path(
    os.environ.get(
        "ENGINETAILOR_WALLX_DEFAULT_ROOT",
        "wall-x-prepared-padding-r11",
    )
).expanduser()
_SOURCE_COMMIT = "334c872832e3a10332054b6044b8a7127194f68e"
_CHECKPOINT_REVISION = "b7dc23a82dbf70a65859c9fdd596703234597028"

# Thor host pin (selected only when ENGINETAILOR_WALLX_ROOT matches _THOR_SOURCE_ROOT).
_THOR_SOURCE_ROOT = Path(
    os.environ.get("ENGINETAILOR_WALLX_THOR_ROOT", "wall-x")
).expanduser()
_THOR_SOURCE_COMMIT = "35831a3071ca837b10dcdd568aa9d0d2961a1546"
_THOR_RUNTIME_TREE_SHA256 = (
    "0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082"
)
_THOR_CONFIG_SIDECAR = (
    Path(__file__).resolve().parent / "testdata" / "walloss05_thor" / "config.yml"
)
_THOR_CONFIG_SIDECAR_SHA256 = (
    "43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0"
)
_THOR_CONFIG_SIDECAR_SIZE = 1_159
_THOR_COMPUTE_CAPABILITY = (11, 0)
_SM100_COMPUTE_CAPABILITY = (10, 0)

_CHECKPOINT_FILE_SIZES = {
    ".gitattributes": 1_571,
    "README.md": 8_532,
    "ar_normalizer_action.pth": 41_654,
    "assets/logo.png": 201_813,
    "config.json": 2_148,
    "config.yml": 1_159,
    "model.safetensors": 8_331_486_672,
    "normalizer_action.pth": 41_242,
    "normalizer_propri.pth": 41_242,
    "preprocessor_config.json": 350,
    "tokenizer.json": 7_031_645,
    "tokenizer_config.json": 7_255,
    "vocab.json": 2_776_833,
}

# Semantic ModelScope/HF inputs for the Thor local mirror (no HF cache tree).
_THOR_SEMANTIC_SHA256 = {
    "model.safetensors": (
        "37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a"
    ),
    "config.json": (
        "9a64a8d37fa493481e2d3d936985820d8955ee6b1c2bcdedee8654066df36c0a"
    ),
    "ar_normalizer_action.pth": (
        "2b39692f6670d9367adf93c1bf8a002f68ed44e0d6ab3be5e7cc0e551f9e9f0e"
    ),
    "normalizer_action.pth": (
        "62f3bf32e68f09968c56b88a279a796801f8bef1bb2a7ba88c8fcb343d89ba02"
    ),
    "normalizer_propri.pth": (
        "9f3c34fac521f1ca365993c9dc5b8c6e49aa453605ed996d03078a8e0296b589"
    ),
    "preprocessor_config.json": (
        "f2058c716eef96ccaed1cc1e2d0c08306b62586d535b28d9d08e691b2fab7ca0"
    ),
    "tokenizer.json": (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    ),
    "tokenizer_config.json": (
        "4827803832328bf1e43f274f6ccdeffecb3a4c406f51a19a96db404902512fe9"
    ),
    "vocab.json": (
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"
    ),
}
_THOR_SEMANTIC_SIZES = {
    "model.safetensors": 8_331_486_672,
    "config.json": 2_148,
    "ar_normalizer_action.pth": 41_654,
    "normalizer_action.pth": 41_242,
    "normalizer_propri.pth": 41_242,
    "preprocessor_config.json": 350,
    "tokenizer.json": 7_031_645,
    "tokenizer_config.json": 7_255,
    "vocab.json": 2_776_833,
}

_DOF_LAYOUT = {
    "follow_left_ee_cartesian_pos_relative": 3,
    "follow_left_ee_rotation_6D_relative": 6,
    "follow_left_gripper": 1,
    "follow_right_ee_cartesian_pos_relative": 3,
    "follow_right_ee_rotation_6D_relative": 6,
    "follow_right_gripper": 1,
    "velocity_decomposed": 3,
    "height": 1,
    "head_actions": 2,
}

_AGENT_POS_LAYOUT = {
    "follow_left_ee_cartesian_pos": 3,
    "follow_left_ee_rotation_6D": 6,
    "follow_left_gripper": 1,
    "follow_right_ee_cartesian_pos": 3,
    "follow_right_ee_rotation_6D": 6,
    "follow_right_gripper": 1,
    "velocity_decomposed": 3,
    "height": 1,
    "head_actions": 2,
}

_NORMALIZER_PREFIXES = (
    "action_preprocessor.normalizer_action.",
    "action_preprocessor.normalizer_propri.",
)

_FP32_PARAMETER_MARKERS = (
    "input_layernorm",
    "post_attention_layernorm",
    "model.norm",
    "action_preprocessor",
    "action_processor",
)

_VISION_MLP_RE = re.compile(
    r"^visual\.blocks\.\d+\.mlp\."
    r"(gate_up_proj\.weight|gate_up_proj\.bias|down_proj\.weight)$"
)


@dataclass(frozen=True)
class WallOSSBundle:
    """Loaded official adapter plus target/provenance facts used by the judges."""

    adapter: Any
    checkpoint_dir: str
    checkpoint_revision: str
    source_root: str
    source_commit: str
    action_horizon: int
    action_dim: int
    num_flow_steps: int
    load_manifest: Mapping[str, Any]

    @property
    def manifest(self) -> Mapping[str, Any]:
        """Compatibility alias for gate/benchmark provenance output."""

        return self.load_manifest


@dataclass(frozen=True)
class WallOSSInputs:
    """One deterministic, already-preprocessed Wall-OSS model input."""

    model_inputs: dict[str, Any]
    seed: int
    instruction: str
    observation_sha256: str


@dataclass(frozen=True)
class _TargetPin:
    """Resolved loader pin: SM100 default or Thor host via ENGINETAILOR_WALLX_ROOT."""

    name: str
    source_root: Path
    source_commit: str
    compute_capability: tuple[int, int]
    train_config_path: Path | None
    snapshot_mode: str  # "hf_tree" | "sha256_sidecar"


def _fail(message: str) -> None:
    raise RuntimeError(f"Wall-OSS target verification failed: {message}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
    except OSError as exc:
        _fail(f"cannot hash {path}: {exc}")
    return digest.hexdigest()


def _resolve_target_pin() -> _TargetPin:
    raw = os.environ.get("ENGINETAILOR_WALLX_ROOT", "").strip()
    if not raw:
        return _TargetPin(
            name="sm100",
            source_root=_SOURCE_ROOT,
            source_commit=_SOURCE_COMMIT,
            compute_capability=_SM100_COMPUTE_CAPABILITY,
            train_config_path=None,
            snapshot_mode="hf_tree",
        )
    selected = Path(raw).expanduser().resolve()
    expected = _THOR_SOURCE_ROOT.expanduser().resolve()
    if selected != expected:
        # Allow equivalent checkouts (e.g. docker bind at /workspace) only when
        # the Thor commit + runtime tree-entry SHA match the owner pin.
        if not selected.is_dir():
            _fail(
                "ENGINETAILOR_WALLX_ROOT selects "
                f"{selected}, expected Thor pin {expected} (or unset for SM100 default)"
            )
        try:
            commit = _git_output(selected, "rev-parse", "HEAD")
            tree_sha = _runtime_tree_entry_sha256(selected)
        except RuntimeError as exc:
            _fail(
                "ENGINETAILOR_WALLX_ROOT selects "
                f"{selected}, which is not the Thor pin {expected} "
                f"and could not be verified as an equivalent checkout: {exc}"
            )
        if commit != _THOR_SOURCE_COMMIT or tree_sha != _THOR_RUNTIME_TREE_SHA256:
            _fail(
                "ENGINETAILOR_WALLX_ROOT selects "
                f"{selected}, expected Thor pin {expected} "
                f"(or an equivalent checkout at commit {_THOR_SOURCE_COMMIT} "
                f"with runtime tree SHA {_THOR_RUNTIME_TREE_SHA256}; "
                f"got commit={commit}, tree={tree_sha})"
            )
    return _TargetPin(
        name="thor",
        source_root=selected,
        source_commit=_THOR_SOURCE_COMMIT,
        compute_capability=_THOR_COMPUTE_CAPABILITY,
        train_config_path=_THOR_CONFIG_SIDECAR.resolve(),
        snapshot_mode="sha256_sidecar",
    )


def _runtime_tree_entry_sha256(source_root: Path) -> str:
    listing = _git_output(source_root, "ls-tree", "-r", "HEAD")
    lines: list[str] = []
    for line in listing.splitlines():
        mode, typ, rest = line.split(None, 2)
        sha, path = rest.split("\t", 1)
        if path.startswith("wall_x/") or path in ("pyproject.toml", "uv.lock"):
            lines.append(f"{mode} {typ} {sha}\t{path}")
    lines.sort(key=lambda item: item.split("\t", 1)[1])
    blob = "\n".join(lines) + ("\n" if lines else "")
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _verify_thor_source_tree(source_root: Path, expected_commit: str) -> str:
    if not source_root.is_dir():
        _fail(f"official Wall-X source root does not exist: {source_root}")
    commit = _git_output(source_root, "rev-parse", "HEAD")
    if commit != expected_commit:
        _fail(f"Wall-X HEAD is {commit}, expected {expected_commit}")

    tree_sha = _runtime_tree_entry_sha256(source_root)
    if tree_sha != _THOR_RUNTIME_TREE_SHA256:
        _fail(
            "Wall-X runtime tree-entry SHA-256 is "
            f"{tree_sha}, expected {_THOR_RUNTIME_TREE_SHA256}"
        )

    # Allow dirty files only under workspace/wall-oss-agent/**. Tracked changes
    # under wall_x/** / pyproject.toml / uv.lock fail closed. Untracked files
    # under wall_x/** also fail; an untracked root uv.lock that is absent from
    # HEAD is ignored because it is not part of the pinned tree-entry manifest.
    porcelain = _git_output(source_root, "status", "--porcelain", "-uall")
    offenders: list[str] = []
    for line in porcelain.splitlines():
        if not line or len(line) < 4:
            continue
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path.startswith("workspace/wall-oss-agent/"):
            continue
        code = line[:2]
        untracked = code == "??"
        if path.startswith("wall_x/"):
            offenders.append(line)
            continue
        if path in ("pyproject.toml", "uv.lock") and not untracked:
            offenders.append(line)
            continue
        if path == "uv.lock" and untracked:
            # Not in the pinned commit tree; do not treat as closure drift.
            continue
        if path == "pyproject.toml" and untracked:
            offenders.append(line)
    if offenders:
        _fail(
            "Wall-X runtime/build closure is dirty "
            f"(only workspace/wall-oss-agent/** is waived):\n"
            + "\n".join(offenders)
        )
    return commit


def _verify_thor_sidecar(path: Path) -> dict[str, Any]:
    if not path.is_file():
        _fail(f"Thor config.yml sidecar missing: {path}")
    try:
        size = path.stat().st_size
    except OSError as exc:
        _fail(f"cannot stat Thor config.yml sidecar {path}: {exc}")
    if size != _THOR_CONFIG_SIDECAR_SIZE:
        _fail(
            f"Thor config.yml sidecar size is {size}, "
            f"expected {_THOR_CONFIG_SIDECAR_SIZE}"
        )
    digest = _sha256_file(path)
    if digest != _THOR_CONFIG_SIDECAR_SHA256:
        _fail(
            f"Thor config.yml sidecar SHA-256 is {digest}, "
            f"expected {_THOR_CONFIG_SIDECAR_SHA256}"
        )
    return {
        "path": str(path),
        "size": size,
        "sha256": digest,
    }


def _verify_snapshot_thor(checkpoint_dir: Path) -> dict[str, Any]:
    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for relative, expected_size in _THOR_SEMANTIC_SIZES.items():
        file_path = checkpoint_dir / relative
        try:
            actual_size = file_path.stat().st_size
        except OSError as exc:
            _fail(f"cannot stat checkpoint file {file_path}: {exc}")
        if not file_path.is_file() or actual_size != expected_size:
            _fail(
                f"on-disk size for {relative} is {actual_size}, "
                f"expected {expected_size}"
            )
        digest = _sha256_file(file_path)
        expected_digest = _THOR_SEMANTIC_SHA256[relative]
        if digest != expected_digest:
            _fail(
                f"SHA-256 for {relative} is {digest}, expected {expected_digest}"
            )
        hashes[relative] = digest
        sizes[relative] = actual_size
    return {
        "mode": "sha256_sidecar",
        "file_sizes": sizes,
        "sha256": hashes,
        "checkpoint_revision": _CHECKPOINT_REVISION,
    }

def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        _fail(f"cannot read JSON {path}: {exc}")
    if not isinstance(value, dict):
        _fail(f"{path} is not a JSON object")
    return value


def _git_output(source_root: Path, *args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(source_root), *args],
            text=True,
            stderr=subprocess.STDOUT,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        output = getattr(exc, "output", "")
        _fail(f"git {' '.join(args)} failed in {source_root}: {output or exc}")
    raise AssertionError("unreachable")


def _verify_source_tree(
    source_root: Path, *, expected_commit: str = _SOURCE_COMMIT
) -> str:
    if not source_root.is_dir():
        _fail(f"official Wall-X source root does not exist: {source_root}")
    commit = _git_output(source_root, "rev-parse", "HEAD")
    if commit != expected_commit:
        _fail(f"Wall-X HEAD is {commit}, expected {expected_commit}")

    # Untracked build products (notably the pinned CUDA extension) are allowed;
    # any tracked worktree or index change would invalidate the reference.
    tracked_status = _git_output(
        source_root, "status", "--porcelain", "--untracked-files=no"
    )
    if tracked_status:
        _fail(f"Wall-X tracked tree is dirty:\n{tracked_status}")
    return commit


def _checkpoint_dir(model_dir: str | os.PathLike[str] | None) -> Path:
    configured = model_dir if model_dir is not None else os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not configured:
        _fail("model_dir was not supplied and ENGINETAILOR_MODEL_DIR is unset")
    path = Path(configured).expanduser().resolve()
    if not path.is_dir():
        _fail(f"checkpoint directory does not exist: {path}")
    return path


def _metadata_record(path: Path) -> tuple[str, str]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        _fail(f"cannot read Hugging Face metadata {path}: {exc}")
    if len(lines) < 2:
        _fail(f"malformed Hugging Face metadata file: {path}")
    return lines[0], lines[1]


def _verify_snapshot(checkpoint_dir: Path) -> dict[str, Any]:
    tree_path = (
        checkpoint_dir
        / ".cache"
        / "huggingface"
        / "trees"
        / f"{_CHECKPOINT_REVISION}.json"
    )
    tree = _read_json(tree_path)
    if tree.get("format_version") != 1:
        _fail(
            f"{tree_path} format_version={tree.get('format_version')!r}, expected 1"
        )
    files = tree.get("files")
    if not isinstance(files, dict):
        _fail(f"{tree_path} has no files mapping")
    if set(files) != set(_CHECKPOINT_FILE_SIZES):
        _fail(
            "snapshot file set differs from the pinned tree: "
            f"missing={sorted(set(_CHECKPOINT_FILE_SIZES) - set(files))}, "
            f"extra={sorted(set(files) - set(_CHECKPOINT_FILE_SIZES))}"
        )

    lfs_sha256: dict[str, str] = {}
    for relative, expected_size in _CHECKPOINT_FILE_SIZES.items():
        record = files[relative]
        if not isinstance(record, dict) or record.get("size") != expected_size:
            _fail(
                f"tree size for {relative} is {getattr(record, 'get', lambda *_: None)('size')}, "
                f"expected {expected_size}"
            )
        file_path = checkpoint_dir / relative
        try:
            actual_size = file_path.stat().st_size
        except OSError as exc:
            _fail(f"cannot stat checkpoint file {file_path}: {exc}")
        if not file_path.is_file() or actual_size != expected_size:
            _fail(
                f"on-disk size for {relative} is {actual_size}, "
                f"expected {expected_size}"
            )

        metadata_path = (
            checkpoint_dir
            / ".cache"
            / "huggingface"
            / "download"
            / f"{relative}.metadata"
        )
        revision, object_id = _metadata_record(metadata_path)
        if revision != _CHECKPOINT_REVISION:
            _fail(
                f"{metadata_path} records revision {revision}, "
                f"expected {_CHECKPOINT_REVISION}"
            )
        expected_object_id = record.get("lfs_sha256") or record.get("blob_id")
        if object_id != expected_object_id:
            _fail(
                f"{metadata_path} object id is {object_id}, "
                f"expected {expected_object_id}"
            )
        if record.get("lfs_sha256"):
            lfs_sha256[relative] = str(record["lfs_sha256"])

    return {
        "tree_manifest": str(tree_path),
        "file_sizes": dict(_CHECKPOINT_FILE_SIZES),
        "lfs_sha256": lfs_sha256,
    }


def _expect(mapping: Mapping[str, Any], key: str, expected: Any, label: str) -> None:
    actual = mapping.get(key)
    if actual != expected:
        _fail(f"{label}.{key}={actual!r}, expected {expected!r}")


def _verify_configs(
    checkpoint_dir: Path, *, train_config_path: Path | None = None
) -> tuple[dict[str, Any], dict[str, Any]]:
    model_config = _read_json(checkpoint_dir / "config.json")
    expected_model = {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen2_5_vl",
        "torch_dtype": "bfloat16",
        "hidden_size": 2048,
        "action_hidden_size": 1024,
        "state_hidden_size": 2048,
        "intermediate_size": 11008,
        "num_hidden_layers": 36,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "num_experts": 2,
        "dim_inputs": [2048, 1024],
        "attention_moe": True,
        "mlp_moe": True,
        "norm_moe": True,
        "mot_opt": True,
        "flow_loss_weight": 1.0,
        "causal_action_attention_mask": True,
        "use_x_pred": False,
        "use_x_loss": True,
    }
    for key, expected in expected_model.items():
        _expect(model_config, key, expected, "config.json")

    expected_experts = [
        {"hidden_size": 2048, "intermediate_size": 11008, "hidden_act": "silu"},
        {"hidden_size": 1024, "intermediate_size": 2048, "hidden_act": "silu"},
    ]
    _expect(model_config, "experts", expected_experts, "config.json")
    _expect(
        model_config,
        "noise_scheduler",
        {
            "beta_alpha": 1.5,
            "beta_beta": 1.0,
            "s": 0.999,
            "num_inference_timesteps": 10,
        },
        "config.json",
    )
    vision = model_config.get("vision_config")
    if not isinstance(vision, dict):
        _fail("config.json.vision_config is not a mapping")
    for key, expected in {
        "depth": 32,
        "hidden_size": 1280,
        "intermediate_size": 3420,
        "num_heads": 16,
        "patch_size": 14,
        "spatial_merge_size": 2,
        "_attn_implementation": "flash_attention_2",
    }.items():
        _expect(vision, key, expected, "config.json.vision_config")

    config_yml_path = (
        Path(train_config_path)
        if train_config_path is not None
        else checkpoint_dir / "config.yml"
    )
    # PyYAML is part of the official Wall-X environment, but remains lazy.
    try:
        yaml = importlib.import_module("yaml")
        train_config = yaml.load(
            config_yml_path.read_text(encoding="utf-8"),
            Loader=yaml.FullLoader,
        )
    except (ImportError, OSError, Exception) as exc:
        # The broad catch is intentional: PyYAML constructor errors should be
        # reported with the same target-verification context as I/O errors.
        _fail(f"cannot read config.yml through the official YAML loader: {exc}")
    if not isinstance(train_config, dict):
        _fail("config.yml is not a mapping")
    for key, expected in {
        "model_type": "qwen2_5",
        "dof_config": _DOF_LAYOUT,
        "ar_dof_config": _DOF_LAYOUT,
        "agent_pos_config": _AGENT_POS_LAYOUT,
        "use_state_string_representation": True,
        "state_bins": 512,
    }.items():
        _expect(train_config, key, expected, "config.yml")
    data = train_config.get("data")
    if not isinstance(data, dict):
        _fail("config.yml.data is not a mapping")
    for key, expected in {
        "action_horizon_flow": 32,
        "action_horizon_ar": 32,
        "use_state_string_representation": True,
        "use_embodied_system_prompt_ratio": 0.0,
        "state_bins": 512,
        "resolution": {"face_view": 448, "right_wrist_view": 448},
    }.items():
        _expect(data, key, expected, "config.yml.data")
    if sum(_DOF_LAYOUT.values()) != 26 or sum(_AGENT_POS_LAYOUT.values()) != 26:
        _fail("pinned action/proprio layout no longer sums to 26")
    return model_config, train_config


def _read_safetensors_header(path: Path) -> dict[str, dict[str, Any]]:
    try:
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                _fail(f"truncated safetensors prefix: {path}")
            header_length = struct.unpack("<Q", prefix)[0]
            if header_length <= 0 or header_length > 16 * 1024 * 1024:
                _fail(f"implausible safetensors header length {header_length}")
            raw_header = handle.read(header_length)
    except OSError as exc:
        _fail(f"cannot read safetensors header {path}: {exc}")
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        _fail(f"invalid safetensors header in {path}: {exc}")

    tensors: dict[str, dict[str, Any]] = {}
    for name, record in header.items():
        if name == "__metadata__":
            continue
        if (
            not isinstance(record, dict)
            or not isinstance(record.get("shape"), list)
            or not isinstance(record.get("dtype"), str)
            or not isinstance(record.get("data_offsets"), list)
        ):
            _fail(f"malformed safetensors record {name!r}")
        tensors[name] = record

    if len(tensors) != 1061:
        _fail(f"model.safetensors contains {len(tensors)} tensors, expected 1061")

    expected_action_shapes = {
        "self_attn.qkv_proj_experts.1.weight": [2560, 1024],
        "self_attn.o_proj_experts.1.weight": [1024, 2048],
        "moe.experts.1.gate_up_proj.weight": [4096, 1024],
        "moe.experts.1.down_proj.weight": [1024, 2048],
    }
    for layer in range(36):
        for suffix, expected_shape in expected_action_shapes.items():
            name = f"model.layers.{layer}.{suffix}"
            record = tensors.get(name)
            if record is None:
                _fail(f"model.safetensors is missing {name}")
            if record["shape"] != expected_shape or record["dtype"] != "BF16":
                _fail(
                    f"{name} has shape/dtype {record['shape']}/{record['dtype']}, "
                    f"expected {expected_shape}/BF16"
                )
    for name, expected_shape in {
        "action_preprocessor.w1.weight": [1024, 52],
        "action_preprocessor.w2.weight": [1024, 2048],
        "action_preprocessor.w3.weight": [1024, 1024],
        "action_preprocessor.action_proj_back.weight": [26, 1024],
        "model.embed_tokens.weight": [155765, 2048],
    }.items():
        record = tensors.get(name)
        if record is None or record["shape"] != expected_shape:
            _fail(
                f"{name} shape is {None if record is None else record['shape']}, "
                f"expected {expected_shape}"
            )
    return tensors


def _is_normalizer_name(name: str) -> bool:
    return name.startswith(_NORMALIZER_PREFIXES)


def _allowed_vision_padding(
    name: str, checkpoint_shape: tuple[int, ...], model_shape: tuple[int, ...]
) -> bool:
    match = _VISION_MLP_RE.match(name)
    if match is None:
        return False
    field = match.group(1)
    original, padded, hidden = 3420, 3456, 1280
    expected = {
        "gate_up_proj.weight": ((2 * original, hidden), (2 * padded, hidden)),
        "gate_up_proj.bias": ((2 * original,), (2 * padded,)),
        "down_proj.weight": ((hidden, original), (hidden, padded)),
    }[field]
    return (checkpoint_shape, model_shape) == expected


def _named_tensors(model: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        parameters = dict(model.named_parameters(remove_duplicate=False))
        buffers = dict(model.named_buffers(remove_duplicate=False))
    except TypeError as exc:
        _fail(
            "pinned Torch must support named_parameters/named_buffers"
            f"(remove_duplicate=False): {exc}"
        )
    return parameters, buffers


def _same_tensor_storage(left: Any, right: Any) -> bool:
    return (
        tuple(left.shape) == tuple(right.shape)
        and left.untyped_storage().data_ptr() == right.untyped_storage().data_ptr()
        and left.storage_offset() == right.storage_offset()
    )


def _audit_loaded_model(
    adapter: Any, safetensors: Mapping[str, Mapping[str, Any]], torch: Any
) -> dict[str, Any]:
    model = adapter._model
    parameters, buffers = _named_tensors(model)
    named_tensors = {**buffers, **parameters}
    checkpoint_names = set(safetensors)
    parameter_names = set(parameters)
    tensor_names = set(named_tensors)

    embed = parameters.get("model.embed_tokens.weight")
    lm_head = parameters.get("lm_head.weight")
    tied_alias_ok = (
        embed is not None
        and lm_head is not None
        and bool(getattr(model.config, "tie_word_embeddings", False))
        and _same_tensor_storage(embed, lm_head)
    )
    known_model_only: list[str] = []
    if tied_alias_ok and "lm_head.weight" not in checkpoint_names:
        known_model_only.append("lm_head.weight")

    model_only_parameters = sorted(parameter_names - checkpoint_names)
    unexplained_missing_parameters = [
        name
        for name in model_only_parameters
        if name not in known_model_only and not _is_normalizer_name(name)
    ]
    if unexplained_missing_parameters:
        _fail(
            "loaded model has parameters with no checkpoint source: "
            f"{unexplained_missing_parameters[:12]}"
        )

    checkpoint_only = sorted(checkpoint_names - tensor_names)
    unexplained_checkpoint_only = [
        name for name in checkpoint_only if not _is_normalizer_name(name)
    ]
    if unexplained_checkpoint_only:
        _fail(
            "checkpoint has tensors absent from the loaded model: "
            f"{unexplained_checkpoint_only[:12]}"
        )

    allowed_padded_shapes: list[str] = []
    unexplained_shapes: list[tuple[str, tuple[int, ...], tuple[int, ...]]] = []
    for name in sorted(checkpoint_names & tensor_names):
        checkpoint_shape = tuple(int(v) for v in safetensors[name]["shape"])
        model_shape = tuple(int(v) for v in named_tensors[name].shape)
        if checkpoint_shape == model_shape:
            continue
        if _allowed_vision_padding(name, checkpoint_shape, model_shape):
            allowed_padded_shapes.append(name)
        else:
            unexplained_shapes.append((name, checkpoint_shape, model_shape))
    if unexplained_shapes:
        _fail(f"unexplained checkpoint/model shape mismatches: {unexplained_shapes[:8]}")

    wrong_devices = [
        (name, str(param.device))
        for name, param in parameters.items()
        if param.device.type != "cuda"
    ]
    if wrong_devices:
        _fail(f"parameters are not on CUDA: {wrong_devices[:8]}")

    wrong_dtypes: list[tuple[str, str, str]] = []
    dtype_counts: dict[str, int] = {}
    for name, param in parameters.items():
        dtype_counts[str(param.dtype)] = dtype_counts.get(str(param.dtype), 0) + 1
        expected = (
            torch.float32
            if any(marker in name for marker in _FP32_PARAMETER_MARKERS)
            else torch.bfloat16
        )
        if param.dtype != expected:
            wrong_dtypes.append((name, str(param.dtype), str(expected)))
    if wrong_dtypes:
        _fail(f"unexpected loaded parameter dtypes: {wrong_dtypes[:8]}")

    normalizer_checkpoint_keys = sorted(
        name for name in checkpoint_names if _is_normalizer_name(name)
    )
    return {
        "checkpoint_tensor_count": len(checkpoint_names),
        "model_parameter_name_count": len(parameter_names),
        "model_buffer_name_count": len(buffers),
        "known_tied_aliases": known_model_only,
        "strict_false_normalizer_key_count": len(normalizer_checkpoint_keys),
        "model_only_normalizer_keys": sorted(
            name for name in model_only_parameters if _is_normalizer_name(name)
        ),
        "checkpoint_only_normalizer_keys": checkpoint_only,
        "vision_padding_shape_count": len(allowed_padded_shapes),
        "vision_padding_shape_keys": allowed_padded_shapes,
        "parameter_dtype_counts": dtype_counts,
        "all_parameters_cuda": True,
        "unexplained_missing_parameters": [],
        "unexplained_checkpoint_only": [],
        "unexplained_shape_mismatches": [],
    }


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def _verify_runtime(
    adapter: Any,
    torch: Any,
    *,
    expected_capability: tuple[int, int] = _SM100_COMPUTE_CAPABILITY,
) -> dict[str, Any]:
    model = adapter._model
    if int(adapter._action_horizon) != 32:
        _fail(f"adapter action horizon is {adapter._action_horizon}, expected 32")
    if int(adapter._action_dim) != 26:
        _fail(f"adapter action dimension is {adapter._action_dim}, expected 26")
    if int(adapter._num_inference_timesteps) != 10:
        _fail(
            "adapter inference timestep count is "
            f"{adapter._num_inference_timesteps}, expected 10"
        )
    if list(adapter._cam_names) != ["face_view", "right_wrist_view"]:
        _fail(f"adapter cameras are {adapter._cam_names!r}, expected the two pinned views")
    if adapter._norm_key != "x2_normal":
        _fail(f"adapter norm key is {adapter._norm_key!r}, expected 'x2_normal'")

    text_backend = getattr(model.model, "_attn_implementation", None)
    vision_backend = getattr(model.visual.config, "_attn_implementation", None)
    if text_backend != "sdpa" or vision_backend != "flash_attention_2":
        _fail(
            "mixed attention backend mismatch: "
            f"text/action={text_backend!r}, vision={vision_backend!r}"
        )
    if not bool(getattr(model.config, "attn_deterministic", False)):
        _fail("text/action attn_deterministic is not enabled")
    if not bool(getattr(model.visual.config, "attn_deterministic", False)):
        _fail("vision attn_deterministic is not enabled")

    first_parameter = next(model.parameters(), None)
    if first_parameter is None or first_parameter.device.type != "cuda":
        _fail("official model has no CUDA parameter")
    index = first_parameter.device.index
    capability = tuple(int(v) for v in torch.cuda.get_device_capability(index))
    gpu_name = torch.cuda.get_device_name(index)
    if capability != expected_capability:
        _fail(
            f"GPU compute capability is {capability}, "
            f"expected {expected_capability}"
        )
    if not torch.cuda.is_bf16_supported():
        _fail("leased CUDA device does not report BF16 support")

    return {
        "device": str(first_parameter.device),
        "gpu_name": gpu_name,
        "compute_capability": list(capability),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "transformers": _package_version("transformers"),
        "flash_attn": _package_version("flash-attn"),
        "qwen_vl_utils": _package_version("qwen-vl-utils"),
        "attention_backend": (
            "text/action=PyTorch SDPA; vision=FlashAttention-2"
        ),
        "attention_backends": {
            "text_action": "sdpa",
            "vision": "flash_attention_2",
        },
        "attn_deterministic": True,
        "precision": "mixed BF16/FP32 (official selected-parameter policy)",
    }


def _import_official_wallx(source_root: Path) -> tuple[Any, Any, Any, Any]:
    source_text = str(source_root)
    if source_text not in sys.path:
        sys.path.insert(0, source_text)
    wall_x = importlib.import_module("wall_x")
    imported_root = Path(wall_x.__file__).resolve().parents[1]
    if imported_root != source_root.resolve():
        _fail(f"imported wall_x from {imported_root}, expected {source_root}")

    # Importing the package registers the qwen2_5 adapter.
    importlib.import_module("wall_x._vendor.harrix.adapters")
    registry = importlib.import_module("wall_x._vendor.harrix.adapters.registry")
    eval_config = importlib.import_module("wall_x._vendor.harrix.eval_config")
    return (
        registry.build_adapter,
        eval_config.EvalConfig,
        eval_config.LiberoEnvParams,
        eval_config.autofill_from_checkpoint,
    )


def load_walloss(
    model_dir: str | os.PathLike[str] | None = None, device: str = "cuda"
) -> WallOSSBundle:
    """Load and verify the exact official Wall-OSS-0.5 eager oracle.

    The official harrix adapter is CUDA-only.  ``device`` is accepted to keep
    the EngineTailor loader interface uniform, but values other than ``cuda``/``cuda:0``
    are rejected rather than silently ignored.

    Set ``ENGINETAILOR_WALLX_ROOT`` to a local Wall-X checkout to select the Thor
    source/checkpoint verification path.  Leave it unset to keep the SM100
    default.
    """

    pin = _resolve_target_pin()
    checkpoint_dir = _checkpoint_dir(model_dir)
    source_root = pin.source_root.resolve()
    sidecar_manifest: dict[str, Any] | None = None
    if pin.snapshot_mode == "sha256_sidecar":
        assert pin.train_config_path is not None
        sidecar_manifest = _verify_thor_sidecar(pin.train_config_path)
        snapshot_manifest = _verify_snapshot_thor(checkpoint_dir)
        model_config, _ = _verify_configs(
            checkpoint_dir, train_config_path=pin.train_config_path
        )
        source_commit = _verify_thor_source_tree(source_root, pin.source_commit)
    else:
        snapshot_manifest = _verify_snapshot(checkpoint_dir)
        model_config, _ = _verify_configs(checkpoint_dir)
        source_commit = _verify_source_tree(
            source_root, expected_commit=pin.source_commit
        )
    safetensors = _read_safetensors_header(checkpoint_dir / "model.safetensors")

    try:
        torch = importlib.import_module("torch")
    except ImportError as exc:
        _fail(f"cannot import pinned Torch: {exc}")
    requested_device = torch.device(device)
    if requested_device.type != "cuda" or requested_device.index not in (None, 0):
        _fail(
            f"official adapter is pinned to the leased CUDA device, got device={device!r}"
        )
    if not torch.cuda.is_available():
        _fail("CUDA is unavailable in the pinned environment")

    build_adapter, EvalConfig, LiberoEnvParams, autofill = _import_official_wallx(
        source_root
    )
    cfg = EvalConfig()
    cfg.model.checkpoint_path = str(checkpoint_dir)
    cfg.model.train_config_path = (
        str(pin.train_config_path) if pin.train_config_path is not None else None
    )
    cfg.model.norm_key = "x2_normal"
    cfg.model.cam_names = ["face_view", "right_wrist_view"]
    cfg.model.action_horizon = None
    cfg.model.architecture = "qwen2_5"
    cfg.model.action_mode = "flow"
    cfg.env.libero = LiberoEnvParams(num_trials_per_task=1, task_indices=[0])
    cfg = autofill(cfg)
    adapter = build_adapter(cfg)

    # Loading/importing the oracle must not mutate its tracked source checkout.
    if pin.snapshot_mode == "sha256_sidecar":
        _verify_thor_source_tree(source_root, pin.source_commit)
    else:
        _verify_source_tree(source_root, expected_commit=pin.source_commit)
    coverage = _audit_loaded_model(adapter, safetensors, torch)
    runtime = _verify_runtime(
        adapter, torch, expected_capability=pin.compute_capability
    )

    manifest: dict[str, Any] = {
        "target": pin.name,
        "checkpoint_dir": str(checkpoint_dir),
        "checkpoint_revision": _CHECKPOINT_REVISION,
        "checkpoint_snapshot": snapshot_manifest,
        "wall_x_root": str(source_root),
        "wall_x_commit": source_commit,
        "wall_x_tracked_tree_clean": True,
        "architecture": {
            "model_type": model_config["model_type"],
            "num_hidden_layers": model_config["num_hidden_layers"],
            "hidden_size": model_config["hidden_size"],
            "action_hidden_size": model_config["action_hidden_size"],
            "num_experts": model_config["num_experts"],
            "action_horizon": 32,
            "action_dim": 26,
            "num_flow_steps": 10,
            "cameras": ["face_view", "right_wrist_view"],
            "camera_resolution": [448, 448],
        },
        "checkpoint_model_coverage": coverage,
        **runtime,
    }
    if sidecar_manifest is not None:
        manifest["train_config_sidecar"] = sidecar_manifest
        manifest["wall_x_runtime_tree_sha256"] = _THOR_RUNTIME_TREE_SHA256
    return WallOSSBundle(
        adapter=adapter,
        checkpoint_dir=str(checkpoint_dir),
        checkpoint_revision=_CHECKPOINT_REVISION,
        source_root=str(source_root),
        source_commit=source_commit,
        action_horizon=32,
        action_dim=26,
        num_flow_steps=10,
        load_manifest=manifest,
    )


def _right_gripper_dim(train_config: Mapping[str, Any]) -> int:
    layout = train_config.get("agent_pos_config") or (
        train_config.get("task") or {}
    ).get("agent_pos_config", {})
    if not isinstance(layout, Mapping):
        return 1
    gripper_dim = 1
    for key, value in layout.items():
        bare = str(key).replace("follow_", "").replace("master_", "")
        if bare == "right_gripper":
            gripper_dim = int(value)
            break
    norm_dim = int(train_config.get("_libero_proprio_norm_dim") or 0)
    real_dim = sum(
        int(value) for key, value in layout.items() if key != "action_padding"
    )
    if norm_dim == real_dim + 1:
        gripper_dim += 1
    return max(1, gripper_dim)


def _observation_digest(observation: Mapping[str, Any], numpy: Any) -> str:
    digest = hashlib.sha256(b"enginetailor-walloss-observation-v1\0")
    for key in sorted(observation):
        array = numpy.ascontiguousarray(observation[key])
        digest.update(key.encode("utf-8"))
        digest.update(b"\0")
        digest.update(array.dtype.str.encode("ascii"))
        digest.update(b"\0")
        digest.update(json.dumps(list(array.shape), separators=(",", ":")).encode())
        digest.update(b"\0")
        digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def make_seeded_inputs(
    bundle: WallOSSBundle,
    seed: int = 0,
    instruction: str = "pick up the object",
    image_size: int = 448,
) -> WallOSSInputs:
    """Construct the official model-ready input for one deterministic observation."""

    if not isinstance(bundle, WallOSSBundle):
        raise TypeError(f"bundle must be WallOSSBundle, got {type(bundle).__name__}")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("instruction must be a non-empty string")
    if not isinstance(image_size, int) or image_size <= 0:
        raise ValueError(f"image_size must be a positive integer, got {image_size!r}")

    numpy = importlib.import_module("numpy")
    encode_proprio = importlib.import_module(
        "wall_x._vendor.harrix.envs.libero_common"
    ).encode_proprio
    adapter = bundle.adapter
    train_config = adapter._train_config
    rng = numpy.random.default_rng(int(seed))
    gripper_dim = _right_gripper_dim(train_config)
    observation = {
        "eef_pos": rng.normal(size=(3,)).astype(numpy.float32),
        "eef_axisangle": rng.normal(size=(3,)).astype(numpy.float32),
        "gripper": rng.normal(size=(gripper_dim,)).astype(numpy.float32),
        "face_view": rng.integers(
            0, 256, (image_size, image_size, 3), dtype=numpy.uint8
        ),
        "wrist_view": rng.integers(
            0, 256, (image_size, image_size, 3), dtype=numpy.uint8
        ),
    }
    observation_sha256 = _observation_digest(observation, numpy)
    encoded = encode_proprio(observation, train_config, bundle.action_horizon)
    prefix, postfix = adapter._get_flow_prompt(instruction)
    model_inputs = adapter._construct_model_input(
        [encoded], [prefix], [postfix]
    )

    expected_keys = {"input_ids", "dataset_names", "dof_mask", "moe_token_types"}
    missing = expected_keys - set(model_inputs)
    if missing:
        _fail(f"official input construction omitted keys {sorted(missing)}")
    if model_inputs["dataset_names"] != ["x2_normal"]:
        _fail(
            "constructed input dataset_names is "
            f"{model_inputs['dataset_names']!r}, expected ['x2_normal']"
        )
    if tuple(model_inputs["dof_mask"].shape) != (1, 32, 26):
        _fail(
            f"constructed dof_mask shape is {tuple(model_inputs['dof_mask'].shape)}, "
            "expected (1, 32, 26)"
        )
    if model_inputs["input_ids"].device.type != "cuda":
        _fail("official model inputs were not moved to CUDA")

    return WallOSSInputs(
        model_inputs=model_inputs,
        seed=int(seed),
        instruction=instruction,
        observation_sha256=observation_sha256,
    )


__all__ = [
    "WallOSSBundle",
    "WallOSSInputs",
    "load_walloss",
    "make_seeded_inputs",
]
