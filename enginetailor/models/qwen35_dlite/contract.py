"""Pinned identities and the frozen workload of the Qwen3.5-4B + DLite M4 target.

Protected. The model, draft and workload are fixed here; candidates change only the
engine. Every collection binds these hashes so a receipt cannot be reused across them.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TARGET_DIR = ROOT / "targets/qwen35-4b-dlite-m4-bf16-v1"
WORKLOAD_PATH = TARGET_DIR / "workload.json"

MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
MODEL_FILES = {
    "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
}
DRAFT = "SJTU-DAI-Sys/Qwen3.5-4B-DLite"
DRAFT_REVISION = "bf98d74ae84ac9cd74219a73b4a603f16ff42332"
DRAFT_FILES = {
    "config.json": "941d72b4ca939638b755393a966139a77abb3aab4530bba5a5b5eb241a83cd0b",
    "model.safetensors": "031a4d724e3ea21abf56582e2171b7dbdd979bd7167757670840ddbc841a5dcf",
}
UPSTREAM_CODE = "github.com/SJTU-DAI-Sys/DLite@e0aa3d55d792fc9088231e13779678bcfdb3188f"

VOCAB = 248320
EOS = (248044, 248046)
MAX_NEW_TOKENS = 256
BLOCK = 8                      # anchor + 7 proposals; the target verifies all 8 rows
LANGUAGES = ("zh", "en")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def check_files(directory, expected, label):
    directory = Path(directory).expanduser().resolve(strict=True)
    for name, digest in expected.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"{label} file {name} differs from the pinned revision")
    return directory


def model_identity(model_dir, draft_dir, *, full=False):
    """Pinned checkpoint identity. Weight hashing (minutes) only when `full`; sizes otherwise."""
    model_dir, draft_dir = Path(model_dir).expanduser().resolve(), Path(draft_dir).expanduser().resolve()
    small = {k: v for k, v in MODEL_FILES.items() if not k.endswith(".safetensors")}
    check_files(model_dir, MODEL_FILES if full else small, "model")
    check_files(draft_dir, DRAFT_FILES if full else {"config.json": DRAFT_FILES["config.json"]}, "draft")
    return {"model": MODEL, "revision": REVISION, "draft": DRAFT, "draft_revision": DRAFT_REVISION,
            "weights_hashed": full,
            "weight_sizes": {n: (model_dir / n).stat().st_size for n in MODEL_FILES if n.endswith(".safetensors")}
            | {"draft": (draft_dir / "model.safetensors").stat().st_size}}


def workload(path=WORKLOAD_PATH):
    """The frozen 26-case workload: token ids are stored, never re-derived by a candidate."""
    data = json.loads(Path(path).read_text())
    if data.get("schema") != "enginetailor.qwen35_dlite.workload.v1":
        raise ValueError("unexpected workload schema")
    cases = data["cases"]
    ids = [c["id"] for c in cases]
    if len(set(ids)) != len(ids) or len(cases) != 26:
        raise ValueError("workload must hold exactly 26 unique cases")
    for c in cases:
        if hashlib.sha256(canonical(c["prompt_token_ids"])).hexdigest() != c["prompt_ids_sha256"]:
            raise ValueError(f"{c['id']}: stored prompt ids differ from their recorded hash")
        if c["language"] not in LANGUAGES or not isinstance(c["weight"], (int, float)) or c["weight"] < 0:
            raise ValueError(f"{c['id']}: invalid language or weight")
    if abs(sum(c["weight"] for c in cases) - 1.0) > 1e-9:
        raise ValueError("primary weights must sum to 1")
    return data, hashlib.sha256(Path(path).read_bytes()).hexdigest()
