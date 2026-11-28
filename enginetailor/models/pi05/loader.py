"""Load the π₀.₅ (Pi05) LeRobot checkpoint for enginetailor: config + network + tokenizer.

Legible, dependency-light (mirrors `enginetailor.loader`): read `config.json`, build the
enginetailor-owned `Pi0Network` whose module tree matches the release, and let
`safetensors.torch.load_model` map `model.safetensors` by name (no remapping).
The PaliGemma SentencePiece tokenizer may ship as `paligemma_tokenizer.model`
(with a `tokenizer.model` symlink) — both are handled.

Also provides `make_seeded_inputs`: deterministic model-ready V/L inputs (3 image
views, a tokenized "Task/State/Action" prompt, and a fixed initial flow-matching
noise) so the gate and bench exercise the full V→L→A path reproducibly without a
robot dataset. The state is discretized into the language prompt exactly as the
reference pi05 preprocessor does (`discrete_state_input=True`), so there is no
separate continuous state token in the suffix.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

from enginetailor.models.qwen3.loader import find_model_dir  # model-agnostic (keys on ENGINETAILOR_MODEL_DIR)
from enginetailor.models.pi05.model import Pi0Network

DEFAULT_REPO = "lerobot/pi05_libero_base"


def _find_tokenizer(model_dir: str) -> str:
    for name in ("tokenizer.model", "paligemma_tokenizer.model"):
        candidate = os.path.join(model_dir, name)
        if os.path.isfile(candidate) or os.path.islink(candidate):
            return candidate
    raise FileNotFoundError(
        f"PaliGemma tokenizer not found in {model_dir} "
        f"(looked for tokenizer.model / paligemma_tokenizer.model)"
    )


class PaligemmaTokenizer:
    """SentencePiece PaliGemma tokenizer (reference-faithful, sentencepiece-only).

    Pi05 format: "Task: {prompt}, State: {bin0} {bin1} ...;\\nAction: " with the
    state discretized into 256 bins over [-1, 1]. Padded/truncated to max_len.
    """

    def __init__(self, max_len: int, tokenizer_path: str):
        import sentencepiece
        self._max_len = max_len
        with open(tokenizer_path, "rb") as f:
            self._sp = sentencepiece.SentencePieceProcessor(model_proto=f.read())

    def tokenize(self, prompt: str, state: np.ndarray | None = None):
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        if state is not None:
            bins = np.linspace(-1, 1, 257)[:-1]
            discretized = np.digitize(state, bins=bins) - 1
            state_str = " ".join(map(str, discretized))
            full_prompt = f"Task: {cleaned}, State: {state_str};\nAction: "
            tokens = self._sp.encode(full_prompt, add_bos=True)
        else:
            tokens = self._sp.encode(cleaned, add_bos=True) + self._sp.encode("\n")

        tokens_len = len(tokens)
        if tokens_len < self._max_len:
            pad = self._max_len - tokens_len
            mask = [True] * tokens_len + [False] * pad
            tokens = tokens + [0] * pad
        else:
            tokens = tokens[: self._max_len]
            mask = [True] * self._max_len
        return np.asarray(tokens, dtype=np.int64), np.asarray(mask, dtype=bool)


def load_config(model_dir: str) -> dict:
    with open(os.path.join(model_dir, "config.json")) as f:
        return json.load(f)


def load_pi05(model_dir=None, device="cuda", dtype=torch.bfloat16):
    """Return (cfg, net, tokenizer). `net` is the loaded eager Pi0Network oracle."""
    if model_dir is None:
        model_dir = find_model_dir(DEFAULT_REPO)
    cfg = load_config(model_dir)
    if cfg.get("type") != "pi05":
        raise ValueError(f"expected config type 'pi05', got {cfg.get('type')!r}")

    import safetensors.torch

    net = Pi0Network(
        action_dim=cfg.get("max_action_dim", 32),
        action_horizon=cfg.get("chunk_size", 50),
        paligemma_variant=cfg.get("paligemma_variant", "gemma_2b"),
        action_expert_variant=cfg.get("action_expert_variant", "gemma_300m"),
        torch_dtype=dtype,
    )
    weight_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.isfile(weight_path):
        raise FileNotFoundError(f"Pi05 weights not found: {weight_path}")
    missing, unexpected = safetensors.torch.load_model(net, weight_path, strict=False)
    # The vision tower / expert may carry buffers not in the checkpoint; only a
    # *parameter* mismatch is fatal (would mean a wrong module tree).
    real_missing = [k for k in missing if not k.endswith(".rotary_emb.inv_freq")]
    if real_missing:
        raise RuntimeError(f"missing {len(real_missing)} params on load, e.g. {real_missing[:4]}")

    net.paligemma_with_expert.set_precision("bfloat16" if dtype == torch.bfloat16 else "float32")
    net = net.to(device=device, dtype=dtype).eval()

    tokenizer = PaligemmaTokenizer(
        max_len=cfg.get("tokenizer_max_length", 200),
        tokenizer_path=_find_tokenizer(model_dir),
    )
    return cfg, net, tokenizer


def make_seeded_inputs(cfg, tokenizer, device, dtype, seed=0,
                       prompt="pick up the black bowl and place it on the plate"):
    """Deterministic V/L inputs + fixed initial flow-matching noise for one obs.

    Returns a dict with `images` (list of 3 image-view tensors), `img_masks`,
    `lang_tokens`, `lang_masks`, and `noise` (B, H, D). Same seed → byte-identical
    tensors, which is what makes the oracle self-consistency check meaningful.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    action_dim = cfg.get("max_action_dim", 32)
    action_horizon = cfg.get("chunk_size", 50)
    state_dim = cfg.get("max_state_dim", 32)

    # 3 image views (base + 1 wrist + 1 empty camera), preprocessed to [-1, 1].
    img0 = (torch.rand(1, 3, 224, 224, generator=gen) * 2 - 1)
    img1 = (torch.rand(1, 3, 224, 224, generator=gen) * 2 - 1)
    img2 = torch.zeros(1, 3, 224, 224)  # empty camera
    images = [t.to(device=device, dtype=dtype) for t in (img0, img1, img2)]
    img_masks = [
        torch.tensor([True], device=device),
        torch.tensor([True], device=device),
        torch.tensor([False], device=device),  # empty camera masked out
    ]

    # Seeded normalized state → discretized into the language prompt.
    state = (torch.rand(state_dim, generator=gen) * 2 - 1).numpy()
    tokens, mask = tokenizer.tokenize(prompt, state)
    lang_tokens = torch.from_numpy(tokens)[None, :].to(device)
    lang_masks = torch.from_numpy(mask)[None, :].to(device)

    noise = torch.normal(0.0, 1.0, size=(1, action_horizon, action_dim), generator=gen)
    return {
        "images": images,
        "img_masks": img_masks,
        "lang_tokens": lang_tokens,
        "lang_masks": lang_masks,
        "noise": noise.to(device=device, dtype=dtype),
    }
