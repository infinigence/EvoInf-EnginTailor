"""Resolve and load the Oasis-500M world model: DiT-S/2 + ViT-L/20 shallow-encoder VAE.

    from enginetailor.models.oasis.loader import find_model_dir, load_oasis
    dit, vae, provenance = load_oasis()

Two deliberate choices, both worth stating up front.

**Nothing heavy is imported at module scope.** ``python -m enginetailor.smoke`` imports
every module in the package on a CPU box with no weights; a top-level ``import
torch`` / ``import timm`` / ``sys.path`` mutation here would either slow that
gate down or break it outright.  Every heavy import lives inside a function
(the ``enginetailor/loader_walloss.py`` pattern).

**The reference implementation is reused, not retyped.**  ``open-oasis``
(github.com/etched-ai/open-oasis, MIT) is the upstream author's own DiT/VAE.
Re-implementing 300 lines of axial-rotary DiT from scratch would add a second
source of truth whose disagreement with upstream is *our* bug, not a finding —
exactly the failure mode ``enginetailor/hf_crosscheck.py`` was written about.  So the
oracle in ``enginetailor/model_oasis.py`` owns the *rollout* (noise schedule, DDIM
update, sliding window, action/timestep construction) and drives upstream's
``nn.Module``s unmodified.  The cross-check in ``enginetailor/gate_oasis_ref.py``
therefore measures what this repo actually wrote.  See the same trade recorded
for Wall-OSS in ``orchestrate/guard.py``'s ``MODEL_SPECS``.

The reference checkout is *read-only infrastructure*: this module reads it,
records its git revision in the returned provenance, and never writes to it.
"""

from __future__ import annotations

import os
import subprocess
import sys

# Checkpoint identity.  The TASK contract pins these by exact byte size (the
# camenduru/oasis-500m MIT mirror publishes no per-file sha), so a silently
# swapped or truncated download is caught before it becomes a "finding".
DIT_CKPT = "oasis500m.pt"
VAE_CKPT = "vit-l-20.pt"
DIT_CKPT_BYTES = 2_431_873_914
VAE_CKPT_BYTES = 917_056_274

DIT_MODEL = "DiT-S/2"
VAE_MODEL = "vit-l-20-shallow-encoder"

DEFAULT_REFERENCE_DIR = os.environ.get(
    "ENGINETAILOR_OASIS_REFERENCE_DEFAULT",
    "open-oasis",
)

# open-oasis uses flat top-level imports (``from dit import DiT_models``), so
# its directory has to go on sys.path.  These are the names that lands in
# sys.modules as a result; ``utils`` in particular is generic enough that we
# refuse to shadow a pre-existing module rather than silently win the race.
REFERENCE_MODULES = ("rotary_embedding_torch", "attention", "dit", "vae", "utils")

DEFAULT_PROMPT = "sample_data/sample_image_0.png"
DEFAULT_ACTIONS = "sample_data/sample_actions_0.one_hot_actions.pt"


def find_model_dir():
    """Resolve the directory holding both Oasis checkpoints.

    ``ENGINETAILOR_MODEL_DIR`` first (the campaign sets it), then the checked-in default.
    """
    candidates = []
    env = os.environ.get("ENGINETAILOR_MODEL_DIR", "").strip()
    if env:
        candidates.append(os.path.expanduser(env))
    for path in candidates:
        if all(os.path.isfile(os.path.join(path, f)) for f in (DIT_CKPT, VAE_CKPT)):
            return path
    raise FileNotFoundError(
        f"Oasis checkpoints ({DIT_CKPT}, {VAE_CKPT}) not found (tried: {candidates}). "
        "Set ENGINETAILOR_MODEL_DIR=/path/to/oasis-500m"
    )


def find_reference_dir():
    """Resolve the read-only open-oasis checkout used as the reference stack."""
    env = os.environ.get("ENGINETAILOR_OASIS_REFERENCE", "").strip()
    path = os.path.expanduser(env) if env else DEFAULT_REFERENCE_DIR
    if not os.path.isfile(os.path.join(path, "dit.py")):
        raise FileNotFoundError(
            f"open-oasis reference not found at {path} (no dit.py). "
            "Set ENGINETAILOR_OASIS_REFERENCE=/path/to/open-oasis"
        )
    return path


def checkpoint_paths(model_dir=None):
    """Return (dit_path, vae_path) after enforcing the contract's size pins."""
    model_dir = model_dir or find_model_dir()
    out = []
    for name, expected in ((DIT_CKPT, DIT_CKPT_BYTES), (VAE_CKPT, VAE_CKPT_BYTES)):
        path = os.path.join(model_dir, name)
        actual = os.path.getsize(path)
        if actual != expected:
            raise ValueError(
                f"{path}: {actual} bytes, contract pins {expected}. "
                "This is not the checkpoint the TASK was written against."
            )
        out.append(path)
    return tuple(out)


def sha256(path, chunk=1 << 22):
    """Content hash of a checkpoint.  Slow (GBs); provenance only, not a gate."""
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision(path):
    try:
        proc = subprocess.run(
            ["git", "-C", path, "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        rev = proc.stdout.strip() if proc.returncode == 0 else "unknown"
        dirty = subprocess.run(
            ["git", "-C", path, "status", "--short"],
            capture_output=True, text=True, check=False, timeout=30,
        )
        modified = sorted(
            line[3:].strip()
            for line in dirty.stdout.splitlines()
            if line[:2].strip() in ("M", "MM", "AM")
        )
        return rev, modified
    except (OSError, subprocess.SubprocessError):
        return "unknown", []


def import_reference(reference_dir=None):
    """Import open-oasis's modules and return them in a small namespace object.

    Fails closed if one of open-oasis's flat module names is already taken by a
    *different* module: silently shadowing someone's ``utils`` is precisely the
    kind of action-at-a-distance that makes a bring-up unreproducible.
    """
    import importlib
    import types

    reference_dir = reference_dir or find_reference_dir()
    ns = types.SimpleNamespace(directory=reference_dir)

    already = {}
    for name in REFERENCE_MODULES:
        module = sys.modules.get(name)
        if module is not None:
            origin = getattr(module, "__file__", "") or ""
            if os.path.dirname(os.path.abspath(origin)) != os.path.abspath(reference_dir):
                raise ImportError(
                    f"refusing to shadow already-imported module {name!r} "
                    f"({origin}) with open-oasis's {name}.py"
                )
            already[name] = module

    inserted = reference_dir not in sys.path
    if inserted:
        sys.path.insert(0, reference_dir)
    try:
        for name in REFERENCE_MODULES:
            setattr(ns, name, already.get(name) or importlib.import_module(name))
    finally:
        # Keep sys.modules (the modules reference each other) but drop the path
        # again so later unrelated imports cannot accidentally resolve here.
        if inserted:
            try:
                sys.path.remove(reference_dir)
            except ValueError:
                pass
    return ns


def load_oasis(model_dir=None, device="cuda", reference_dir=None):
    """Construct + load both checkpoints.  Returns (dit, vae, provenance).

    ``provenance`` records exactly what was loaded, including the keys that
    upstream's ``strict=False`` load would otherwise swallow — a missing weight
    is a silently wrong oracle, which is the single most expensive bring-up bug.
    """
    import torch

    reference = import_reference(reference_dir)
    dit_path, vae_path = checkpoint_paths(model_dir)

    dit = reference.dit.DiT_models[DIT_MODEL]()
    dit_ckpt = torch.load(dit_path, weights_only=True, map_location="cpu")
    # generate.py:35 uses strict=False; report what that hides instead of hiding it.
    dit_missing, dit_unexpected = dit.load_state_dict(dit_ckpt, strict=False)

    vae = reference.vae.VAE_models[VAE_MODEL]()
    vae_ckpt = torch.load(vae_path, weights_only=True, map_location="cpu")
    vae_missing, vae_unexpected = vae.load_state_dict(vae_ckpt, strict=True)

    dit = dit.to(device).eval()
    vae = vae.to(device).eval()

    rev, modified = _git_revision(reference.directory)
    provenance = {
        "dit_ckpt": dit_path,
        "dit_ckpt_bytes": os.path.getsize(dit_path),
        "vae_ckpt": vae_path,
        "vae_ckpt_bytes": os.path.getsize(vae_path),
        "dit_model": DIT_MODEL,
        "vae_model": VAE_MODEL,
        "dit_params": sum(p.numel() for p in dit.parameters()),
        "vae_params": sum(p.numel() for p in vae.parameters()),
        "dit_missing_keys": sorted(dit_missing),
        "dit_unexpected_keys": sorted(dit_unexpected),
        "vae_missing_keys": sorted(vae_missing),
        "vae_unexpected_keys": sorted(vae_unexpected),
        "reference_dir": reference.directory,
        "reference_git_revision": rev,
        "reference_local_modifications": modified,
        "device": str(device),
        "param_dtype": str(next(dit.parameters()).dtype),
    }
    return dit, vae, provenance


def load_inputs(reference=None, prompt_path=None, actions_path=None,
                n_prompt_frames=1, total_frames=None, video_offset=None):
    """Load the prompt image and the one-hot action stream via upstream's utils.

    Reused verbatim from ``open-oasis/utils.py`` so the rollout starts from
    byte-identical inputs to ``generate.py``.
    """
    reference = reference or import_reference()
    base = reference.directory
    prompt_path = prompt_path or os.path.join(base, DEFAULT_PROMPT)
    actions_path = actions_path or os.path.join(base, DEFAULT_ACTIONS)
    frames = reference.utils.load_prompt(
        prompt_path, video_offset=video_offset, n_prompt_frames=n_prompt_frames
    )
    actions = reference.utils.load_actions(actions_path, action_offset=video_offset)
    if total_frames is not None:
        actions = actions[:, :total_frames]
    return frames, actions
