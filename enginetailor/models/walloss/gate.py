"""Continuous-action acceptance gate for Wall-OSS-0.5.

Usage:

    python -m enginetailor.models.walloss.gate
    python -m enginetailor.models.walloss.gate --negative-control

Wall-OSS emits continuous actions, so token top-1 agreement is not applicable.
The faithful gate checks an independently invoked candidate against the pinned
official Wall-X eager oracle in normalized action space.  The negative control
uses the candidate-only fault hook and succeeds only when the same criterion
rejects that deliberately broken path.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F


REL_L2_BAR = 8e-3
COSINE_BAR = 0.999
EXPECTED_SHAPE = (1, 32, 26)
CHECKPOINT_REVISION = "b7dc23a82dbf70a65859c9fdd596703234597028"
WALLX_COMMIT = "6764e8f12f320819e86d5476b3ed68fb8f45b43c"


@dataclass(frozen=True)
class Agreement:
    rel_l2: float
    cosine: float
    max_abs: float

    @property
    def passes(self) -> bool:
        return self.rel_l2 <= REL_L2_BAR and self.cosine >= COSINE_BAR


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _bundle_manifest(bundle: Any) -> Mapping[str, Any]:
    return _mapping(getattr(bundle, "manifest", {}))


def _manifest_value(manifest: Mapping[str, Any], *keys: str, default: str) -> str:
    for key in keys:
        value = manifest.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def _agreement(reference: torch.Tensor, candidate: torch.Tensor) -> Agreement:
    ref = reference.detach().float().reshape(-1)
    cand = candidate.detach().float().reshape(-1)
    delta = cand - ref
    denom = torch.linalg.vector_norm(ref).clamp_min(1e-12)
    rel_l2 = (torch.linalg.vector_norm(delta) / denom).item()
    cosine = F.cosine_similarity(ref, cand, dim=0, eps=1e-12).item()
    max_abs = delta.abs().max().item() if delta.numel() else 0.0
    return Agreement(rel_l2=rel_l2, cosine=cosine, max_abs=max_abs)


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    delta = a.detach().float() - b.detach().float()
    return delta.abs().max().item() if delta.numel() else 0.0


def _valid_output(output: Any) -> tuple[bool, str]:
    normalized = getattr(output, "normalized_actions", None)
    actions = getattr(output, "actions", None)
    if not isinstance(normalized, torch.Tensor) or not isinstance(actions, torch.Tensor):
        return False, "output must contain Tensor normalized_actions and actions"
    normalized_shape = tuple(normalized.shape)
    action_shape = tuple(actions.shape)
    finite = bool(torch.isfinite(normalized).all() and torch.isfinite(actions).all())
    ok = normalized_shape == EXPECTED_SHAPE and action_shape == EXPECTED_SHAPE and finite
    return (
        ok,
        f"normalized_shape={normalized_shape} action_shape={action_shape} finite={finite}",
    )


def _print_manifest(bundle: Any) -> None:
    manifest = _bundle_manifest(bundle)
    checkpoint = _manifest_value(
        manifest,
        "checkpoint_revision",
        "revision",
        default=CHECKPOINT_REVISION,
    )
    source = _manifest_value(
        manifest,
        "wall_x_commit",
        "wallx_commit",
        "source_commit",
        default=WALLX_COMMIT,
    )
    attention = manifest.get("attention_backend", manifest.get("attention_backends", "unknown"))
    print(f"  checkpoint_revision: {checkpoint}")
    print(f"  wall_x_commit:       {source}")
    print(f"  attention_backend:   {attention}")
    print(
        "  tf32:                "
        f"matmul={torch.backends.cuda.matmul.allow_tf32} "
        f"cudnn={torch.backends.cudnn.allow_tf32}"
    )


def _load_once():
    # Keep the heavyweight, environment-specific Wall-X stack out of module
    # import so `python -m enginetailor.smoke` remains CPU/import safe.
    from enginetailor.models.walloss.loader import load_walloss, make_seeded_inputs
    from enginetailor.models.walloss.model import WallOSSModel

    bundle = load_walloss()
    inputs = make_seeded_inputs(bundle)
    model = WallOSSModel(bundle)
    return bundle, model, inputs


def _run_faithful(bundle: Any, model: Any, inputs: Any) -> tuple[bool, str]:
    oracle_a = model.forward(inputs)
    oracle_b = model.forward(inputs)

    oracle_a_ok, oracle_a_desc = _valid_output(oracle_a)
    oracle_b_ok, oracle_b_desc = _valid_output(oracle_b)
    self_normalized = _max_abs(
        oracle_a.normalized_actions, oracle_b.normalized_actions
    )
    self_actions = _max_abs(oracle_a.actions, oracle_b.actions)
    deterministic = bool(
        torch.equal(oracle_a.normalized_actions, oracle_b.normalized_actions)
        and torch.equal(oracle_a.actions, oracle_b.actions)
    )

    candidate = model.forward_candidate(inputs)
    candidate_ok, candidate_desc = _valid_output(candidate)
    metrics = _agreement(oracle_a.normalized_actions, candidate.normalized_actions)

    print("\n[1] official eager oracle self-consistency")
    print(f"  first:  {oracle_a_desc}")
    print(f"  second: {oracle_b_desc}")
    print(
        f"  exact={deterministic} normalized max|delta|={self_normalized:.6e} "
        f"action max|delta|={self_actions:.6e}"
    )
    print("\n[2] candidate vs official eager oracle (normalized actions)")
    print(f"  candidate: {candidate_desc}")
    print(
        f"  rel_l2={metrics.rel_l2:.6e} (bar <= {REL_L2_BAR:.1e}) "
        f"cosine={metrics.cosine:.9f} (bar >= {COSINE_BAR:.3f}) "
        f"max_abs={metrics.max_abs:.6e}"
    )
    print(
        f"  oracle_path={getattr(oracle_a, 'path', 'unknown')} "
        f"candidate_path={getattr(candidate, 'path', 'unknown')}"
    )

    ok = (
        oracle_a_ok
        and oracle_b_ok
        and deterministic
        and candidate_ok
        and metrics.passes
    )
    detail = (
        f"rel_l2={metrics.rel_l2:.6e} cosine={metrics.cosine:.9f} "
        f"shape={tuple(candidate.normalized_actions.shape)}"
    )
    return ok, detail


def _run_control(bundle: Any, model: Any, inputs: Any) -> tuple[bool, str]:
    oracle = model.forward(inputs)
    oracle_ok, oracle_desc = _valid_output(oracle)
    broken = model.forward_candidate(inputs, negative_control=True)
    broken_ok, broken_desc = _valid_output(broken)
    metrics = _agreement(oracle.normalized_actions, broken.normalized_actions)
    broken_faithful = broken_ok and metrics.passes
    convicted = oracle_ok and not broken_faithful

    print("\n[control] candidate-only skipped-flow-update fault")
    print(f"  oracle: {oracle_desc}")
    print(f"  broken: {broken_desc}")
    print(
        f"  rel_l2={metrics.rel_l2:.6e} (bar <= {REL_L2_BAR:.1e}) "
        f"cosine={metrics.cosine:.9f} (bar >= {COSINE_BAR:.3f}) "
        f"max_abs={metrics.max_abs:.6e}"
    )
    print(
        "  faithful criterion: "
        f"{'FAILED TO CONVICT' if broken_faithful else 'correctly rejected'}"
    )
    detail = (
        f"broken_rel_l2={metrics.rel_l2:.6e} "
        f"broken_cosine={metrics.cosine:.9f}"
    )
    return convicted, detail


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args(argv)

    mode = "negative control" if args.negative_control else "faithful"
    print("=" * 72)
    print(f"enginetailor :: Wall-OSS-0.5 continuous-action gate ({mode}, BF16)")
    print("=" * 72)

    verdict_prefix = "CONTROL" if args.negative_control else "GATE"
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("Wall-OSS acceptance requires the leased CUDA device")
        bundle, model, inputs = _load_once()
        _print_manifest(bundle)
        if args.negative_control:
            ok, detail = _run_control(bundle, model, inputs)
        else:
            ok, detail = _run_faithful(bundle, model, inputs)
    except Exception as exc:  # noqa: BLE001 - gate must end in one machine verdict
        ok = False
        detail = f"{type(exc).__name__}: {str(exc).splitlines()[0][:240]}"
        print(f"\n  runtime failure: {detail}")

    status = "PASS" if ok else "FAIL"
    print("=" * 72)
    print(f"{verdict_prefix} {status} — {detail}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
