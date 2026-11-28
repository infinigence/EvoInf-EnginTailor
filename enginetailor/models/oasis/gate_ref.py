"""Bootstrap cross-check: the new Oasis oracle vs the UNTOUCHED reference stack.

    python -m enginetailor.models.oasis.gate_ref [--num-frames 40] [--ddim-steps 10]

This is not an acceptance authority and is deliberately absent from
``orchestrate/gate_registry.py``; it prints ``HF BOOTSTRAP PASS|FAIL`` (see
``enginetailor/hf_crosscheck.py``), which does not match the runner's verdict pattern.

## Why it exists

A bring-up worker writes both the oracle and the candidate, so
candidate-vs-oracle agreement proves only that one person was self-consistent.
In ``runs/llama31-8b-sm100-bringup`` a reported 127/128 was exactly that; the
oracle's real agreement with the reference was 97.7% and the ENABLE was
overturned.  TASK §5: report the oracle's agreement with the reference, as a
number, whatever it is.

## What is actually compared

``open-oasis/generate.py`` is run **as a subprocess, unmodified**, and emits
uint8 frames (torchvision 0.26 dropped ``write_video``, so its fallback
``torch.save`` path is what runs — see TASK §1).  This module then runs the enginetailor
oracle with the same arguments and decodes through the same VAE.  The comparison
is therefore end-to-end through code this repo never touched, which is the
strongest form available: no hook, no monkeypatch, no shared in-process state.

The consequence, stated plainly: the DiT and VAE *are* upstream's modules
(``enginetailor/loader_oasis.py`` explains why), so what this number actually
adjudicates is the part this repo wrote — the noise stream, the alpha schedule,
the timestep/action construction, the sliding window, and the DDIM update.  A
200-frame autoregressive rollout amplifies any error in those, so a
disagreement is loud rather than subtle.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def run_reference(reference_dir, model_dir, out_path, num_frames, ddim_steps,
                  n_prompt_frames):
    """Run open-oasis/generate.py verbatim in a subprocess; return its frames."""
    import torch

    frames_path = out_path + ".frames.pt"
    if not os.path.isfile(frames_path):
        argv = [
            sys.executable, "generate.py",
            "--oasis-ckpt", os.path.join(model_dir, "oasis500m.pt"),
            "--vae-ckpt", os.path.join(model_dir, "vit-l-20.pt"),
            "--num-frames", str(num_frames),
            "--ddim-steps", str(ddim_steps),
            "--n-prompt-frames", str(n_prompt_frames),
            "--output-path", out_path,
        ]
        print("  reference:", " ".join(argv))
        started = time.perf_counter()
        proc = subprocess.run(argv, cwd=reference_dir, capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-12:]
            raise RuntimeError("reference generate.py failed:\n" + "\n".join(tail))
        print(f"  reference finished in {time.perf_counter() - started:.1f}s")
    else:
        print(f"  reference frames reused from {frames_path}")
    return torch.load(frames_path, weights_only=True)


def run_oracle(num_frames, ddim_steps, n_prompt_frames, seed):
    """Run the enginetailor oracle rollout and decode it to uint8 frames."""
    from enginetailor.models.oasis.loader import import_reference, load_inputs, load_oasis
    from enginetailor.models.oasis.model import OasisRollout

    reference = import_reference()
    dit, vae, provenance = load_oasis(device="cuda")
    engine = OasisRollout(dit, vae, device="cuda")

    frames, actions = load_inputs(
        reference, n_prompt_frames=n_prompt_frames, total_frames=num_frames
    )
    frames = frames.to("cuda")
    actions = actions.to("cuda")

    x0 = engine.encode_prompt(frames, n_prompt_frames=n_prompt_frames)
    latents = engine.rollout(
        x=x0, actions=actions, total_frames=num_frames,
        ddim_steps=ddim_steps, n_prompt_frames=n_prompt_frames, seed=seed,
    )
    return engine.decode(latents, num_frames), latents, provenance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-frames", type=int, default=40)
    ap.add_argument("--ddim-steps", type=int, default=10)
    ap.add_argument("--n-prompt-frames", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference-out", default=None,
                    help="output-path handed to generate.py; its .frames.pt is reused if present")
    args = ap.parse_args()

    import torch

    from enginetailor.hf_crosscheck import compare_tensors, report
    from enginetailor.models.oasis.loader import find_model_dir, find_reference_dir

    reference_dir = find_reference_dir()
    model_dir = find_model_dir()
    out_path = args.reference_out or os.path.abspath(
        f"runs/oasis500m-sm100-bringup/ref{args.num_frames}.mp4"
    )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    print("=" * 72)
    print(f"enginetailor :: Oasis bootstrap cross-check  ({args.num_frames} frames, "
          f"{args.ddim_steps} DDIM steps, seed {args.seed})")
    print("=" * 72)

    reference_frames = run_reference(
        reference_dir, model_dir, out_path, args.num_frames, args.ddim_steps,
        args.n_prompt_frames,
    )
    enginetailor_frames, latents, provenance = run_oracle(
        args.num_frames, args.ddim_steps, args.n_prompt_frames, args.seed
    )
    enginetailor_frames = enginetailor_frames[0].cpu()

    print("\n  checkpoint load (strict=False is upstream's; here is what it hid):")
    print(f"    DiT   {provenance['dit_params']:,} params, "
          f"missing {len(provenance['dit_missing_keys'])}, "
          f"unexpected {len(provenance['dit_unexpected_keys'])}")
    for key in provenance["dit_missing_keys"][:8]:
        print(f"      missing: {key}")
    for key in provenance["dit_unexpected_keys"][:8]:
        print(f"      unexpected: {key}")
    print(f"    VAE   {provenance['vae_params']:,} params, "
          f"missing {len(provenance['vae_missing_keys'])}, "
          f"unexpected {len(provenance['vae_unexpected_keys'])}")
    print(f"    reference @ {provenance['reference_git_revision'][:12]} "
          f"(local modifications: {provenance['reference_local_modifications'] or 'none'})")

    a = enginetailor_frames.to(torch.float32)
    b = reference_frames.to(torch.float32)
    if a.shape != b.shape:
        raise SystemExit(f"frame shape mismatch: enginetailor {tuple(a.shape)} vs reference {tuple(b.shape)}")

    differing = int((a != b).sum())
    max_abs = float((a - b).abs().max())
    print(f"\n  decoded uint8 frames {tuple(a.shape)}: "
          f"{differing}/{a.numel()} bytes differ ({differing / a.numel():.3%}), "
          f"max |delta| = {max_abs:.0f}/255")
    per_frame = [
        float(torch.linalg.vector_norm(a[i] - b[i]) / torch.linalg.vector_norm(b[i]))
        for i in range(a.shape[0])
    ]
    worst = max(range(len(per_frame)), key=lambda i: per_frame[i])
    print(f"  per-frame rel-L2: first {per_frame[0]:.3e}, "
          f"last {per_frame[-1]:.3e}, worst frame {worst} {per_frame[worst]:.3e}")
    print(f"  enginetailor latents {tuple(latents.shape)} dtype={latents.dtype}")

    checks = compare_tensors(a, b, label="enginetailor oracle vs open-oasis")
    raise SystemExit(report(
        checks,
        title=f"Oasis bootstrap ({args.num_frames} frames, decoded uint8)",
        reference=("open-oasis generate.py @ "
                   f"{provenance['reference_git_revision'][:12]}, run unmodified "
                   "in a subprocess (torchvision-0.26 write_video fallback only)"),
    ))


if __name__ == "__main__":
    main()
