"""Answer one prompt with the shipped engine for this machine.

    python -m enginetailor run "What is the capital of France?" [--max-tokens N] [--variant V]

Apple silicon runs the Qwen3-0.6B MLX target (default variant ``fusion``, the
registered optimized slot; ``public`` is the unmodified mlx-lm reference).
CUDA runs the Qwen3-4B engine (``graph`` by default, ``eager`` for the
reference) through ``enginetailor.models.qwen3.run``. Generation is greedy;
the Mac path also disables thinking.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys

from enginetailor.models.mlx.contracts import DEFAULT_MODEL as MAC_MODEL
from enginetailor.models.mlx.contracts import DEFAULT_REVISION as MAC_REVISION

MAC_DEFAULT_VARIANT = "fusion"
CUDA_VARIANTS = ("graph", "eager")
MAC_ENV_HINT = ("create the locked Mac environment with `uv venv --python 3.14 ~/.venvs/enginetailor-mac && "
                "uv pip install --python ~/.venvs/enginetailor-mac/bin/python -r environments/requirements-mac.lock "
                "-r environments/requirements-metalinfer.txt` "
                "and run with ~/.venvs/enginetailor-mac/bin/python")


class RunError(Exception):
    """A one-line, user-facing reason the prompt could not run."""


def backend() -> str:
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "mac"
    try:
        import torch
    except ImportError:
        return "unsupported"
    return "cuda" if torch.cuda.is_available() else "unsupported"


def _mac_snapshot():
    from enginetailor.models.mlx.snapshot import resolve_snapshot
    try:
        if not os.environ.get("ENGINETAILOR_MODEL_DIR"):
            from huggingface_hub import snapshot_download
            os.environ["ENGINETAILOR_MODEL_DIR"] = snapshot_download(
                MAC_MODEL, revision=MAC_REVISION, local_files_only=True)
        return resolve_snapshot(MAC_MODEL, MAC_REVISION)
    except FileNotFoundError as exc:  # includes huggingface_hub's LocalEntryNotFoundError
        raise RunError(f"the pinned {MAC_MODEL} snapshot is missing or incomplete; download it with: "
                       f"hf download {MAC_MODEL} --revision {MAC_REVISION}") from exc


def run_mac(prompt: str, max_tokens: int, variant: str | None) -> None:
    variant = variant or MAC_DEFAULT_VARIANT
    try:
        import mlx.core  # noqa: F401
        import mlx_lm  # noqa: F401
    except ImportError as exc:
        raise RunError(f"MLX is not installed in {sys.executable}; {MAC_ENV_HINT}") from exc
    from enginetailor.models.mlx.runner import (
        MLX_VARIANTS, MlxRunner, build_no_think_chat_ids, greedy_tokens, load_tokenizer)
    if variant not in MLX_VARIANTS:
        raise RunError(f"unknown MLX variant {variant!r}; choose from: {', '.join(MLX_VARIANTS)}")
    snapshot = _mac_snapshot()
    tokenizer = load_tokenizer(snapshot)
    eos = json.loads((snapshot.path / "generation_config.json").read_text())["eos_token_id"]
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    runner = MlxRunner(snapshot, variant=variant)
    try:
        tokens = greedy_tokens(runner.new_session, build_no_think_chat_ids(tokenizer, prompt),
                               max_tokens, eos_ids)
    finally:
        runner.close()
    print(tokenizer.decode([t for t in tokens if t not in eos_ids]).strip())


def run_cuda(prompt: str, max_tokens: int, variant: str | None) -> None:
    variant = variant or CUDA_VARIANTS[0]
    if variant not in CUDA_VARIANTS:
        raise RunError(f"unknown CUDA variant {variant!r}; choose from: {', '.join(CUDA_VARIANTS)}")
    from enginetailor.models.qwen3 import run
    sys.argv = [run.__name__, prompt, str(max_tokens), variant]
    run.main()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m enginetailor run", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prompt")
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument("--variant", help="engine variant (Mac default: fusion; CUDA default: graph)")
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be at least 1")
    runners = {"mac": run_mac, "cuda": run_cuda}
    kind = backend()
    try:
        if kind not in runners:
            raise RunError(
                f"no supported accelerator on {platform.system()} {platform.machine()}: `run` needs "
                "an Apple silicon Mac (MLX) or an NVIDIA GPU with CUDA. "
                "`python -m enginetailor.smoke` checks the install on CPU")
        runners[kind](args.prompt, args.max_tokens, args.variant)
    except RunError as exc:
        print(f"run: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
