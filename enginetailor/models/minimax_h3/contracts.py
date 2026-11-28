"""Frozen contract of the MiniMax-H3 native lane (vendored antirez/h3.c on Apple silicon).

Everything a measurement depends on is pinned here or in ``testdata/``: the upstream
engine commit, the checkpoint revision, the workload cells, the external tools and the
location of the frozen reference media. CPU only; importing this module touches no GPU.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

LANE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = LANE_DIR / "vendor" / "h3c"
TESTDATA_DIR = LANE_DIR / "testdata"
CASES_PATH = TESTDATA_DIR / "h3-cases.json"
CAPTURE_PATH = TESTDATA_DIR / "h3-baseline-capture.json"
GATE_BARS_PATH = TESTDATA_DIR / "h3-gate-bars.json"

UPSTREAM_REPO = "https://github.com/antirez/h3.c"
UPSTREAM_COMMIT = "8974cc055ea9c02fcd14cc27dfda3e1027c05153"

MODEL_REPO = "MiniMaxAI/MiniMax-H3"
MODEL_REVISION = "1cc7549f2cf0af8ff2f09b24f3c57303c8aa6317"
MODEL_VARIANT = "FL2VA"
MODEL_DIR = Path(os.environ.get("ENGINETAILOR_H3_MODEL_DIR", "~/ApxInf-Model/MiniMax-H3")).expanduser()

# Reference frames and PCM are too large for git. They live outside the tree and
# are trusted only after every file matches the sha256 pinned in CAPTURE_PATH.
REFERENCE_STORE = Path(
    os.environ.get("ENGINETAILOR_H3_REFERENCE_STORE", "~/.config/enginetailor/minimax-h3-baselines")
).expanduser()

FFMPEG = "/opt/homebrew/bin/ffmpeg"
FFPROBE = "/opt/homebrew/bin/ffprobe"
ACCELERATOR_LOCK = os.environ.get("ENGINETAILOR_ACCELERATOR_LOCK", "/tmp/enginetailor-metal.lock")
FOOTPRINT_CEILING_BYTES = 84 * 10**9

# Printed by every phase on macOS 27 and harmless: the run completes and the output
# is unchanged. Never treat it as a failure; never "fix" it in the baseline.
BENIGN_STDERR = ("Failed to import MPS module",)

# Schedule approximations that compute less of the model. They are user knobs, never
# part of a measured cell, and a candidate may not enable them by default.
FORBIDDEN_CELL_FLAGS = (
    "--layers", "--reuse", "--core-reuse", "--token-reduction", "--ssd-streaming",
    "--use-int8-row-fc2", "--show",
)


def load_cases() -> dict:
    with open(CASES_PATH, encoding="utf-8") as fh:
        cases = json.load(fh)
    if cases["model"]["revision"] != MODEL_REVISION:
        raise RuntimeError("h3-cases.json revision differs from contracts.MODEL_REVISION")
    return cases


def cell(cell_id: str) -> dict:
    """A judged cell, a milestone cell, or an anchor recipe (run only by ``freeze`` for a reference frame)."""
    cases = load_cases()
    for entry in cases["cells"] + cases.get("milestone_cells", []) + cases.get("anchor_recipes", []):
        if entry["id"] == cell_id:
            return entry
    raise KeyError(f"unknown cell {cell_id!r}")


def cell_ids() -> list[str]:
    return [entry["id"] for entry in load_cases()["cells"]]


def milestone_cell_ids() -> list[str]:
    """Production-shape checks: frozen and judged like a cell, never part of ``suite_generate_s``."""
    return [entry["id"] for entry in load_cases().get("milestone_cells", [])]


def anchor_path(name: str) -> Path:
    return TESTDATA_DIR / name


def cell_argv(binary: str, cell_id: str, frames_dir: str, mp4: str,
              extra_flags: tuple[str, ...] = (), model_dir: Path | None = None) -> list[str]:
    """The exact h3 argv for one frozen cell. ``extra_flags`` exist for gate controls."""
    cases = load_cases()
    common = cases["common"]
    entry = cell(cell_id)
    argv = [binary, "--profile", "-d", str(model_dir or MODEL_DIR), "-p", entry["prompt"],
            "--width", str(entry["width"]), "--height", str(entry["height"]),
            "--frames", str(entry["frames"]), "--steps", str(common["steps"]),
            "--seed", str(common["seed"])]
    if entry["mode"] == "fl2va":
        # v2 cells condition on a first frame only (character reference or the previous
        # shot's last frame); a last frame stays optional.
        for key, flag in (("first_frame", "--first-frame"), ("last_frame", "--last-frame")):
            if entry.get(key):
                argv += [flag, str(anchor_path(entry[key]))]
    argv += list(extra_flags)
    argv += ["--frames-dir", frames_dir, "-o", mp4]
    return argv


def pinned_env(overrides: dict[str, str] | None = None) -> dict[str, str]:
    """Process environment with every ``H3_*`` knob cleared, then only the declared ones set."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("H3_")}
    env["H3_FFMPEG"] = FFMPEG
    env["H3_FFPROBE"] = FFPROBE
    env["PATH"] = "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    for key, value in (overrides or {}).items():
        if not key.startswith("H3_"):
            raise ValueError(f"only H3_* overrides are allowed, got {key!r}")
        env[key] = value
    return env
