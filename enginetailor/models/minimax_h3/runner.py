"""Run one frozen cell through the lane-built h3 binary and record what it produced.

The only sanctioned way to run MiniMax-H3 inference in this lane. It:
- verifies the build against its recorded source digest (stale or tampered builds are refused);
- launches the binary with ``cwd`` = the build's source tree (h3 compiles ``h3_shaders.metal``
  from the cwd at run time) and the pinned environment (every ``H3_*`` cleared, ffmpeg pinned);
- holds the shared Metal lock for the whole process, under ``/usr/bin/time -l``;
- hashes every frame and the decoded audio PCM, parses ``--profile`` and the time report.

    python -m enginetailor.models.minimax_h3.runner --build runs/<slug>/build \
        --cell s1-establish --out runs/<slug>/runs/s1-establish-r1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, profile_parse

REPO_ROOT = contracts.LANE_DIR.parents[2]
_FAILURE = re.compile(r"\b(error|failed|cannot|fatal|abort)\b", re.IGNORECASE)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def ppm_dims(path: Path) -> tuple[int, int]:
    with open(path, "rb") as fh:
        tokens = fh.read(64).split()
    if tokens[0] != b"P6":
        raise ValueError(f"{path} is not a binary PPM")
    return int(tokens[1]), int(tokens[2])


def frames_digest(frame_hashes: list[str]) -> str:
    return hashlib.sha256("".join(frame_hashes).encode()).hexdigest()


def decode_pcm(mp4: Path, out: Path, env: dict[str, str]) -> None:
    subprocess.run([contracts.FFMPEG, "-v", "error", "-nostdin", "-y", "-i", str(mp4), "-map", "0:a:0",
                    "-f", "f32le", "-acodec", "pcm_f32le", str(out)], check=True, env=env)


def suspicious_lines(text: str) -> list[str]:
    return [line for line in text.replace("\r", "\n").splitlines()
            if _FAILURE.search(line) and not any(b in line for b in contracts.BENIGN_STDERR)
            and not line.startswith("h3 profile:")]


def run_cell(build_record: dict, cell_id: str, out: Path, extra_flags: tuple[str, ...] = (),
             env_overrides: dict[str, str] | None = None, lock: bool = True) -> dict:
    build_mod.verify(build_record)
    # h3 runs with cwd = the build tree, so every path handed to it must be absolute.
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frames = out / "frames"
    mp4 = out / "out.mp4"
    h3_argv = contracts.cell_argv(build_record["binary"], cell_id, str(frames), str(mp4), extra_flags)
    env = contracts.pinned_env(env_overrides)
    command = ["/usr/bin/time", "-l", *h3_argv]
    if lock:
        command = [sys.executable, "-m", "orchestrate.lock_run", "--lock", contracts.ACCELERATOR_LOCK,
                   "--", "/bin/sh", "-c", 'cd "$0" && exec "$@"', build_record["cwd"], *command]
        cwd = str(REPO_ROOT)
    else:
        cwd = build_record["cwd"]
    started = time.time()
    proc = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    (out / "stdout.log").write_text(proc.stdout)
    (out / "stderr.log").write_text(proc.stderr)
    text = proc.stdout + "\n" + proc.stderr
    real = re.search(r"([\d.]+) real", text)
    peak = re.search(r"(\d+)\s+peak memory footprint", text)
    rss = re.search(r"(\d+)\s+maximum resident set size", text)
    frame_files = sorted(frames.glob("*.ppm")) if frames.exists() else []
    frame_hashes = [sha256_file(path) for path in frame_files]
    pcm_sha = pcm_bytes = None
    if mp4.exists():
        pcm = out / "audio.f32le"
        decode_pcm(mp4, pcm, env)
        pcm_sha, pcm_bytes = sha256_file(pcm), pcm.stat().st_size
    record = {
        "schema": "minimax-h3-run/v1",
        "cell": cell_id,
        "exit_code": proc.returncode,
        "started_unix": started,
        "h3_argv": h3_argv,
        "extra_flags": list(extra_flags),
        "env_h3": {k: v for k, v in env.items() if k.startswith("H3_")},
        "build": {k: build_record[k] for k in ("source_digest", "binary_sha256", "shader_sha256", "compiler")},
        "frames": [{"name": p.name, "sha256": h} for p, h in zip(frame_files, frame_hashes)],
        "frame_count": len(frame_files),
        "frame_dims": list(ppm_dims(frame_files[0])) if frame_files else None,
        "frames_digest": frames_digest(frame_hashes),
        "audio_pcm_f32le_sha256": pcm_sha,
        "audio_pcm_bytes": pcm_bytes,
        "real_s": float(real.group(1)) if real else None,
        "peak_footprint_bytes": int(peak.group(1)) if peak else None,
        "max_rss_bytes": int(rss.group(1)) if rss else None,
        "profile": profile_parse.parse(text),
        "suspicious_stderr": suspicious_lines(text),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", required=True, type=Path, help="build directory written by build.py")
    parser.add_argument("--cell", required=True, choices=contracts.cell_ids())
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    record = json.loads((args.build / "build.json").read_text())
    result = run_cell(record, args.cell, args.out)
    print(json.dumps({k: result[k] for k in ("cell", "exit_code", "frame_count", "frames_digest",
                                             "audio_pcm_f32le_sha256", "real_s", "peak_footprint_bytes")}))
    return 0 if result["exit_code"] == 0 and result["frame_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
