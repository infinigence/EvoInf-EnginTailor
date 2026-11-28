"""Layer N metrics: per-frame PSNR and SSIM, and audio SNR, against the frozen reference store.

Analysis only; needs numpy (run it with an interpreter that has numpy, e.g. the m5-probe venv).
Reads ``calibrate.py``'s ``index.json``, verifies the reference media against the capture pins
before trusting them, and writes ``metrics.json`` plus a one-line-per-control table.

SSIM is computed on BT.601 luma with an 8x8 uniform window (stride 1), C1=(0.01*255)^2,
C2=(0.03*255)^2 — fixed here so the bars calibrated on it mean one thing.

    python layer_n_metrics.py <layer-n dir>
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

LANE = Path(__file__).resolve().parent
CAPTURE = json.loads((LANE / "testdata" / "h3-baseline-capture.json").read_text())
STORE = Path("~/.config/enginetailor/minimax-h3-baselines").expanduser()


def read_ppm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    tokens = data.split(maxsplit=3)
    width, height = int(tokens[1]), int(tokens[2])
    return np.frombuffer(data[-width * height * 3:], dtype=np.uint8).reshape(height, width, 3)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return math.inf if mse == 0 else 10.0 * math.log10(255.0 ** 2 / mse)


def _box(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), axis=0), axis=1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def ssim(a: np.ndarray, b: np.ndarray, k: int = 8) -> float:
    # Explicit weighted sum: numpy 2.0's Accelerate matmul raises spurious FP flags on macOS.
    def luma(img):
        f = img.astype(np.float64)
        return 0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]
    x, y = luma(a), luma(b)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mx, my = _box(x, k), _box(y, k)
    vx, vy, cxy = _box(x * x, k) - mx * mx, _box(y * y, k) - my * my, _box(x * y, k) - mx * my
    s = ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s.mean())


def audio_snr(ref: np.ndarray, got: np.ndarray) -> float:
    n = min(len(ref), len(got))
    err = float(np.sum((ref[:n].astype(np.float64) - got[:n]) ** 2))
    sig = float(np.sum(ref[:n].astype(np.float64) ** 2))
    return math.inf if err == 0 else 10.0 * math.log10(sig / err)


def verified_reference(cell: str):
    pins = CAPTURE["cells"][cell]
    frames = []
    for entry in pins["frames"]:
        path = STORE / cell / "frames" / entry["name"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"reference frame {path} does not match the capture pin")
        frames.append(read_ppm(path))
    pcm_path = STORE / cell / "audio.f32le"
    if hashlib.sha256(pcm_path.read_bytes()).hexdigest() != pins["audio_pcm_f32le_sha256"]:
        raise RuntimeError(f"reference audio {pcm_path} does not match the capture pin")
    return frames, np.fromfile(pcm_path, dtype=np.float32)


def main(directory: str) -> int:
    root = Path(directory)
    index = json.loads((root / "index.json").read_text())
    refs = {}
    rows = []
    for item in index:
        cell = item["cell"]
        if cell not in refs:
            refs[cell] = verified_reference(cell)
        ref_frames, ref_pcm = refs[cell]
        run = Path(item["dir"])
        got = sorted((run / "frames").glob("*.ppm"))
        row = dict(item)
        if item["exit_code"] != 0 or len(got) != len(ref_frames):
            row.update(psnr_min=None, psnr_mean=None, ssim_min=None, ssim_mean=None, audio_snr_db=None,
                       note="run failed or frame count differs")
        else:
            p = [psnr(r, read_ppm(g)) for r, g in zip(ref_frames, got)]
            s = [ssim(r, read_ppm(g)) for r, g in zip(ref_frames, got)]
            pcm = np.fromfile(run / "audio.f32le", dtype=np.float32) if (run / "audio.f32le").exists() else None
            finite = [v for v in p if math.isfinite(v)]
            row.update(psnr_min=min(p), psnr_mean=(sum(finite) / len(finite)) if finite else math.inf,
                       ssim_min=min(s), ssim_mean=sum(s) / len(s),
                       audio_snr_db=audio_snr(ref_pcm, pcm) if pcm is not None else None)
        rows.append(row)
        fmt = lambda v: "inf" if v == math.inf else ("-" if v is None else f"{v:.4f}" if v < 2 else f"{v:.2f}")
        print(f"{row['cell']:10s} {row['control']:34s} {row['kind']:16s} exact={str(row['exact']):5s} "
              f"psnr_min={fmt(row['psnr_min'])} psnr_mean={fmt(row['psnr_mean'])} "
              f"ssim_min={fmt(row['ssim_min'])} audio_snr={fmt(row['audio_snr_db'])}", flush=True)
    (root / "metrics.json").write_text(json.dumps(rows, indent=1, default=lambda v: str(v)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
