"""Run the Layer N calibration controls for the MiniMax-H3 gate (task §4). Measurement only.

Each control is one fresh-process run of a frozen cell through ``runner.run_cell`` with extra
h3 flags or a different seed. The numbers (PSNR/SSIM/audio SNR against the frozen reference
store) are computed afterwards by ``layer_n_metrics.py``, which needs numpy; this module does
not, so it runs under the lane interpreter.

Controls (meaning fixed before any number is seen):

* positive, expected exact: ``--ssd-streaming`` (upstream reports byte-identical);
* positive, accepted approximation: ``--use-int8-row-fc2`` (upstream's M5 path), and each
  ``--use-slower-*`` fallback (the close-reference paths);
* negative, must FAIL: ``--layers 40 --reuse 3`` (upstream: "loses fine detail and can change
  framing"), ``--layers 45 --reuse 2`` (upstream's "fast" preset: computes less of the model),
  and seed 43 (a different video).

    python -m enginetailor.models.minimax_h3.calibrate --build runs/<slug>/build --out runs/<slug>/layer-n
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from enginetailor.models.minimax_h3 import gate, runner

SLOWER = (
    "--use-slower-bf16-mlp", "--use-slower-bf16-qkv", "--use-slower-bf16-attention-output",
    "--use-slower-row-major-attention-output", "--use-slower-unfused-int8-inputs",
    "--use-slower-unfused-qkv-rope", "--use-slower-scalar-qkv-rms", "--use-slower-uncached-int8-scales",
    "--use-slower-dynamic-fc1-k", "--use-slower-grouped-quantizer",
)

CONTROLS = (
    [("ssd-streaming", "positive_exact", ("--ssd-streaming",)),
     ("int8-row-fc2", "positive_approx", ("--use-int8-row-fc2",))]
    + [(flag[2:], "positive_approx", (flag,)) for flag in SLOWER]
    + [("layers40-reuse3", "negative", ("--layers", "40", "--reuse", "3")),
       ("layers45-reuse2", "negative", ("--layers", "45", "--reuse", "2")),
       ("seed43", "negative", ("--seed", "43"))]
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cells", nargs="*", default=["s1-establish"])
    parser.add_argument("--only", nargs="*", default=None, help="subset of control names")
    args = parser.parse_args(argv)
    record = json.loads((args.build / "build.json").read_text())
    capture = gate.load_capture()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    index = []
    for cell in args.cells:
        for name, kind, flags in CONTROLS:
            if args.only and name not in args.only:
                continue
            target = out / cell / name
            if (target / "record.json").exists():
                rec = json.loads((target / "record.json").read_text())
            else:
                rec = runner.run_cell(record, cell, target, extra_flags=flags)
            verdict = gate.judge_cell(rec, capture["cells"][cell])
            row = {"cell": cell, "control": name, "kind": kind, "flags": list(flags), "exit_code": rec["exit_code"],
                   "exact": verdict["exact"], "frames_equal": verdict["frames_equal"],
                   "frames_total": verdict["frames_total"], "audio_equal": verdict["audio_equal"],
                   "real_s": rec["real_s"], "dir": str(target)}
            index.append(row)
            print(json.dumps(row), flush=True)
            (out / "index.json").write_text(json.dumps(index, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
