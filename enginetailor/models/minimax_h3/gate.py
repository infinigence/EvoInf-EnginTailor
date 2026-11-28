"""Acceptance gate for the MiniMax-H3 lane.

Layers (task §4):
- E (exact):  every frame sha256 and the decoded-PCM sha256 equal the frozen capture.
- S (sanity): exit 0, frame count and dimensions, no suspicious stderr, footprint ceiling.
- N (numeric) is NOT available yet: its bars are calibrated from controls and approved by the
  owner. Until ``testdata/h3-gate-bars.json`` exists, only E-exact candidates can pass.

Prints exactly one line matching ``^(GATE|CONTROL) (PASS|FAIL)``.

    python -m enginetailor.models.minimax_h3.gate [--build DIR] [--cells ...] [--negative-control]

``--negative-control`` runs the same cells with seed 43 and must be convicted (CONTROL PASS
means the gate rejected the perturbed run).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, runner


def load_capture() -> dict:
    capture = json.loads(contracts.CAPTURE_PATH.read_text())
    cases_sha = hashlib.sha256(contracts.CASES_PATH.read_bytes()).hexdigest()
    if capture["cases_sha256"] != cases_sha:
        raise RuntimeError("h3-cases.json differs from the cases the capture was frozen with")
    if capture["model"]["revision"] != contracts.MODEL_REVISION:
        raise RuntimeError("capture model revision differs from the lane pin")
    for name, digest in capture["anchors"].items():
        if hashlib.sha256(contracts.anchor_path(name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"anchor {name} differs from the capture pin")
    return capture


def judge_cell(record: dict, frozen: dict) -> dict:
    """Layer S + Layer E verdict for one run record against one frozen cell."""
    problems = []
    if record["exit_code"] != 0:
        problems.append(f"exit code {record['exit_code']}")
    if record["frame_count"] != frozen["frame_count"]:
        problems.append(f"frame count {record['frame_count']} != {frozen['frame_count']}")
    if record["frame_dims"] != frozen["frame_dims"]:
        problems.append(f"frame dims {record['frame_dims']} != {frozen['frame_dims']}")
    if record["suspicious_stderr"]:
        problems.append(f"suspicious stderr: {record['suspicious_stderr'][:2]}")
    peak = record.get("peak_footprint_bytes")
    if peak is None or peak > contracts.FOOTPRINT_CEILING_BYTES:
        problems.append(f"peak footprint {peak} missing or above ceiling")
    sanity = not problems
    got = [f["sha256"] for f in record["frames"]]
    want = [f["sha256"] for f in frozen["frames"]]
    frames_equal = sum(1 for a, b in zip(got, want) if a == b)
    audio_equal = record["audio_pcm_f32le_sha256"] == frozen["audio_pcm_f32le_sha256"]
    exact = sanity and got == want and audio_equal
    return {"cell": record["cell"], "sanity": sanity, "problems": problems, "exact": exact,
            "frames_equal": frames_equal, "frames_total": len(want), "audio_equal": audio_equal}


def evaluate(records: dict[str, dict], capture: dict) -> list[dict]:
    return [judge_cell(records[cell_id], capture["cells"][cell_id]) for cell_id in records]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MiniMax-H3 lane acceptance gate")
    parser.add_argument("--build", type=Path, default=None,
                        help="existing build dir; default builds the checkout into a temp dir")
    parser.add_argument("--cells", nargs="*", default=None)
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    marker = "CONTROL" if args.negative_control else "GATE"
    try:
        capture = load_capture()
        work = Path(args.out or tempfile.mkdtemp(prefix="minimax-h3-gate-"))
        build_dir = args.build or work / "build"
        record = build_mod.build(build_dir)
        build_mod.verify(record)
        cells = args.cells or contracts.cell_ids()
        extra = ("--seed", "43") if args.negative_control else ()
        records = {c: runner.run_cell(record, c, work / "runs" / c, extra_flags=extra) for c in cells}
        verdicts = evaluate(records, capture)
        (work / "gate.json").write_text(json.dumps({"negative_control": args.negative_control,
                                                     "build": record, "verdicts": verdicts}, indent=1))
        passed = all(v["exact"] for v in verdicts)
        detail = " ".join(f"{v['cell']}:{v['frames_equal']}/{v['frames_total']}"
                          f"{'+audio' if v['audio_equal'] else '-audio'}" for v in verdicts)
        if args.negative_control:
            # The control must be rejected: any cell judged exact is a gate that cannot tell runs apart.
            print(f"CONTROL {'FAIL' if any(v['exact'] for v in verdicts) else 'PASS'}: seed-43 runs "
                  f"{'accepted' if any(v['exact'] for v in verdicts) else 'convicted'} ({detail}) evidence={work}")
            return 0 if not any(v["exact"] for v in verdicts) else 1
        print(f"GATE {'PASS' if passed else 'FAIL'}: layer E exact ({detail}) evidence={work}")
        return 0 if passed else 1
    except Exception as exc:  # the gate must always print its one marker line
        print(f"{marker} FAIL: {type(exc).__name__}: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
