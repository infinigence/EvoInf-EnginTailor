"""Zero-base new-model bring-up CLI: scaffold minimal lanes and calibrate A/A noise floors.

Subcommands:
  scaffold      generate a Phase-0 minimal model/gate/bench starter kit for a new family
  calibrate-aa  run interleaved A/A twin trials on a stock command to measure noise floor & MDE

Stdlib-only so it runs on any host before installing heavy ML runtimes.
See ``skills/enginetailor-new-model-bringup/SKILL.md`` for the full Stage-0 / Stage-0.5 protocol.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

AA_SCHEMA = "enginetailor.bringup.aa_calibration.v1"
_FAMILY_RE = re.compile(r"^[a-z][a-z0-9_]{1,40}$")
_MODALITIES = ("llm", "diffusion", "vla")
_PRECISIONS = ("bf16", "fp16", "fp8", "int8")


def _validate_family(name: str) -> str:
    clean = name.strip()
    if not _FAMILY_RE.fullmatch(clean):
        raise ValueError(
            f"invalid family name {name!r}; use lowercase snake_case starting with a letter (e.g. 'qwen4')"
        )
    return clean


def _class_name(family: str) -> str:
    return "".join(part.capitalize() for part in family.split("_"))


def _render_scaffold_files(family: str, modality: str, precision: str) -> dict[str, str]:
    cls = _class_name(family)
    gate_rule = {
        "llm": "teacher-forced per-step top-1 >= 98% (+ token identity for exact paths; Δppl <= 1.0% for quant)",
        "diffusion": "Layer-E bit-exact frame/PCM digest for default path; coarse guardrails + review-pack for opt-in",
        "vla": "action trajectory L_inf / MSE within faithful baseline-vs-oracle drift",
    }[modality]

    init_py = f'"""Minimal complete target lane for {family} ({modality}, {precision})."""\n'

    model_py = f'''"""Minimal readable reference oracle and candidate seam for `{family}` ({modality}).

Owner Phase-0 checklist:
  1. Implement `{cls}.forward` as the minimal, trusted eager oracle matching the frozen golden capture.
  2. Freeze `{cls}.forward` in `orchestrate/guard.py` (MODEL_SPECS) before starting optimization.
  3. Put all optimization experiments behind `{cls}.forward_fast` (or explicit backend hooks).
"""

from __future__ import annotations


class {cls}:
    """Minimal complete model container for `{family}`."""

    precision = {precision!r}
    modality = {modality!r}

    def forward(self, inputs):
        """FROZEN ORACLE: keep exact, readable, and unoptimized."""
        raise NotImplementedError(
            "Implement {cls}.forward and verify it against the Phase-0 frozen golden capture."
        )

    def forward_fast(self, inputs):
        """Candidate execution path — starts identical to the frozen oracle."""
        return self.forward(inputs)
'''

    gate_py = f'''"""Protected acceptance gate for `{family}` ({modality}, {precision}).

Contract: {gate_rule}

Supports:
  * Faithful check -> prints ``GATE PASS`` on exit 0.
  * ``--negative-control`` -> deliberately corrupts candidate; prints ``CONTROL PASS`` iff rejected.
  * ``--positive-control-delay-ms <ms>`` -> injects a known delay to verify bench/e2e fidelity.
"""

from __future__ import annotations

import argparse
import sys
import time


def run_faithful(*, corrupt: bool = False, delay_ms: float = 0.0) -> tuple[bool, str]:
    if delay_ms > 0:
        time.sleep(delay_ms / 1e3)
    # TODO(Phase-0.5): replace this placeholder with real oracle-vs-candidate evaluation
    # against the SHA-256 frozen golden capture, then register this module in
    # orchestrate/gate_registry.py and orchestrate/guard.py.
    if corrupt:
        return False, "corrupted candidate rejected (replace with real {modality} mutation control)"
    return False, "unimplemented Phase-0 gate: bind golden capture and oracle comparison before registration"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Acceptance gate for {family} ({modality}).")
    ap.add_argument("--negative-control", action="store_true",
                    help="inject deliberate corruption; must fail faithful check to print CONTROL PASS")
    ap.add_argument("--positive-control-delay-ms", type=float, default=0.0,
                    help="inject known delay (ms) to verify bench/serving path fidelity")
    args = ap.parse_args(argv)

    ok, detail = run_faithful(
        corrupt=args.negative_control,
        delay_ms=args.positive_control_delay_ms,
    )
    if args.negative_control:
        if not ok:
            print(f"CONTROL PASS: {{detail}}")
            return 0
        print(f"CONTROL FAIL: gate failed to convict corrupted candidate ({{detail}})", file=sys.stderr)
        return 1
    if ok:
        print(f"GATE PASS: {{detail}}")
        return 0
    print(f"GATE FAIL: {{detail}}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''

    bench_py = f'''"""Paired benchmark harness for `{family}` ({modality}, {precision}).

Emits machine-readable ``METRIC <name>=<value>`` lines compatible with
``python -m enginetailor bringup calibrate-aa``.
"""

from __future__ import annotations

import argparse
import statistics
import time


def measure_once(*, delay_ms: float = 0.0) -> float:
    """Measure one unmodified workload unit in milliseconds."""
    t0 = time.perf_counter()
    if delay_ms > 0:
        time.sleep(delay_ms / 1e3)
    # TODO(Phase-0.5): invoke the exact serving/inference path with warm weights and fresh request cache.
    return (time.perf_counter() - t0) * 1e3


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Paired benchmark for {family}.")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--delay-ms", type=float, default=0.0,
                    help="positive-control synthetic delay injected into the timed region")
    args = ap.parse_args(argv)
    samples = [measure_once(delay_ms=args.delay_ms) for _ in range(max(1, args.repeats))]
    med = statistics.median(samples)
    print(f"METRIC latency_ms={{med:.4f}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

    checklist_md = f'''# Phase-0 Bring-Up Checklist — `{family}` ({modality}, {precision})

Follow `skills/enginetailor-new-model-bringup/SKILL.md`:

- [ ] **Memory-fit arithmetic**: checkpoint + KV/state + activations fit with 0 swap growth.
- [ ] **Adopt-vs-Build audit**: upstream runtime / Peer Anchor recorded.
- [ ] **Frozen Golden Capture**: unmodified stock output hashed (SHA-256) before any optimization.
- [ ] **4-Check Acceptance Calibration**:
  1. Faithful baseline: `python -m enginetailor.models.{family}.gate` → `GATE PASS`
  2. Negative control: `python -m enginetailor.models.{family}.gate --negative-control` → `CONTROL PASS`
  3. Positive control: inject `--delay-ms` and verify bench + e2e report matching delta
  4. A/A noise floor: `python -m enginetailor bringup calibrate-aa --command "..." --metric-regex "latency_ms=([0-9.]+)"`
- [ ] **Owner-reviewed registration**: register `{family}` in `orchestrate/gate_registry.py` and `orchestrate/guard.py` (`MODEL_SPECS`).
'''

    return {
        "__init__.py": init_py,
        "model.py": model_py,
        "gate.py": gate_py,
        "bench.py": bench_py,
        "BRINGUP-CHECKLIST.md": checklist_md,
    }


def scaffold_family(
    family: str,
    *,
    modality: str,
    precision: str = "bf16",
    out_dir: Path,
    force: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Create a Phase-0 minimal engine + gate + bench starter kit in ``out_dir``."""
    clean_family = _validate_family(family)
    if modality not in _MODALITIES:
        raise ValueError(f"modality must be one of {_MODALITIES}")
    if precision not in _PRECISIONS:
        raise ValueError(f"precision must be one of {_PRECISIONS}")

    files = _render_scaffold_files(clean_family, modality, precision)
    target_dir = out_dir.resolve()
    existing = [name for name in files if (target_dir / name).exists()]
    if existing and not force:
        raise FileExistsError(
            f"refusing to overwrite existing files in {target_dir}: {', '.join(existing)} (pass --force)"
        )
    written: list[str] = []
    if not dry_run:
        target_dir.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            path = target_dir / name
            path.write_text(content, encoding="utf-8")
            written.append(str(path))
    else:
        written = [str(target_dir / name) for name in files]

    return {
        "family": clean_family,
        "modality": modality,
        "precision": precision,
        "out_dir": str(target_dir),
        "dry_run": dry_run,
        "files": written,
    }


def _extract_metric(text: str, pattern: re.Pattern[str]) -> float:
    matches = list(pattern.finditer(text))
    if not matches:
        raise ValueError(f"metric regex {pattern.pattern!r} did not match command output")
    last = matches[-1]
    raw = last.group(1) if last.lastindex else last.group(0)
    value = float(raw)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"extracted metric must be finite and > 0 (got {raw!r})")
    return value


def calibrate_aa(
    command: str,
    metric_regex: str,
    *,
    pairs: int = 5,
    max_drift_pct: float = 0.5,
    timeout_s: float = 600.0,
    runner=None,
) -> dict[str, Any]:
    """Run ``pairs`` interleaved A/A twin runs of ``command`` and quantify the noise floor."""
    if pairs < 2:
        raise ValueError("pairs must be >= 2 for A/A calibration")
    if max_drift_pct <= 0:
        raise ValueError("max_drift_pct must be > 0")
    pattern = re.compile(metric_regex)
    argv = shlex.split(command)
    if not argv:
        raise ValueError("command must not be empty")

    def _default_run() -> str:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()[-400:]
            raise RuntimeError(f"A/A command exited {proc.returncode}: {detail}")
        return proc.stdout + "\n" + proc.stderr

    exec_fn = runner or _default_run
    a_samples: list[float] = []
    b_samples: list[float] = []
    pair_drifts: list[float] = []

    for _ in range(pairs):
        a_val = _extract_metric(exec_fn(), pattern)
        b_val = _extract_metric(exec_fn(), pattern)
        a_samples.append(a_val)
        b_samples.append(b_val)
        drift = abs(b_val - a_val) / a_val * 100.0
        pair_drifts.append(round(drift, 4))

    med_a = statistics.median(a_samples)
    med_b = statistics.median(b_samples)
    med_drift = abs(med_b - med_a) / med_a * 100.0
    max_pair_drift = max(pair_drifts)
    all_vals = a_samples + b_samples
    spread = (max(all_vals) - min(all_vals)) / statistics.median(all_vals) * 100.0
    noise_floor = max(med_drift, max_pair_drift)
    passed = max_pair_drift <= max_drift_pct

    return {
        "schema": AA_SCHEMA,
        "command": command,
        "metric_regex": metric_regex,
        "pairs": pairs,
        "max_drift_pct": max_drift_pct,
        "a_samples": [round(x, 6) for x in a_samples],
        "b_samples": [round(x, 6) for x in b_samples],
        "pair_drifts_pct": pair_drifts,
        "median_a": round(med_a, 6),
        "median_b": round(med_b, 6),
        "median_drift_pct": round(med_drift, 4),
        "max_pair_drift_pct": round(max_pair_drift, 4),
        "within_arm_spread_pct": round(spread, 4),
        "recommended_noise_floor_pct": round(noise_floor, 4),
        "recommended_mde_pct": round(2.0 * noise_floor, 4),
        "passed": passed,
        "advise_flag": f"--noise-floor-pct {noise_floor:.3f}",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Zero-base new-model bring-up: scaffold and A/A calibration.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("scaffold", help="generate Phase-0 model/gate/bench starter files for a new family")
    ps.add_argument("--family", required=True, help="lowercase snake_case family name (e.g. qwen4)")
    ps.add_argument("--modality", required=True, choices=_MODALITIES)
    ps.add_argument("--precision", default="bf16", choices=_PRECISIONS)
    ps.add_argument("--out-dir", default=None, help="destination directory (default enginetailor/models/<family>)")
    ps.add_argument("--force", action="store_true", help="overwrite existing files")
    ps.add_argument("--dry-run", action="store_true", help="print planned files without writing")

    pa = sub.add_parser("calibrate-aa", help="run interleaved A/A twin calibration on a stock benchmark command")
    pa.add_argument("--command", required=True, help="unmodified stock benchmark command to time")
    pa.add_argument("--metric-regex", required=True, help="regex with capture group for the numeric metric")
    pa.add_argument("--pairs", type=int, default=5, help="number of interleaved A/A pairs (default 5)")
    pa.add_argument("--max-drift-pct", type=float, default=0.5, help="maximum pair drift in percent (default %(default)s)")
    pa.add_argument("--timeout-s", type=float, default=600.0)
    pa.add_argument("--out", default=None, help="optional output JSON path")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "scaffold":
            out_dir = Path(args.out_dir) if args.out_dir else (Path("enginetailor") / "models" / args.family)
            res = scaffold_family(
                args.family,
                modality=args.modality,
                precision=args.precision,
                out_dir=out_dir,
                force=args.force,
                dry_run=args.dry_run,
            )
            print(json.dumps(res, indent=2))
            return 0
        res = calibrate_aa(
            args.command,
            args.metric_regex,
            pairs=args.pairs,
            max_drift_pct=args.max_drift_pct,
            timeout_s=args.timeout_s,
        )
        payload = json.dumps(res, indent=2) + "\n"
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(payload, encoding="utf-8")
        print(payload, end="")
        return 0 if res["passed"] else 2
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"bringup error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
