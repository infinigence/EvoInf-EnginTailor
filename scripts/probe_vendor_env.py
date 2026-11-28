#!/usr/bin/env python3
"""Phase-0 vendor / third-party stack probe for EngineTailor campaigns.

Purpose
-------
Make the shared conda env **explicit** to manager/workers: which packages are
present, where they live, and which editability tier they belong to
(see ``docs/library-source-fusion.md``).

This script does **not** ``pip install`` or mutate ``site-packages``. Missing
tip packages → escalate / fix the shared env offline. Vendor deepen goes under
``vendor/`` (or a documented editable pin), never a silent edit of stock wheels.

Usage
-----
  conda activate sglang   # or the campaign-pinned env
  python scripts/probe_vendor_env.py
  python scripts/probe_vendor_env.py --json
  python scripts/probe_vendor_env.py --require   # exit 1 if tip-critical missing
  python scripts/probe_vendor_env.py --out runs/baseline/vendor-env.md

Exit codes
----------
  0  report written (warnings allowed unless --require)
  1  --require and a tip-critical package is missing / unimportable
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

# Editability tiers (docs/library-source-fusion.md §3)
#   A  header-JIT / source-visible → prefer vendor/ copy + NVRTC
#   B  open-source prebuilt → readable; deepen often needs rebuild
#   C  closed / no epilogue → swap backend or accept boundary
TIER_A = "A"
TIER_B = "B"
TIER_C = "C"


@dataclass
class PkgRow:
    name: str
    tier: str
    role: str  # tip-critical | tip-recommended | anchor | optional
    present: bool
    version: str = ""
    path: str = ""
    note: str = ""
    editable_hint: str = ""


@dataclass
class AssetRow:
    name: str
    path: str
    present: bool
    note: str = ""


@dataclass
class Report:
    ts: str
    python: str
    conda_env: str
    cuda_available: bool
    gpu_name: str
    packages: list[PkgRow] = field(default_factory=list)
    assets: list[AssetRow] = field(default_factory=list)
    policy: list[str] = field(default_factory=list)
    missing_critical: list[str] = field(default_factory=list)
    missing_recommended: list[str] = field(default_factory=list)


def _ver(mod: Any) -> str:
    for k in ("__version__", "version", "VERSION"):
        v = getattr(mod, k, None)
        if v is not None:
            return str(v)
    return "?"


def _path(mod: Any) -> str:
    p = getattr(mod, "__file__", None)
    if p:
        return str(Path(p).resolve())
    return getattr(mod, "__path__", ["?"])[0] if hasattr(mod, "__path__") else "?"


def _try_import(name: str) -> tuple[bool, Any, str]:
    try:
        return True, importlib.import_module(name), ""
    except Exception as e:  # noqa: BLE001 — probe must never crash mid-report
        return False, None, f"{type(e).__name__}: {e}"


def _probe_pkg(
    name: str,
    *,
    tier: str,
    role: str,
    import_name: str | None = None,
    editable_hint: str = "",
    note: str = "",
) -> PkgRow:
    ok, mod, err = _try_import(import_name or name)
    if not ok:
        return PkgRow(
            name=name,
            tier=tier,
            role=role,
            present=False,
            note=err or note,
            editable_hint=editable_hint,
        )
    return PkgRow(
        name=name,
        tier=tier,
        role=role,
        present=True,
        version=_ver(mod),
        path=_path(mod),
        note=note,
        editable_hint=editable_hint,
    )


def build_report() -> Report:
    cuda_ok = False
    gpu = ""
    ok, torch, err = _try_import("torch")
    if ok and torch is not None:
        try:
            cuda_ok = bool(torch.cuda.is_available())
            if cuda_ok:
                gpu = str(torch.cuda.get_device_name(0))
        except Exception as e:  # noqa: BLE001
            gpu = f"cuda-query-failed: {e}"

    packages = [
        _probe_pkg(
            "torch",
            tier=TIER_C,
            role="tip-critical",
            note="runtime; do not reinstall per-task",
        ),
        _probe_pkg(
            "flashinfer",
            tier=TIER_B,
            role="tip-critical",
            editable_hint="prefer API reuse; deepen needs rebuild of _C.so — budget a dedicated TASK",
        ),
        _probe_pkg(
            "deep_gemm",
            tier=TIER_A,
            role="tip-recommended",
            editable_hint="NEVER edit site-packages; deepen via vendor/deep_gemm_enginetailor (NVRTC headers)",
        ),
        _probe_pkg(
            "triton",
            tier=TIER_A,
            role="tip-recommended",
            editable_hint="kernel source in tree / JIT; pin version with env",
        ),
        _probe_pkg(
            "sgl_kernel",
            tier=TIER_B,
            role="tip-recommended",
            editable_hint="prebuilt; SGL JIT headers are the A-tier deepen surface",
        ),
        _probe_pkg(
            "sglang",
            tier=TIER_A,
            role="anchor",
            editable_hint="jit_kernel/*.cuh are A-tier; prefer vendorize headers over editing install",
        ),
        _probe_pkg(
            "flash_attn.cute",
            tier=TIER_A,
            role="tip-recommended",
            import_name="flash_attn.cute",
            editable_hint="CuTe / FA4 path; source-visible preference over cuDNN SDPA when gate-safe",
        ),
    ]

    assets = [
        AssetRow(
            name="enginetailor DeepGEMM SwiGLU patch sources",
            path=str(REPO / "enginetailor" / "kernels" / "deepgemm_swiglu"),
            present=(REPO / "enginetailor" / "kernels" / "deepgemm_swiglu").is_dir(),
            note="canonical patch inputs; materialize into vendor/ at runtime",
        ),
        AssetRow(
            name="vendor/deep_gemm_enginetailor",
            path=str(REPO / "vendor" / "deep_gemm_enginetailor"),
            present=(REPO / "vendor" / "deep_gemm_enginetailor").is_dir(),
            note="derived editable copy (gitignored); created by enginetailor.backends.dg_swiglu on demand",
        ),
        AssetRow(
            name="docs/library-source-fusion.md",
            path=str(REPO / "docs" / "library-source-fusion.md"),
            present=(REPO / "docs" / "library-source-fusion.md").is_file(),
            note="A/B/C tier policy",
        ),
    ]

    missing_crit = [p.name for p in packages if p.role == "tip-critical" and not p.present]
    missing_rec = [p.name for p in packages if p.role == "tip-recommended" and not p.present]

    policy = [
        "Do NOT pip-install / upgrade tip packages inside a worker session — pin the shared env in Phase 0.",
        "Reuse APIs first; vendor deepen only when reuse APIs leave measured headroom (floor G12).",
        "Deepen under vendor/ or a documented editable pin; never mutate stock site-packages.",
        "Record package version + path (+ vendor hash if deepened) in RESULT.md.",
        "Oracle / gate judges remain untouchable (floor G1).",
    ]

    return Report(
        ts=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        python=sys.version.split()[0],
        conda_env=os.environ.get("CONDA_DEFAULT_ENV", ""),
        cuda_available=cuda_ok,
        gpu_name=gpu,
        packages=packages,
        assets=assets,
        policy=policy,
        missing_critical=missing_crit,
        missing_recommended=missing_rec,
    )


def render_md(r: Report) -> str:
    lines = [
        f"# Vendor env probe — {r.ts}",
        "",
        f"- python: `{r.python}`",
        f"- conda: `{r.conda_env or '(unset)'}`",
        f"- platform: `{platform.platform()}`",
        f"- cuda_available: **{r.cuda_available}**"
        + (f" (`{r.gpu_name}`)" if r.gpu_name else ""),
        "",
        "## Packages",
        "",
        "| name | tier | role | present | version | path / note |",
        "|---|---|---|---|---|---|",
    ]
    for p in r.packages:
        status = "YES" if p.present else "**NO**"
        detail = p.path if p.present else p.note
        if p.present and p.editable_hint:
            detail = f"{detail} · _{p.editable_hint}_"
        elif (not p.present) and p.editable_hint:
            detail = f"{detail} · _{p.editable_hint}_"
        lines.append(
            f"| `{p.name}` | {p.tier} | {p.role} | {status} | {p.version or '—'} | {detail} |"
        )

    lines += ["", "## Repo assets", "", "| name | present | path | note |", "|---|---|---|---|"]
    for a in r.assets:
        lines.append(
            f"| `{a.name}` | {'YES' if a.present else 'NO'} | `{a.path}` | {a.note} |"
        )

    lines += ["", "## Policy (agent-facing)", ""]
    for i, s in enumerate(r.policy, 1):
        lines.append(f"{i}. {s}")

    if r.missing_critical:
        lines += [
            "",
            "## Missing tip-critical",
            "",
            "Escalate / fix the **shared** env offline. Do not `pip install` in-worker.",
            "",
            ", ".join(f"`{n}`" for n in r.missing_critical),
        ]
    if r.missing_recommended:
        lines += [
            "",
            "## Missing tip-recommended",
            "",
            ", ".join(f"`{n}`" for n in r.missing_recommended),
            "",
            "Campaign may proceed for Phase 0 gate on torch-only paths, but tip "
            "levers that need these packages are blocked until the shared env is fixed.",
        ]

    lines += [
        "",
        "## Related",
        "",
        "- `docs/OPTIMIZATION-FLOOR-checklist.md` Phase 0",
        "- `docs/library-source-fusion.md`",
        "- floor G12 / OBJECTIVE vendor deepen",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="emit JSON instead of markdown")
    ap.add_argument("--out", type=Path, help="also write report to this path")
    ap.add_argument(
        "--require",
        action="store_true",
        help="exit 1 if any tip-critical package is missing",
    )
    args = ap.parse_args()

    report = build_report()
    payload = {
        **{k: getattr(report, k) for k in ("ts", "python", "conda_env", "cuda_available", "gpu_name")},
        "packages": [asdict(p) for p in report.packages],
        "assets": [asdict(a) for a in report.assets],
        "policy": report.policy,
        "missing_critical": report.missing_critical,
        "missing_recommended": report.missing_recommended,
    }

    text = json.dumps(payload, indent=2) if args.json else render_md(report)
    print(text)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text if args.json else render_md(report), encoding="utf-8")
        print(f"\n# wrote {args.out}", file=sys.stderr)

    if args.require and report.missing_critical:
        print(
            f"probe_vendor_env: missing tip-critical: {report.missing_critical}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
