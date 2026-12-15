"""CPU-only smoke gate — the cheap check that nothing on `main` is *structurally*
broken, without a GPU or the 4B weights.

    python -m enginetailor.smoke

The three real judges (`bench_graph`, `run_qwen3`, `tour`) all need CUDA + a
loaded Qwen3-4B, so a refactor that breaks an *import* or a *function signature*
ships silently and only explodes 1–3 minutes into a worker's run on a GPU box.
That is exactly how `tour.py` broke: commit 2c3d593 deleted `graph_decode` from
`bench_graph`, but nothing imported `tour` in a CPU-runnable path, so the dead
import went unnoticed until it crashed a judge.

This gate closes that gap in ~seconds:

  1. import every module in the package (recursively, incl. ops/) — catches dead
     imports / syntax errors, including in the judges themselves and in an op
     file nothing else imports yet.
  2. run the op harness on CPU at tiny shapes — catches a variant whose signature
     or output shape drifted from its reference. Those are STRUCTURAL failures
     and fail the gate; a variant that merely can't run in this environment
     (GPU-only kernel on CPU, missing optional library) is SKIP and does not.

It is a *smoke* test, not an acceptance gate: green here means "the code loads
and the ops still line up," NOT "the optimization is correct." Acceptance is
still the end-to-end gate (`bench_graph` top-1 >=98%, `run_qwen3` -> Paris,
`tour`). Run this before any commit to `main` so "nothing unverified touches
main" has a mechanical floor, not just a social one.
"""

from __future__ import annotations

import importlib
import importlib.util
import pkgutil
import sys

import enginetailor


# Optional dependency roots used only by target-specific adapters.  The smoke
# interface is structural: a missing declared third-party adapter is a SKIP,
# while a broken ``enginetailor.*`` import or an undeclared dependency is a failure.
# Keep this list at dependency granularity so adding a module behind an existing
# adapter does not require another smoke exception.
_OPTIONAL_DEPENDENCY_ROOTS = frozenset(
    {
        "cudnn",
        "coremltools",
        "diffusers",
        "flashinfer",
        "metalinfer",
        "mlx",
        "mlx_vlm",
        "numpy",
        "sentencepiece",
        "transformers",
        "triton",
    }
)


def _missing_optional_dependency(error: BaseException) -> str | None:
    """Return the declared missing dependency root, otherwise ``None``.

    ``ImportError`` is not automatically optional: that would hide misspelled
    internal imports and partially broken installed packages.  Only a direct
    ``ModuleNotFoundError`` for a declared external root is skippable.
    """

    if not isinstance(error, ModuleNotFoundError) or not error.name:
        return None
    root = error.name.split(".", 1)[0]
    try:
        dependency_absent = importlib.util.find_spec(root) is None
    except (ImportError, AttributeError, ValueError):
        dependency_absent = False
    if root in _OPTIONAL_DEPENDENCY_ROOTS and dependency_absent:
        return root
    return None


def _import_all():
    """Import every submodule of enginetailor, recursively. A dead import
    anywhere — including in a judge that no fast path exercises, or an ops/
    file not yet wired into anything — raises here instead of at GPU time."""
    failed = []
    for info in pkgutil.walk_packages(enginetailor.__path__, prefix="enginetailor."):
        name = info.name
        try:
            importlib.import_module(name)
            print(f"  import {name:<28} OK")
        except Exception as e:  # noqa: BLE001 — the whole point is to surface any failure
            dependency = _missing_optional_dependency(e)
            if dependency is not None:
                print(
                    f"  import {name:<28} SKIP  optional dependency "
                    f"{dependency!r} is absent"
                )
                continue
            print(f"  import {name:<28} FAIL  {type(e).__name__}: {str(e).splitlines()[0][:60]}")
            failed.append((name, e))
    return failed


def _is_env_limit(e):
    """An exception that means "this variant can't run HERE" (missing optional
    library, GPU-only kernel on a CPU box) — a SKIP, not a structural break.
    Signature/shape drift (a TypeError, or our own "shape mismatch" ValueError)
    has no device keyword and stays structural."""
    if isinstance(e, ImportError):  # covers ModuleNotFoundError
        return True
    # A device-requirement message means the variant is GPU-only and simply can't
    # run in this CPU scan — an env limit whatever the exception CLASS. torch
    # raises RuntimeError ("No CUDA GPUs are available"); flashinfer raises
    # ValueError ("Expected a cuda device, but got: cpu"). Key off the message,
    # not the type — our shape-drift ValueError carries no device keyword.
    msg = str(e).lower()
    return "cuda" in msg or "gpu" in msg or "mps" in msg


def _check_ops():
    """Run each op's reference + variants on CPU at tiny shapes. Returns the list
    of STRUCTURAL failures (signature/shape drift). A tolerance FILTER-FAIL is
    not structural (the op filter is not an acceptance authority); an env-limit
    exception (GPU-only variant on CPU) is a SKIP."""
    from .ops.registry import OP_REGISTRY

    structural = []
    for registered in OP_REGISTRY:
        op, shape = registered.op, registered.smoke_shape
        for variant in op.variants:
            try:
                ok, err = op.check(variant, {**shape, "device": "cpu"})
                status = "OK  " if ok else "FILTER-FAIL"  # FAIL here is fine (see note)
                print(f"  op {op.name:<18} {variant:<16} {status}  max_err={err:.1e}")
            except Exception as e:  # noqa: BLE001
                reason = f"{type(e).__name__}: {str(e).splitlines()[0][:40]}"
                if _is_env_limit(e):
                    print(f"  op {op.name:<18} {variant:<16} SKIP  {reason}")
                else:
                    print(f"  op {op.name:<18} {variant:<16} STRUCT-FAIL  {reason}")
                    structural.append((f"{op.name}/{variant}", e))
    return structural


RECIPE_REQUIRED = ["id", "op", "technique", "bottleneck", "hardware",
                   "regime", "verdict", "effect", "evidence", "source", "date"]
RECIPE_VERDICTS = {"WIN", "ANTI", "CONDITIONAL"}


def _check_recipes():
    """Schema-check recipes/*.md (see recipes/SCHEMA.md): flat key:value
    frontmatter, required keys, verdict enum, id == filename stem. A recipe an
    agent can't parse is knowledge lost — schema drift is structural. Also keep
    INDEX.md synchronized with the runnable recipe files."""
    import glob as _glob
    import os as _os
    import re as _re
    root = _os.path.join(_os.path.dirname(__file__), "..", "recipes")
    structural = []
    recipe_paths = []
    for path in sorted(_glob.glob(_os.path.join(root, "*.md"))):
        stem = _os.path.splitext(_os.path.basename(path))[0]
        if stem in ("SCHEMA", "INDEX", "PRINCIPLES"):
            continue
        recipe_paths.append(path)
        lines = open(path).read().splitlines()
        errs = []
        if not lines or lines[0].strip() != "---" or "---" not in lines[1:]:
            errs.append("no frontmatter block")
        else:
            fm = {}
            for ln in lines[1:lines.index("---", 1)]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    fm[k.strip()] = v.strip()
            missing = [k for k in RECIPE_REQUIRED if not fm.get(k)]
            if missing:
                errs.append(f"missing keys: {','.join(missing)}")
            if fm.get("verdict") and fm["verdict"] not in RECIPE_VERDICTS:
                errs.append(f"bad verdict '{fm['verdict']}' (want WIN|ANTI|CONDITIONAL)")
            if fm.get("id") and fm["id"] != stem:
                errs.append(f"id '{fm['id']}' != filename '{stem}'")
        status = "OK  " if not errs else "STRUCT-FAIL"
        print(f"  recipe {stem:<38} {status}  {'; '.join(errs)}")
        for e in errs:
            structural.append((f"recipes/{stem}", ValueError(e)))

    index_path = _os.path.join(root, "INDEX.md")
    index_text = open(index_path).read()
    indexed_files = {
        _os.path.basename(target)
        for target in _re.findall(r"\]\(([^)#?]+\.md)(?:[?#][^)]*)?\)", index_text)
        if _os.path.dirname(_os.path.normpath(target)) == ""
    }
    indexed_files -= {"INDEX.md", "SCHEMA.md", "PRINCIPLES.md"}
    recipe_files = {_os.path.basename(path) for path in recipe_paths}
    missing = sorted(recipe_files - indexed_files)
    stale = sorted(indexed_files - recipe_files)
    index_errs = []
    if missing:
        index_errs.append(f"missing: {','.join(missing)}")
    if stale:
        index_errs.append(f"stale: {','.join(stale)}")
    status = "OK  " if not index_errs else "STRUCT-FAIL"
    print(f"  recipe {'INDEX':<38} {status}  {'; '.join(index_errs)}")
    for error in index_errs:
        structural.append(("recipes/INDEX", ValueError(error)))
    return structural


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-only", action="store_true",
                        help="check runtime imports/ops in a published target without research recipes")
    args = parser.parse_args(argv)
    print("=" * 72)
    print("enginetailor :: CPU smoke gate  (imports + op shapes, no GPU/weights)")
    print("=" * 72)
    print("\n[1/3] import every module")
    import_failures = _import_all()
    print("\n[2/3] op harness on CPU (tiny shapes)")
    struct_failures = _check_ops()
    if not args.runtime_only:
        print("\n[3/3] recipe schema (recipes/)")
        struct_failures += _check_recipes()
    print("\n" + "=" * 72)
    if import_failures or struct_failures:
        for name, e in import_failures:
            print(f"SMOKE FAIL — dead import {name}: {type(e).__name__}: {e}")
        for name, e in struct_failures:
            print(f"SMOKE FAIL — structural op break {name}: {type(e).__name__}: {e}")
        sys.exit(1)
    # A FILTER-FAIL from an op's tolerance is NOT a smoke failure (the op filter
    # is not an acceptance authority) — only dead imports and structural op
    # breaks (signature/shape drift) fail the gate.
    print("SMOKE PASS — everything imports and the op harness runs.")
    sys.exit(0)


if __name__ == "__main__":
    main()
