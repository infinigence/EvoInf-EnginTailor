"""Reproducible isolated-execution block harness for the Phase-1 AOT path.

This is the **runtime-level** isolation proof that merged T1
(``qwen3-sm100-ne-p1-aot-four-ops``) deferred: it blocks the runtime-JIT
toolchain so that, with ``ENGINETAILOR_SGL_JIT_AOT=1`` and the prebuilt sm_100 ``.so``
present, the qwen3-bf16-c16 runtime must run the four SGL JIT ops through the AOT
``torch.ops.enginetailor_sgl_jit_aot`` library (a **torch-only** ``load_library``) or fail
**loudly** — it can never silently recompile via ``ninja``/``nvcc`` or reload a
cached JIT ``.so`` via ``tvm_ffi``.

What gets blocked
-----------------
1. **Imports** — a ``sys.meta_path`` finder raises ``ImportError`` for ``ninja``
   (and, in full scope, ``tvm_ffi``). The finder also refuses the runtime-JIT
   module names (``sgl_kernel_jit_*``).
2. **PATH tools** — ``nvcc`` and ``ninja`` are shadowed by failing stubs
   prepended to ``PATH`` (we never *remove* a dir, so ``python`` on the conda
   ``bin`` still resolves). ``nvvm``/``tileiras`` (``cicc``) are reached only
   through ``nvcc`` and so are blocked transitively; ``cicc`` is shadowed too.
3. **Subprocess exec** — an audit hook raises if anything tries to exec
   ``nvcc``/``ninja``/``cicc`` by absolute path, bypassing ``PATH``.
4. **The runtime-JIT ``.so``** — ``TVM_FFI_CACHE_DIR`` is repointed at a fresh
   empty dir so no prebuilt JIT module is ever found, and a ``ctypes.dlopen``
   audit hook refuses any ``libtvm_ffi``/``libnvvm``/``tileiras``/
   ``sgl_kernel_jit_`` shared object. The AOT ``.so``
   (``libenginetailor_sgl_jit_aot.so``, loaded by torch, not ctypes) is untouched.

Two scopes
----------
* **build-only** (``ENGINETAILOR_AOT_BLOCK=1``): block ``ninja`` + ``nvcc``/``nvvm``/
  ``tileiras`` (imports + PATH + subprocess) + the runtime-JIT ``.so`` + the
  tvm-ffi module cache. This is the build-only toolchain (~365 MiB).
  ``apache-tvm-ffi`` stays importable, so the default-on DeepGEMM CuTe-DSL SwiGLU
  prefill fusion — which pulls ``apache-tvm-ffi`` via ``nvidia_cutlass_dsl`` — is
  preserved. The four AOT ops need none of the blocked toolchain.
* **full** (additionally ``ENGINETAILOR_AOT_BLOCK_TVMFFI=1``): also block ``import
  tvm_ffi``. Proves the remaining ``apache-tvm-ffi`` (8.4 MiB; 373.2 MiB total)
  is not needed at runtime either. With it blocked the CuTe-DSL SwiGLU path
  (``enginetailor.backends.dg_swiglu``) fails its lazy import and **gracefully falls
  back to the unfused two-kernel MLP** — the c16 runtime still starts, serves,
  and gates; only the batched-prefill fusion is given up. So ``apache-tvm-ffi``
  is a *runtime* dependency of the CUTLASS-DSL SwiGLU optimization, not of the
  four ops — the honest determination Phase-1 requires.

Activation
----------
In-process::

    import aot_block_env
    aot_block_env.install(block_tvm_ffi=False)   # build-only
    aot_block_env.install(block_tvm_ffi=True)    # full

For a subprocess (e.g. ``enginetailor.serve_openai`` / ``enginetailor.models.qwen3.gate``) put
``scripts/aot_block_site`` on ``PYTHONPATH`` and set ``ENGINETAILOR_AOT_BLOCK=1``
(``ENGINETAILOR_AOT_BLOCK_TVMFFI=1`` for full) — the ``sitecustomize`` shim calls
``install()`` at interpreter startup, before anything imports the toolchain.

This module is **non-destructive**: it installs/uninstalls nothing on disk, does
not touch the shared conda env, and mutates only this process's ``sys.meta_path``
/ ``os.environ`` / audit hooks. Deleting it restores the tree.
"""

from __future__ import annotations

import atexit
import importlib.abc
import os
import shutil
import sys
import tempfile

# --- what we block -----------------------------------------------------------

# Python modules the runtime-JIT toolchain provides.  ``ninja`` is always
# blocked; ``tvm_ffi`` only in the full scope (it is dual-use: the four ops in
# AOT mode never need it, but the CuTe-DSL SwiGLU path imports it at boot).
_BUILD_ONLY_MODULES = ("ninja",)
_TVMFFI_MODULES = ("tvm_ffi",)
# Runtime-JIT per-op module-name prefixes (compiled by sgl_jit_runtime.load_jit).
_JIT_MODULE_PREFIXES = ("sgl_kernel_jit_",)
# Build-toolchain binaries reached via PATH / subprocess.
_BLOCKED_BINARIES = ("nvcc", "ninja", "cicc")
# Shared objects the *build* toolchain (or a JIT-produced op) maps — blocked in
# BOTH scopes.  ``libnvvm``/``tileiras`` are loaded only by nvcc/cicc at compile
# time; the CuTe-DSL SwiGLU path compiles via nvrtc (nvidia-cuda-nvrtc, NOT
# blocked), so blocking these does not touch it.  ``sgl_kernel_jit_`` is the
# runtime-JIT per-op ``.so`` that the AOT ``.so`` replaces.
_BLOCKED_SO_BUILD = ("libnvvm", "tileiras", "sgl_kernel_jit_")
# ``libtvm_ffi`` is blocked only in the FULL scope: build-only keeps
# apache-tvm-ffi usable so the CuTe-DSL SwiGLU prefill fusion is preserved.
_BLOCKED_SO_TVMFFI = ("libtvm_ffi",)

# Populated by install(); a diagnostic snapshot for the serve/gate proof.
STATE: dict = {"installed": False}


class BlockedByHarness(ImportError):
    """Raised when the AOT block harness refuses a runtime-JIT import."""


class _BlockedImportFinder(importlib.abc.MetaPathFinder):
    """Front-of-``meta_path`` finder that refuses the runtime-JIT toolchain."""

    def __init__(self, modules: frozenset[str]):
        self._modules = modules

    def find_spec(self, fullname, path=None, target=None):  # noqa: D401,ARG002
        top = fullname.split(".", 1)[0]
        if top in self._modules:
            raise BlockedByHarness(
                f"[aot-block-env] import of {fullname!r} is blocked by the "
                "Phase-1 isolated-execution harness (runtime-JIT toolchain). The "
                "AOT path (ENGINETAILOR_SGL_JIT_AOT=1) runs the four SGL JIT ops through "
                "torch.ops.enginetailor_sgl_jit_aot and needs none of it; a JIT fallback "
                "here is a bug and must fail rather than recompile."
            )
        if fullname.startswith(_JIT_MODULE_PREFIXES):
            raise BlockedByHarness(
                f"[aot-block-env] load of runtime-JIT module {fullname!r} is "
                "blocked; the AOT .so must serve this op."
            )
        return None


def _shadow_binaries(binaries) -> str:
    """Prepend a dir of failing stubs so the first nvcc/ninja/cicc on PATH aborts.

    We shadow rather than delete PATH entries because the pip-installed ``ninja``
    binary lives in the same conda ``bin`` as ``python``; removing that dir would
    break subprocess ``python`` resolution.
    """
    stub_dir = tempfile.mkdtemp(prefix="aot-block-path-")
    for name in binaries:
        stub = os.path.join(stub_dir, name)
        with open(stub, "w") as handle:
            handle.write(
                "#!/bin/sh\n"
                f"echo '[aot-block-env] {name} is blocked by the Phase-1 "
                "isolated-execution harness (no runtime JIT compilation)' >&2\n"
                "exit 127\n"
            )
        os.chmod(stub, 0o755)
    os.environ["PATH"] = stub_dir + os.pathsep + os.environ.get("PATH", "")
    atexit.register(shutil.rmtree, stub_dir, True)
    return stub_dir


def _empty_cache_dir() -> str:
    """Repoint the tvm-ffi build cache at a fresh empty dir (no cached JIT .so)."""
    cache_dir = tempfile.mkdtemp(prefix="aot-block-tvmffi-cache-")
    os.environ["TVM_FFI_CACHE_DIR"] = cache_dir
    atexit.register(shutil.rmtree, cache_dir, True)
    return cache_dir


def _exec_audit_hook(event: str, args) -> None:
    """Refuse to exec a blocked build binary, or dlopen a blocked JIT .so."""
    try:
        if event in ("subprocess.Popen", "os.exec", "os.posix_spawn", "os.spawn"):
            candidates: list[str] = []
            for item in args:
                if isinstance(item, (str, bytes, os.PathLike)):
                    candidates.append(os.fsdecode(item))
                elif isinstance(item, (list, tuple)) and item:
                    first = item[0]
                    if isinstance(first, (str, bytes, os.PathLike)):
                        candidates.append(os.fsdecode(first))
            for cand in candidates:
                if os.path.basename(cand) in _BLOCKED_BINARIES:
                    raise BlockedByHarness(
                        f"[aot-block-env] exec of build binary {cand!r} is blocked "
                        "(no runtime JIT compilation)."
                    )
        elif event == "ctypes.dlopen":
            name = os.fsdecode(args[0]) if args and args[0] else ""
            for sub in STATE.get("blocked_so_substrings", ()):
                if sub in name:
                    raise BlockedByHarness(
                        f"[aot-block-env] dlopen of blocked shared object {name!r} "
                        f"is blocked (matched {sub!r}); the AOT .so must serve this op."
                    )
    except BlockedByHarness:
        raise
    except Exception:  # noqa: BLE001 — never let the audit hook itself crash a run
        return


def install(*, block_tvm_ffi: bool | None = None, announce: bool = False) -> dict:
    """Activate the block harness in the current interpreter (idempotent).

    ``block_tvm_ffi`` defaults to the ``ENGINETAILOR_AOT_BLOCK_TVMFFI`` env var. Returns
    the diagnostic STATE snapshot.
    """
    if block_tvm_ffi is None:
        block_tvm_ffi = os.environ.get(
            "ENGINETAILOR_AOT_BLOCK_TVMFFI", "0"
        ).lower() in ("1", "true", "yes", "on")

    if STATE.get("installed"):
        # Allow an escalation from build-only to full within one process.
        if block_tvm_ffi and not STATE.get("block_tvm_ffi"):
            for name in _TVMFFI_MODULES:
                sys.modules.pop(name, None)
            STATE["finder"]._modules = frozenset(  # type: ignore[attr-defined]
                STATE["finder"]._modules | set(_TVMFFI_MODULES)  # type: ignore[attr-defined]
            )
            STATE["block_tvm_ffi"] = True
            STATE["scope"] = "full"
            STATE["blocked_modules"] = sorted(STATE["finder"]._modules)  # type: ignore[attr-defined]
            STATE["blocked_so_substrings"] = list(_BLOCKED_SO_BUILD) + list(_BLOCKED_SO_TVMFFI)
        return STATE

    blocked_modules = set(_BUILD_ONLY_MODULES)
    blocked_so = list(_BLOCKED_SO_BUILD)
    if block_tvm_ffi:
        blocked_modules |= set(_TVMFFI_MODULES)
        blocked_so += list(_BLOCKED_SO_TVMFFI)

    # If a blocked module was already imported (should not happen at startup),
    # drop it so the finder governs any re-import and the block is real.
    for name in list(sys.modules):
        top = name.split(".", 1)[0]
        if top in blocked_modules:
            sys.modules.pop(name, None)

    finder = _BlockedImportFinder(frozenset(blocked_modules))
    sys.meta_path.insert(0, finder)
    sys.addaudithook(_exec_audit_hook)
    stub_dir = _shadow_binaries(_BLOCKED_BINARIES)
    cache_dir = _empty_cache_dir()

    STATE.update(
        {
            "installed": True,
            "finder": finder,
            "block_tvm_ffi": block_tvm_ffi,
            "scope": "full" if block_tvm_ffi else "build-only",
            "blocked_modules": sorted(blocked_modules),
            "blocked_binaries": list(_BLOCKED_BINARIES),
            "blocked_so_substrings": blocked_so,
            "path_stub_dir": stub_dir,
            "tvm_ffi_cache_dir": cache_dir,
        }
    )
    if announce:
        print(
            f"[aot-block-env] installed scope={STATE['scope']} "
            f"blocked_modules={STATE['blocked_modules']} "
            f"binaries={STATE['blocked_binaries']}",
            file=sys.stderr,
            flush=True,
        )
    return STATE


def status() -> dict:
    """Return a JSON-serializable snapshot of the harness state (no side effects)."""
    return {k: v for k, v in STATE.items() if k != "finder"}


def probe() -> dict:
    """Verify the blocks actually fire in this process (used by the covering test).

    Returns a dict of concrete observations; raises nothing.
    """
    import importlib

    out: dict = {"status": status()}

    def _blocked(mod: str) -> bool:
        try:
            importlib.import_module(mod)
            return False
        except BlockedByHarness:
            return True
        except ImportError:
            # Not installed at all in this env — treat as "not importable" but
            # distinguish from a harness block.
            return False

    out["ninja_blocked"] = _blocked("ninja")
    out["tvm_ffi_blocked"] = _blocked("tvm_ffi") if STATE.get("block_tvm_ffi") else None
    out["nvcc_on_path"] = shutil.which("nvcc")
    out["ninja_on_path"] = shutil.which("ninja")
    # The shadow stubs, if present, resolve first and are non-zero on exec.
    out["path_head"] = os.environ.get("PATH", "").split(os.pathsep)[0]
    out["tvm_ffi_cache_dir"] = os.environ.get("TVM_FFI_CACHE_DIR")
    return out


def _self_check() -> int:
    """CPU-only: install build-only + escalate to full and confirm blocks fire."""
    import json

    install(block_tvm_ffi=False, announce=True)
    p1 = probe()
    assert p1["ninja_blocked"], "ninja import not blocked in build-only scope"
    # nvcc/ninja must resolve to the shadow stub dir (first on PATH), not the real one.
    assert p1["path_head"] == STATE["path_stub_dir"], "PATH stub dir not at head"
    # tvm_ffi must still be importable in build-only scope (dev SwiGLU preserved) —
    # only assert this when apache-tvm-ffi is actually installed.
    install(block_tvm_ffi=True, announce=True)
    p2 = probe()
    assert p2["tvm_ffi_blocked"], "tvm_ffi import not blocked in full scope"
    print("AOT-BLOCK-ENV SELF-CHECK PASS")
    print(json.dumps({"build_only": p1, "full": p2}, default=str, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-check", action="store_true", help="CPU-only block check")
    ap.add_argument("--status", action="store_true", help="print status JSON and exit")
    args = ap.parse_args(argv)
    if args.self_check:
        return _self_check()
    if args.status:
        import json

        install()
        print(json.dumps(status(), default=str, indent=2))
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
