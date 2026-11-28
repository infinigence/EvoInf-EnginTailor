"""Covering test for the Phase-1 isolated-execution block harness.

Asserts, through the *real* activation mechanism (the ``scripts/aot_block_site``
``sitecustomize`` shim on ``PYTHONPATH`` + ``ENGINETAILOR_AOT_BLOCK``), that:

  * build-only scope blocks ``import ninja`` and shadows ``nvcc``/``ninja`` on
    PATH while leaving ``apache-tvm-ffi`` importable (so the CuTe-DSL SwiGLU
    prefill fusion is preserved);
  * full scope additionally blocks ``import tvm_ffi`` and makes the runtime-JIT
    loader (``sgl_jit_runtime.load_jit``) fail *loudly* instead of recompiling;
  * with ``ENGINETAILOR_SGL_JIT_AOT=1`` and the prebuilt sm_100 ``.so`` present,
    ``sgl_jit_aot.enabled()`` is True under both scopes — i.e. the four ops are
    served by the AOT ``torch.ops`` library, not the JIT toolchain.

Each scenario runs in a fresh child interpreter, exactly as the serve-proof boots
``enginetailor.serve_openai`` under the harness.

    python -m unittest tests.test_aot_block_env
"""

from __future__ import annotations

import json
import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_SITE = _REPO / "scripts" / "aot_block_site"

try:
    import torch  # noqa: E402

    _HAS_CUDA = torch.cuda.is_available()
except Exception:  # noqa: BLE001
    _HAS_CUDA = False

_HAS_TVM_FFI = importlib.util.find_spec("tvm_ffi") is not None

_AOT_SO = _REPO / "vendor" / "sgl_jit_aot" / "prebuilt" / "sm_100" / "libenginetailor_sgl_jit_aot.so"


def _run_under_harness(snippet: str, *, full: bool, aot_on: bool) -> dict:
    """Run *snippet* in a child interpreter with the block harness active.

    The snippet must print exactly one JSON object on its last stdout line.
    """
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(_SITE), str(_REPO), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env["ENGINETAILOR_AOT_BLOCK"] = "1"
    env["ENGINETAILOR_AOT_BLOCK_TVMFFI"] = "1" if full else "0"
    env["ENGINETAILOR_SGL_JIT_AOT"] = "1" if aot_on else "0"
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        cwd=str(_REPO),
        env=env,
        text=True,
        capture_output=True,
        timeout=600,
    )
    # The harness announces on stderr; the JSON payload is the last stdout line.
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        raise AssertionError(
            f"child produced no stdout.\nrc={proc.returncode}\nstderr:\n{proc.stderr}"
        )
    try:
        payload = json.loads(lines[-1])
    except json.JSONDecodeError as exc:  # pragma: no cover
        raise AssertionError(
            f"child last line not JSON: {lines[-1]!r}\nstderr:\n{proc.stderr}"
        ) from exc
    payload["_rc"] = proc.returncode
    payload["_stderr"] = proc.stderr
    return payload


_IMPORT_PROBE = r"""
import json, importlib, shutil, os
import aot_block_env
out = {"installed": aot_block_env.STATE.get("installed"),
       "scope": aot_block_env.STATE.get("scope")}
def blocked(mod):
    try:
        importlib.import_module(mod)
        return "importable"
    except aot_block_env.BlockedByHarness:
        return "blocked"
    except ImportError as e:
        return "import-error:%s" % type(e).__name__
out["ninja"] = blocked("ninja")
out["tvm_ffi"] = blocked("tvm_ffi")
out["nvcc_which"] = shutil.which("nvcc")
out["ninja_which"] = shutil.which("ninja")
out["path_head"] = os.environ.get("PATH","").split(os.pathsep)[0]
out["path_stub_dir"] = aot_block_env.STATE.get("path_stub_dir")
print(json.dumps(out))
"""

_LOAD_JIT_PROBE = r"""
import json
import aot_block_env
from enginetailor.backends import sgl_jit_runtime as rt
out = {}
try:
    rt.load_jit("bf16_t",
                cuda_files=["elementwise/fused_add_rmsnorm.cuh"],
                cuda_wrappers=[("fused_add_rmsnorm", "X")])
    out["load_jit"] = "returned"  # would mean JIT ran -> harness failed
except aot_block_env.BlockedByHarness:
    out["load_jit"] = "blocked-by-harness"
except ImportError as e:
    out["load_jit"] = "import-error:%s" % type(e).__name__
except Exception as e:
    out["load_jit"] = "other:%s:%s" % (type(e).__name__, str(e)[:80])
print(json.dumps(out))
"""

_ENABLED_PROBE = r"""
import json
import aot_block_env
from enginetailor.backends import sgl_jit_aot as aot
out = {"enabled": bool(aot.enabled()), "availability": aot.availability(),
       "block_scope": aot_block_env.STATE.get("scope")}
# tvm_ffi must be absent from the AOT loader's own imports.
import sys
out["tvm_ffi_in_modules"] = "tvm_ffi" in sys.modules
print(json.dumps(out))
"""


class BlockHarnessSelfCheck(unittest.TestCase):
    def test_module_self_check_passes(self):
        proc = subprocess.run(
            [sys.executable, str(_REPO / "scripts" / "aot_block_env.py"), "--self-check"],
            cwd=str(_REPO),
            text=True,
            capture_output=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("AOT-BLOCK-ENV SELF-CHECK PASS", proc.stdout)


class BlockHarnessImports(unittest.TestCase):
    @unittest.skipUnless(_HAS_TVM_FFI, "apache-tvm-ffi is optional")
    def test_build_only_blocks_ninja_keeps_tvmffi(self):
        r = _run_under_harness(_IMPORT_PROBE, full=False, aot_on=True)
        self.assertTrue(r["installed"])
        self.assertEqual(r["scope"], "build-only")
        self.assertEqual(r["ninja"], "blocked", r)
        # apache-tvm-ffi stays importable in build-only scope (SwiGLU preserved).
        self.assertEqual(r["tvm_ffi"], "importable", r)
        # nvcc/ninja resolve to the shadow stub dir at PATH head, not the real tool.
        self.assertEqual(r["path_head"], r["path_stub_dir"], r)
        self.assertTrue((r["nvcc_which"] or "").startswith(r["path_stub_dir"]), r)
        self.assertTrue((r["ninja_which"] or "").startswith(r["path_stub_dir"]), r)

    def test_full_blocks_tvm_ffi(self):
        r = _run_under_harness(_IMPORT_PROBE, full=True, aot_on=True)
        self.assertEqual(r["scope"], "full")
        self.assertEqual(r["ninja"], "blocked", r)
        self.assertEqual(r["tvm_ffi"], "blocked", r)

    def test_full_makes_load_jit_fail_loudly(self):
        # Under the full block, the runtime-JIT loader must raise (never recompile).
        r = _run_under_harness(_LOAD_JIT_PROBE, full=True, aot_on=True)
        self.assertEqual(r["load_jit"], "blocked-by-harness", r)


@unittest.skipUnless(_HAS_CUDA, "needs CUDA")
@unittest.skipUnless(_AOT_SO.is_file(), "prebuilt AOT .so absent")
class BlockHarnessAotEnabled(unittest.TestCase):
    def test_enabled_true_build_only(self):
        r = _run_under_harness(_ENABLED_PROBE, full=False, aot_on=True)
        self.assertTrue(r["enabled"], r)
        self.assertTrue(r["availability"]["loaded"], r)

    def test_enabled_true_full_scope(self):
        # AOT stays enabled even with tvm_ffi blocked: the AOT loader imports only
        # torch, so the four ops are served without any JIT toolchain.
        r = _run_under_harness(_ENABLED_PROBE, full=True, aot_on=True)
        self.assertTrue(r["enabled"], r)
        self.assertTrue(r["availability"]["loaded"], r)


if __name__ == "__main__":
    unittest.main()
