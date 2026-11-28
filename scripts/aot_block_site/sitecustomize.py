"""Startup shim that activates the AOT block harness in a fresh interpreter.

Put this directory (``scripts/aot_block_site``) on ``PYTHONPATH`` and set
``ENGINETAILOR_AOT_BLOCK=1`` to make ``python`` install the Phase-1 isolated-execution
block harness (``scripts/aot_block_env.install``) at interpreter startup — before
anything imports the runtime-JIT toolchain. This is how the serve-proof boots
``enginetailor.serve_openai`` / ``enginetailor.models.qwen3.gate`` under the block: the child inherits
``PYTHONPATH`` + ``ENGINETAILOR_AOT_BLOCK`` and blocks itself.

Set ``ENGINETAILOR_AOT_BLOCK_TVMFFI=1`` as well for the *full* scope (also block
``import tvm_ffi``). Inert unless ``ENGINETAILOR_AOT_BLOCK`` is truthy, so keeping this
dir on ``PYTHONPATH`` is harmless for un-blocked runs.

Python imports the FIRST ``sitecustomize`` found on ``sys.path``. No other
``sitecustomize`` exists in this env (verified); if one is later added elsewhere,
put its dir *after* this one so this shim wins, or fold its logic in here.
"""

from __future__ import annotations

import os
import pathlib
import sys

_TRUTHY = ("1", "true", "yes", "on")

if os.environ.get("ENGINETAILOR_AOT_BLOCK", "0").lower() in _TRUTHY:
    # Ensure scripts/ (which holds aot_block_env.py) is importable.
    _scripts_dir = str(pathlib.Path(__file__).resolve().parents[1])
    if _scripts_dir not in sys.path:
        sys.path.insert(0, _scripts_dir)
    try:
        import aot_block_env

        aot_block_env.install(announce=True)
    except Exception as exc:  # noqa: BLE001 — never let the shim break startup silently
        sys.stderr.write(
            f"[aot-block-site] FAILED to install block harness: "
            f"{type(exc).__name__}: {exc}\n"
        )
        raise
