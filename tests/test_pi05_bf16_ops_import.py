"""Focused portability coverage for the optional Pi05 Triton backend."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap


def test_import_without_triton_disables_custom_ops() -> None:
    """A missing Triton install must leave the Pi05 custom-op lane unavailable."""
    script = textwrap.dedent(
        """
        import importlib.abc
        import sys

        class BlockTriton(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "triton" or fullname.startswith("triton."):
                    raise ModuleNotFoundError(
                        "simulated missing Triton", name=fullname
                    )
                return None

        sys.meta_path.insert(0, BlockTriton())

        from enginetailor.backends import pi05_bf16_ops

        assert pi05_bf16_ops._HAVE_TRITON is False
        assert pi05_bf16_ops.custom_ops_mode() == "down"
        assert pi05_bf16_ops.custom_ops_enabled() is False
        with pi05_bf16_ops.maybe_custom_ops(object()):
            pass
        """
    )
    env = os.environ.copy()
    env.pop("ENGINETAILOR_PI05_CUSTOM_OPS", None)
    subprocess.run([sys.executable, "-c", script], check=True, env=env)
