"""The qualified chip of this host: selects the Clef frontier, its protocol and its quality rule.

`engine.load` reads the chip from MLX (`mlx.core.device_info()["device_name"]`) and refuses a chip
without a qualified frontier. The protocol (`protocol_contract`) and the quality rule (`qualify`) read
the chip without importing MLX, from the CPU brand string, which names the same chip on Apple silicon;
any other host gets the M1 Pro protocol and rule, the default. `ENGINETAILOR_CLEF_FRONTIER=m1pro_mlp_frontier|m4_mlp_frontier`
selects the frontier, protocol and rule together, for tests and explicit use.
"""
from __future__ import annotations

import os
import subprocess

FRONTIERS = {"Apple M1 Pro": "m1pro_mlp_frontier", "Apple M4": "m4_mlp_frontier"}
KEYS = {"m1pro_mlp_frontier": "m1pro", "m4_mlp_frontier": "m4"}
DEFAULT_KEY = "m1pro"
OVERRIDE = "ENGINETAILOR_CLEF_FRONTIER"


def _override():
    value = os.environ.get(OVERRIDE) or None
    if value is not None and value not in KEYS:
        raise ValueError(f"{OVERRIDE} must be one of {sorted(KEYS)}, got {value!r}")
    return value


def frontier(device_name=None):
    """The frontier module for this chip; any chip without a qualified frontier raises."""
    selected = _override()
    if selected:
        return selected
    if device_name is None:
        import mlx.core as mx
        device_name = mx.device_info()["device_name"]
    if device_name not in FRONTIERS:
        raise ValueError(f"Clef has no qualified frontier for {device_name!r}; "
                         "the qualified chips are Apple M1 Pro (m1pro_mlp_frontier) and "
                         "Apple M4 (m4_mlp_frontier)")
    return FRONTIERS[device_name]


def key():
    """'m1pro' or 'm4': the protocol and quality rule of this host."""
    selected = _override()
    if selected:
        return KEYS[selected]
    try:
        brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True,
                                        stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return DEFAULT_KEY
    return KEYS[FRONTIERS[brand]] if brand in FRONTIERS else DEFAULT_KEY
