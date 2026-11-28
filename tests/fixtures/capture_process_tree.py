"""Owned, self-bounded CPU fixture for captured subprocess cancellation."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root = Path(sys.argv[2])
mode = sys.argv[1]
(root / (mode + ".pid")).write_text(str(os.getpid()))
if mode == "leaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    print("retained-partial-中文", end="", flush=True)
    time.sleep(20)
elif mode == "leader":
    subprocess.Popen([sys.executable, __file__, "leaf", str(root)])
    while not (root / "leaf.pid").exists():
        time.sleep(.01)
    print("GATE PASS", flush=True)
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from orchestrate.acceptance_runner import _run_captured
    child_mode = "inner" if mode == "outer" else ("leader" if mode == "leader_wrapper" else "leaf")
    code, _ = _run_captured([sys.executable, __file__, child_mode, str(root)],
        cwd=root, environment=os.environ, timeout_seconds=.1 if mode == "timeout" else 30)
    raise SystemExit(code)
