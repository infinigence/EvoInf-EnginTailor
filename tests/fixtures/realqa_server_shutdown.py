"""CPU stand-in at the real serve() seam; never imports an MLX runtime."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

root, folder, phase = sys.argv[1:]
sys.path.insert(0, root)
from enginetailor.models.mlx import bench_realqa as bench, snapshot

folder = Path(folder)


def event(name):
    with (folder / "events.jsonl").open("a") as out:
        out.write(json.dumps({"phase": name, "time": time.monotonic()}) + "\n")


def close():
    event("runner_close_start")
    if phase in {"runner", "descendant", "hang"}:
        time.sleep(30 if phase == "hang" else .45)
    event("runner_close_done")


validation_calls = 0


def clean_commit(*unused):
    global validation_calls
    validation_calls += 1
    if validation_calls == 2:
        event("validation_start")
        if phase == "validation":
            time.sleep(.45)
        event("validation_done")
        if phase == "source_changed":
            return "changed"
    return "same"


def interpreter_exit():
    event("interpreter_exit_start")
    if phase == "interpreter":
        time.sleep(.45)
    event("interpreter_exit_done")


atexit.register(interpreter_exit)
runner = SimpleNamespace(variant="fusion", weight_dtypes={"bfloat16": 310}, model=object(),
    mx=SimpleNamespace(device_info=lambda: {"device_name": "Apple M4", "memory_size": bench.LIMIT}),
    memory_stats=lambda: {"peak_bytes": 1024}, reset_peak_memory=lambda: None, close=close)
bench.clean_commit = clean_commit
bench.runtime_bindings = lambda *_: {}
bench.snapshot_identity = lambda *_: {}
bench.runtime_module = lambda *_: SimpleNamespace(MlxRunner=lambda *a, **k: runner,
    mlx_parameter_dtype_summary=lambda *_: {"bfloat16": 310})
snapshot.resolve_snapshot = lambda *_: object()
snapshot.load_tokenizer = lambda *_: object()
bench.trusted_inputs = lambda *_: {"eos_token_ids": [2], "cases": []}
bench.environment_manifest = lambda *a, **k: {"packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}}
event("start")
if phase == "descendant":
    subprocess.Popen([sys.executable, "-c", "import os,signal,sys,time; "
        "from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)",
        str(folder / "descendant.pid")], close_fds=False)
    while not (folder / "descendant.pid").exists():
        time.sleep(.01)
(folder / "child.json").write_text(json.dumps({"pid": os.getpid(),
    "deadline": os.environ["ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC"]}))
bench.serve(SimpleNamespace(runtime_worktree=folder, expected_commit="same", snapshot=folder,
    port_file=folder / "port"))
event("serve_returned")
if phase == "nonzero":
    raise SystemExit(7)
