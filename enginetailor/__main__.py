"""Dispatch python -m enginetailor commands."""
from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMANDS = {
    "run": "enginetailor.run",
    "smoke": "enginetailor.smoke",
    "substrate": "enginetailor.substrate",
    "bringup": "enginetailor.bringup",
    "experiment": "orchestrate.local_experiment",
    "campaign": "orchestrate.campaign.cli",
    "reproduce": "orchestrate.reproduce_campaign",
    "export": "orchestrate.export_engine",
    "serve": "enginetailor.serve_openai",
    "headroom": "enginetailor.headroom.cli",
}


def _included(command: str) -> bool:
    return ROOT.joinpath(*COMMANDS[command].split(".")).with_suffix(".py").is_file()


def main():
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        available = [command for command in COMMANDS if _included(command)]
        print("EngineTailor\nusage: python -m enginetailor <command> [arguments]\n"
              f"commands: {', '.join(available)}\n")
        if "run" in available:
            print('run "PROMPT" answers a prompt on this machine (Apple silicon MLX or CUDA)')
        if "headroom" in available:
            print("headroom report|compare|capture|export|workmodel analyses a Metal System Trace")
        print("substrate runs the Llama CPU example without downloading weights\n"
              "bringup scaffold|calibrate-aa bootstraps a model and measures noise\n"
              "campaign init ... creates a campaign; campaign start <name> runs it\n"
              "See README.md for setup and target requirements.")
        return 0
    command, rest = args[0], args[1:]
    if command not in COMMANDS:
        raise SystemExit(f"unknown EngineTailor command: {command}")
    if not _included(command):
        raise SystemExit(
            f"'{command}' is not included here. Use the full EngineTailor checkout (main)."
        )
    if command == "campaign" and rest[:1] == ["start"]:
        usage = ("usage: python -m enginetailor campaign start <name>\n"
                 "Starts the manager/supervisor loop for a campaign created with\n"
                 "`python -m enginetailor campaign init`. See README.md.")
        if rest[1:] in (["-h"], ["--help"]):
            print(usage)
            return 0
        if len(rest) != 2:
            raise SystemExit(usage)
        return subprocess.call(["bash", str(ROOT / "orchestrate/campaign/loop_start.sh"),
                                rest[1]], cwd=ROOT)
    module = COMMANDS[command]
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
