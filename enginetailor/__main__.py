"""Public CLI; delegates to the single existing implementation."""
from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if not args or args[0] in {"-h", "--help"}:
        print("EngineTailor\nusage: python -m enginetailor <command> [arguments]\n"
              "commands: run, smoke, substrate, bringup, experiment, campaign, reproduce, export, serve, headroom\n"
              "bringup scaffold|calibrate-aa bootstraps a new model lane and A/A noise floor\n"
              "headroom report|compare|capture|export|workmodel analyses a Metal System Trace\n"
              "run \"PROMPT\" answers a prompt on this machine (Apple silicon MLX or CUDA)\n"
              "campaign init ... creates a campaign; campaign start <name> runs it\n"
              "Optimize your own target: see README.md, 'Optimize your own target'\n"
              "Model entries: python -m enginetailor.models.<family>.<entry>")
        return 0
    command, rest = args[0], args[1:]
    modules = {"run": "enginetailor.run", "smoke": "enginetailor.smoke", "substrate": "enginetailor.substrate",
               "bringup": "enginetailor.bringup",
               "experiment": "orchestrate.local_experiment",
               "campaign": "orchestrate.campaign.cli",
               "reproduce": "orchestrate.reproduce_campaign",
               "export": "orchestrate.export_engine", "serve": "enginetailor.serve_openai",
               "headroom": "enginetailor.headroom.cli"}
    if command not in modules:
        raise SystemExit(f"unknown EngineTailor command: {command}")
    if command == "campaign" and rest[:1] == ["start"]:
        usage = ("usage: python -m enginetailor campaign start <name>\n"
                 "Starts the manager/supervisor loop for a campaign created with\n"
                 "`python -m enginetailor campaign init`. See README.md.")
        if rest[1:] in (["-h"], ["--help"]):
            print(usage)
            return 0
        if len(rest) != 2:
            raise SystemExit(usage)
        root = Path(__file__).resolve().parents[1]
        return subprocess.call(["bash", str(root / "orchestrate/campaign/loop_start.sh"),
                                rest[1]], cwd=root)
    module = modules[command]
    sys.argv = [module, *rest]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
