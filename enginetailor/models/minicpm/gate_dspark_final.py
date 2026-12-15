"""Final DSpark authority: actual untapped OFF plus unchanged tapped T1/block.

The historical joint gate's off_teacher_forced field is tapped T1. Its bytes
and labels remain unchanged; this authority adds an explicit untapped Engine
on the same frozen DSpark experiment corpus and unchanged bilingual scorer.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
from pathlib import Path
import sys

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm import gate_dspark as joint
from enginetailor.models.minicpm.contract import SUITE_PATH, sha256_file, validate_corpus
from enginetailor.models.minicpm.dspark_contract import REFERENCE_PATH, REFERENCE_SHA256
from enginetailor.models.minicpm.gate import collect_teacher_forced, score


class ComponentOutput:
    """Stream raw component output; buffer at most an incomplete verdict prefix."""
    markers = ("GATE PASS", "GATE FAIL", "CONTROL PASS", "CONTROL FAIL")
    def __init__(self, destination):
        self.destination = destination
        self.at_start = True
        self.pending = ""

    def write(self, value):
        for part in value.splitlines(keepends=True):
            if self.at_start:
                probe = self.pending + part
                if any(marker.startswith(probe) for marker in self.markers):
                    self.pending = probe
                    continue
                if any(probe.startswith(marker) and probe[len(marker):len(marker) + 1]
                       in {" ", ":", "\n", "\r", "\t"} for marker in self.markers):
                    self.destination.write("TAPPED_COMPONENT ")
                self.destination.write(probe)
                self.pending = ""
                self.at_start = probe.endswith("\n")
            else:
                self.destination.write(part)
                self.at_start = part.endswith("\n")
        self.destination.flush()
        return len(value)

    def flush(self):
        self.destination.flush()

    def finish(self):
        if self.pending:
            if self.pending in self.markers:
                self.destination.write("TAPPED_COMPONENT ")
            self.destination.write(self.pending)
            self.pending = ""
        self.destination.flush()


def run_untapped(snapshot, *, runtime_worktree=CONTROL_ROOT, corrupt=False,
                 reference_path=REFERENCE_PATH, suite_path=SUITE_PATH, emit=True):
    corpus = validate_corpus(reference_path, suite_path, snapshot,
                             expected_sha256=REFERENCE_SHA256)
    source = joint.clean_commit(Path(runtime_worktree))
    runtime, _ = joint.runtime_modules(runtime_worktree)
    engine = runtime.Engine(snapshot, variant="candidate", capture_hidden_taps=False)
    try:
        if (engine.variant != "candidate" or engine.capture_hidden_taps is not False
                or engine.weight_dtypes != {"bfloat16"}):
            raise ValueError("OFF authority requires actual untapped BF16 candidate Engine")
        predictions, timings = collect_teacher_forced(engine, corpus["cases"], corrupt=corrupt)
        measured = score(corpus["cases"], predictions)
        negative = score(corpus["cases"], {
            c["id"]: [(t + 1) % 130560 for t in c["token_ids"]] for c in corpus["cases"]})
        peak = engine.mx.get_peak_memory()
        if type(peak) is not int or not 0 <= peak <= 17179869184:
            raise ValueError("untapped OFF peak allocation exceeds the16GiB contract")
    finally:
        engine.close()
    if joint.clean_commit(Path(runtime_worktree)) != source:
        raise ValueError("candidate source changed during untapped OFF verification")
    ok = not measured["passed"] if corrupt else measured["passed"]
    ok = ok and not negative["passed"]
    result = {"schema_version": 1, "source_commit": source,
              "trusted_gate_sha256": sha256_file(__file__),
              "reference_sha256": REFERENCE_SHA256, "suite_sha256": corpus["suite_sha256"],
              "snapshot_manifest_sha256": corpus["snapshot"]["manifest_sha256"],
              "execution": "Engine(candidate,capture_hidden_taps=False)",
              "capture_hidden_taps": False, "untapped_teacher_forced": measured,
              "predictions": predictions, "negative_control_rejected": not negative["passed"],
              "corrupt": corrupt, "passed": measured["passed"] and not negative["passed"],
              "control_passed": bool(corrupt and ok), "peak_memory_bytes": peak,
              "memory_scope": "MLX process allocator peak, not whole-system footprint",
              "timings": timings,
              "timing_samples_ms_per_token": [t["ms_per_token"] for t in timings],
              "timing_scope": "teacher-forced correctness diagnostic, not speed admission"}
    if emit:
        print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
        print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def run(snapshot, draft_snapshot, *, runtime_worktree=CONTROL_ROOT, corrupt=False,
        reference_path=REFERENCE_PATH, suite_path=SUITE_PATH):
    # Sequential lifetimes: the OFF model is closed before the genuine draft
    # and tapped target load. No competing residency or new stopping policy.
    untapped, off_code = run_untapped(snapshot, runtime_worktree=runtime_worktree,
        corrupt=corrupt, reference_path=reference_path, suite_path=suite_path, emit=False)
    print("UNTAPPED_MEASUREMENT_JSON " + json.dumps(untapped, sort_keys=True), flush=True)
    streamed = ComponentOutput(sys.stdout)
    try:
        with contextlib.redirect_stdout(streamed):
            tapped, tapped_code = joint.run(snapshot, draft_snapshot,
                runtime_worktree=runtime_worktree, corrupt=corrupt,
                reference_path=reference_path, suite_path=suite_path)
    finally:
        # Ordinary component bytes were already forwarded/flushed, even when a
        # process deadline kills this run. Only a <=12-character unfinished
        # verdict prefix can remain buffered; preserve it on ordinary failure.
        streamed.finish()
    if (tapped["source_commit"] != untapped["source_commit"]
            or tapped["reference_sha256"] != untapped["reference_sha256"]
            or tapped["suite_sha256"] != untapped["suite_sha256"]
            or joint.clean_commit(Path(runtime_worktree)) != untapped["source_commit"]):
        raise ValueError("untapped/tapped authorities do not bind the same source and corpus")
    ok = off_code == 0 and tapped_code == 0
    result = {"schema_version": 1, "source_commit": untapped["source_commit"],
              "trusted_gate_sha256": sha256_file(__file__),
              "reference_sha256": untapped["reference_sha256"],
              "suite_sha256": untapped["suite_sha256"],
              "untapped_off": untapped, "historical_joint": tapped,
              "historical_off_teacher_forced_scope": "tapped T1; not untapped OFF",
              "untapped_teacher_forced": untapped["untapped_teacher_forced"],
              "tapped_t1_teacher_forced": tapped["off_teacher_forced"],
              "block_teacher_forced": tapped["block_teacher_forced"],
              "passed": bool(not corrupt and ok), "control_passed": bool(corrupt and ok),
              "corrupt": corrupt, "speed_admission": False}
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    print(("CONTROL" if corrupt else "GATE") + (" PASS" if ok else " FAIL"), flush=True)
    return result, 0 if ok else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-worktree", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    parser.add_argument("--draft-snapshot", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR"))
    parser.add_argument("--negative-control", action="store_true")
    args = parser.parse_args()
    if not args.snapshot or not args.draft_snapshot:
        parser.error("target and official BF16 draft snapshots are required")
    _, code = run(args.snapshot, args.draft_snapshot, runtime_worktree=args.runtime_worktree,
                  corrupt=args.negative_control)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
