"""CPU fixtures for public source authority, selected generation and raw proof."""
from __future__ import annotations

import copy
import contextlib
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from orchestrate import target_m4_realqa as public

ROOT = Path(__file__).resolve().parents[1]


def spec():
    return {"schema_version": 3, "precision": "bf16", "selected_variant": "fusion",
        "model_revision": public.REVISION, "source_commit": "a" * 40,
        "delivery_source_commit": "b" * 40,
        "scope": {"batch": 1, "concurrency": 1, "max_context": 2048, "max_new_tokens": 160,
            "suite_path": public.SUITE, "suite_sha256": public.SUITE_SHA256,
            "primary_metric": public.METRIC, "normal_eos": True, "greedy_nonthinking": True,
            "fresh_kv": True, "client_timing": True},
        "delivery": {"schema_version": 1, "generation": copy.deepcopy(public.GENERATION),
            "qualification_review": {"schema": "enginetailor.public_realqa_review.v1",
                "selected_api": "Session.prefill_top1/decode_top1", "suite_sha256": public.SUITE_SHA256,
                "inputs_sha256": "f"*64, "protocol_sha256": public.canonical_hash(public.PROTOCOL)},
            "checkpoint": {"repo_id": public.MODEL, "manifest_sha256": "c" * 64},
            "hardware": {"device_name": "Apple M4", "memory_bytes": public.LIMIT},
            "requirements": "environments/requirements-mac.lock", "python": "3.14",
            "resource": {"kind": "lock", "lock": "~/.cache/enginetailor/metal-measure.lock"}}}


def proof_fixture():
    data = public.suite(ROOT)
    inputs = {"generation": public.GENERATION, "eos_token_ids": [2],
              "cases": [{"id": c["id"], "prompt_token_ids": [50+i]} for i, c in enumerate(data["cases"])]}
    environment = {"python": "3.14.0", "platform": "Darwin-fixture",
        "hardware": {"device_name": "Apple M4", "memory_bytes": public.LIMIT},
        "metal_device": {"device_name": "Apple M4", "memory_size": public.LIMIT},
        "packages": {"mlx": "0.31.2", "mlx-lm": "0.31.3"}}
    binding = {"source_commit": "a"*40, "delivery_source_commit": "b"*40,
        "manifest_sha256": "c"*64, "inventory_sha256": "d"*64, "snapshot_sha256": "e"*64,
        "selected_variant": "fusion", "suite_sha256": public.SUITE_SHA256,
        "inputs": inputs, "inputs_sha256": public.canonical_hash(inputs),
        "protocol": public.PROTOCOL, "protocol_sha256": public.canonical_hash(public.PROTOCOL),
        "generation": public.GENERATION, "environment": environment,
        "environment_sha256": public.canonical_hash(environment)}
    def arm(index):
        rows, native = [], []
        for warmup in (True, False):
            for case, meta in zip(inputs["cases"], data["cases"]):
                rows.append({**case, "category": meta["category"], "language": meta["language"],
                    "warmup": warmup, "token_ids": [10, 20, 2], "visible_token_ids": [10, 20],
                    "text": "answer", "raw_text": "answer<EOS>", "finish_reason": "eos",
                    "wire_finish_reason": "stop", "e2e_ms": 5.0+index/100,
                    "ttft_ms": 1.0, "tpot_ms": 2.0, "token_arrivals_ms": [1.0, 3.0, 4.0],
                    "cached_tokens": 0, "done_received": True})
        for case, meta in zip(inputs["cases"], data["cases"]):
            native.append({**case, "category": meta["category"], "language": meta["language"],
                "token_ids": [10, 20, 2], "text": "answer", "raw_text": "answer<EOS>",
                "finish_reason": "eos", "native_e2e_ms": 6.0})
        return {**copy.deepcopy(binding), "schema": public.BENCH_SCHEMA, "status": "completed",
            "arm_index": index, "quartet": index//4, "position": index%4,
            "role": public.QUARTETS[index//4][index%4], "selected_api": "Session.prefill_top1/decode_top1",
            "preparation_peak_memory_bytes": 1_000_000, "peak_memory_bytes": 2_000_000,
            "swap_before": {"swapins": 0, "swapouts": 0, "usage": "none"},
            "swap_after": {"swapins": 0, "swapouts": 0, "usage": "none"},
            "rows": rows, "native_diagnostic": native}
    return data, binding, arm


class SourceTests(unittest.TestCase):
    def test_fixed_contract_rejects_selector_precision_bounds_and_modes(self):
        public.validate_spec(spec())
        variants = [("selected_variant", "public"), ("precision", "fp16"), ("model_revision", "f"*40)]
        for key, value in variants:
            with self.subTest(key=key):
                item = spec(); item[key] = value
                with self.assertRaises(ValueError): public.validate_spec(item)
        for section, key, value in [("scope", "batch", True), ("scope", "fresh_kv", 1),
            ("scope", "suite_sha256", "0"*64), ("delivery", "modes", {}),
            ("delivery", "auxiliary_checkpoint", {})]:
            with self.subTest(key=key):
                item = spec(); item[section][key] = value
                with self.assertRaises(ValueError): public.validate_spec(item)
        item = spec(); item["delivery"]["generation"]["thinking"] = 0
        with self.assertRaises(ValueError): public.validate_spec(item)

    def test_new_realqa_contract_cannot_omit_or_weaken_full_output_review(self):
        item=spec(); item["delivery"].pop("qualification_review")
        with self.assertRaisesRegex(ValueError,"qualification review"): public.validate_spec(item)
        for key,value in [("schema","generic.v1"),("selected_api","custom"),("suite_sha256","0"*64),
                          ("protocol_sha256","0"*64),("inputs_sha256",True)]:
            with self.subTest(key=key):
                item=spec();item["delivery"]["qualification_review"][key]=value
                with self.assertRaisesRegex(ValueError,"qualification review"):public.validate_spec(item)

    def test_context_binds_actual_compact_inputs_to_declared_review(self):
        data,binding,unused=proof_fixture()
        source={k:binding[k] for k in ("manifest_sha256","source_commit","delivery_source_commit","inventory_sha256")}
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve();item=spec();public.save(root/"target-spec.json",item)
            with patch.dict(os.environ,{"ENGINETAILOR_TARGET_SPEC":str(root/"target-spec.json")}),patch.object(public,"verify_source",return_value=source),patch.object(public,"suite",return_value=data),patch.object(public,"snapshot",return_value=SimpleNamespace(manifest_sha256=binding["snapshot_sha256"])),patch.object(public,"check",return_value=binding["environment"]),patch.object(public,"fixed_inputs",return_value=binding["inputs"]):
                with self.assertRaisesRegex(ValueError,"tokenized inputs"):public.context(root)
                item["delivery"]["qualification_review"]["inputs_sha256"]=binding["inputs_sha256"]
                public.save(root/"target-spec.json",item,exclusive=False)
                actual=public.context(root)[-1]
                self.assertEqual(actual["inputs_sha256"],binding["inputs_sha256"])
                self.assertEqual(actual["selected_api"],"Session.prefill_top1/decode_top1")

    def test_runner_actual_api_must_match_review_and_failure_closes(self):
        from enginetailor.models.mlx.m4 import engine
        closed=[]
        runner=SimpleNamespace(variant="fusion",weight_dtypes={"bfloat16":1},model=object(),close=lambda:closed.append(True))
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve();item=spec();item["delivery"]["qualification_review"]["selected_api"]="MlxRunner.stream_tokens"
            public.save(root/"target-spec.json",item)
            with patch.object(engine,"__file__",str(root/"engine.py")),patch.object(engine,"MlxRunner",return_value=runner),patch.object(engine,"mlx_parameter_dtype_summary",return_value={"bfloat16":1}):
                with self.assertRaisesRegex(ValueError,"reviewed generation API"):public.new_runner(None,root)
                self.assertEqual(closed,[True])
                runner.stream_tokens=lambda *a,**kw:iter([10,2])
                self.assertIs(public.new_runner(None,root),runner)

    def test_manifest_without_git_detects_changed_and_unlisted_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder); source = root/"one.py"; source.write_text("pass\n")
            raw = source.read_bytes()
            entries = [{"path": "one.py", "git_blob": hashlib.sha1(b"blob 5\0"+raw).hexdigest()}]
            inventory = hashlib.sha256((json.dumps(entries, indent=2, sort_keys=True)+"\n").encode()).hexdigest()
            public.save(root/"target-manifest.json", {"schema_version": 1, "file_count": 1,
                "files": entries, "inventory_sha256": inventory, "source_commit": "a"*40,
                "delivery_source_commit": "b"*40})
            bound = public.verify_source(root)
            self.assertEqual(bound["source_commit"], "a"*40)
            (root/"extra.py").write_text("pass\n")
            with self.assertRaisesRegex(ValueError, "unmanifested"): public.verify_source(root)
            (root/"extra.py").unlink(); source.write_text("# altered\n")
            with self.assertRaisesRegex(ValueError, "blob changed"): public.verify_source(root)

    def test_exact_suite_and_equal_category_weight(self):
        data = public.suite(ROOT)
        self.assertEqual(len(data["cases"]), 16)
        self.assertEqual({c["category"] for c in data["cases"]}, {"closed_book", "grounded", "false_premise", "unanswerable"})
        rows = [{"category": "common", "value": 1.0}]*8 + [{"category": "rare", "value": 9.0}]
        self.assertAlmostEqual(public.category_score(rows, "value"), 3.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"questions.json"; path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "frozen16"): public.suite(ROOT, path)

    def test_external_evidence_and_deadline_reserve(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"target"; root.mkdir()
            for value in ("relative", str(root/"evidence")):
                with patch.dict(os.environ, {"ENGINETAILOR_TARGET_EVIDENCE_DIR": value}):
                    with self.assertRaises(ValueError): public.evidence_root(root)
            with patch.dict(os.environ, {"ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC": "100.0"}), patch.object(public.time, "monotonic", return_value=98.0):
                self.assertEqual(public.remaining(reserve=1.5), 0.5)
                with self.assertRaises(TimeoutError): public.remaining(reserve=2.0)

    def test_candidate_cli_and_common_lock_override_rejected_before_context(self):
        with self.assertRaises(SystemExit): public.main(["check", "--candidate-variant=public"])
        with patch.dict(os.environ, {"ENGINETAILOR_ACCELERATOR_LOCK": "/tmp/different-lock"}):
            with self.assertRaisesRegex(ValueError, "common Metal lock"): public.main(["check"])

    def test_import_surface_and_help_needs_no_research_or_model(self):
        text = Path(public.__file__).read_text()
        for forbidden in ("from orchestrate.campaign", "import acceptance_runner", "import bench_realqa", "import gate_realqa", "import semantic_compare", '"git"', "flock("):
            self.assertNotIn(forbidden, text)
        result = subprocess.run([sys.executable, "-m", "orchestrate.target_m4_realqa", "--help"],
            cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)


class StreamTests(unittest.TestCase):
    def runner(self, predictions):
        decoded, drains = [], []
        session = SimpleNamespace(prefill_top1=lambda ids: predictions[0],
            decode_top1=lambda token: (decoded.append(token), predictions[len(decoded)])[1])
        return SimpleNamespace(new_session=lambda: session, mx=SimpleNamespace(synchronize=lambda: drains.append(True))), decoded, drains

    def test_teacher_uses_reference_previous_ids_and_ignores_predicted_eos(self):
        runner, decoded, drains = self.runner([2, 30, 40, 50])
        self.assertEqual(list(public.selected_stream(runner, [100], [2], teacher_tokens=[11, 12, 13, 2])), [2, 30, 40, 50])
        self.assertEqual(decoded, [11, 12, 13]); self.assertEqual(drains, [True])

    def test_normal_session_eos_and_early_consumer_close_drain(self):
        runner, decoded, drains = self.runner([10, 2, 30])
        self.assertEqual(list(public.selected_stream(runner, [100], [2])), [10, 2])
        self.assertEqual(decoded, [10]); self.assertEqual(drains, [True])
        steps = public.selected_stream(runner, [100], [2]); self.assertEqual(next(steps), 10)
        steps.close(); self.assertEqual(len(drains), 2)

    def test_selected_stream_close_error_always_drains(self):
        drains, calls = [], []
        class BadClose:
            def __iter__(self): return iter([10, 2])
            def close(self): calls.append("close"); raise RuntimeError("close failed")
        runner = SimpleNamespace(stream_tokens=lambda *a, **kw: BadClose(),
            mx=SimpleNamespace(synchronize=lambda: drains.append(True)))
        with self.assertRaisesRegex(RuntimeError, "close failed"):
            list(public.selected_stream(runner, [100], [2]))
        self.assertEqual(calls, ["close"]); self.assertEqual(drains, [True])

    def test_stream_bounds_missing_keyword_and_short_forced_trajectory(self):
        for values, teacher in [([True], None), ([-1], None), ([public.VOCAB], None),
                ([10], None), ([10], [20, 2]), ([10]*161, [20]*160)]:
            with self.subTest(values=len(values), teacher=teacher is not None):
                drained = []
                def stream(*args, **kwargs): yield from values
                runner = SimpleNamespace(stream_tokens=stream, mx=SimpleNamespace(synchronize=lambda: drained.append(True)))
                with self.assertRaises(ValueError): list(public.selected_stream(runner, [100], [2], teacher_tokens=teacher))
                self.assertEqual(drained, [True])
        runner = SimpleNamespace(stream_tokens=lambda ids, max_new_tokens, eos_token_ids: iter([10, 2]),
            mx=SimpleNamespace(synchronize=lambda: None))
        with self.assertRaises(TypeError): list(public.selected_stream(runner, [100], [2]))

    def test_full_budget_is_legal_and_suffix_after_eos_is_not(self):
        self.assertEqual(public.answer_stop([10]*160, [2]), "length")
        for values in ([], [10], [10, 2, 10], [10]*161):
            with self.subTest(length=len(values)):
                with self.assertRaises(ValueError): public.answer_stop(values, [2])


class ArrivalTests(unittest.TestCase):
    def response(self, values, terminal="stop", done=True):
        lines = []
        for token in values:
            lines.extend([b"data: "+json.dumps({"tokens": [token], "cached_tokens": 0}).encode()+b"\n", b"\n"])
        lines.extend([b"data: "+json.dumps({"tokens": [], "cached_tokens": 0, "finish_reason": terminal}).encode()+b"\n", b"\n"])
        if done: lines.extend([b"data: [DONE]\n", b"\n"])
        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def __iter__(self): return iter(lines)
        return Response()

    def test_arrival_timestamp_precedes_json_and_end_follows_response_close(self):
        response = self.response([10, 20, 2])
        ticks = iter([0, 1_000_000, 3_000_000, 4_000_000, 5_000_000, 6_000_000, 7_000_000])
        events = []
        def clock(): events.append("clock"); return next(ticks)
        original = json.loads
        def parse(raw): events.append("parse"); return original(raw)
        with patch.object(public.urllib.request, "urlopen", return_value=response), patch.object(public.time, "perf_counter_ns", side_effect=clock), patch.object(public.json, "loads", side_effect=parse):
            row = public.stream_measure("http://localhost", {"prompt": [100]}, [2])
        self.assertEqual(row["token_arrivals_ms"], [1., 3., 4.])
        self.assertEqual(row["ttft_ms"], 1.); self.assertEqual(row["tpot_ms"], 2.)
        self.assertEqual(row["e2e_ms"], 7.)
        self.assertEqual(events[:3], ["clock", "clock", "parse"])

    def test_one_visible_token_has_no_tpot_missing_done_fails(self):
        with patch.object(public.urllib.request, "urlopen", return_value=self.response([10, 2])):
            self.assertIsNone(public.stream_measure("http://localhost", {}, [2])["tpot_ms"])
        with patch.object(public.urllib.request, "urlopen", return_value=self.response([10, 2], done=False)):
            with self.assertRaisesRegex(ValueError, "DONE"): public.stream_measure("http://localhost", {}, [2])


class ReceiptTests(unittest.TestCase):
    def test_all40_all1920_receipt_and_raw_recomputation(self):
        data, binding, make_arm = proof_fixture()
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"target"; root.mkdir()
            evidence = Path(folder)/"evidence"
            with patch.dict(os.environ, {"ENGINETAILOR_TARGET_EVIDENCE_DIR": str(evidence)}), patch.object(public, "verify_source", return_value={k: binding[k] for k in ("manifest_sha256", "source_commit", "delivery_source_commit", "inventory_sha256")}), patch("builtins.print"):
                proof = public.benchmark(root, None, data, binding, arm_executor=lambda *args: make_arm(args[-2]))
            destination = evidence/"public-realqa-bench"
            receipt = json.loads((destination/"receipt.json").read_text())
            self.assertEqual(len(receipt["artifacts"]), 43)
            self.assertEqual(set(p.name for p in destination.iterdir()), set(receipt["artifacts"]) | {"receipt.json"})
            self.assertTrue(all(public.digest(destination/name) == sha for name, sha in receipt["artifacts"].items()))
            self.assertEqual(proof["summary"]["output_occurrences"], 1920)
            self.assertFalse(proof["speed_admission"])
            raw = [json.loads((destination/f"arm{i:02d}.json").read_text()) for i in range(40)]
            self.assertEqual(public.summarize(raw, data, binding), proof["summary"])

    def test_failure_retains_completed_arms_request_and_forbids_redraw(self):
        data, binding, make_arm = proof_fixture()
        def execute(*args):
            index, destination = args[-2:]
            if index == 3:
                public.save(destination/"arm03.partial.json", {"status": "failed", "rows": ["retained"]})
                raise ValueError("arm failed")
            return make_arm(index)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)/"target"; root.mkdir(); evidence = Path(folder)/"evidence"
            with patch.dict(os.environ, {"ENGINETAILOR_TARGET_EVIDENCE_DIR": str(evidence)}), patch("builtins.print"):
                with self.assertRaisesRegex(ValueError, "arm failed"): public.benchmark(root, None, data, binding, arm_executor=execute)
                with self.assertRaises(FileExistsError): public.benchmark(root, None, data, binding, arm_executor=execute)
            destination = evidence/"public-realqa-bench"
            request = json.loads((destination/"request.json").read_text())
            self.assertEqual(request["status"], "failed"); self.assertEqual(request["completed_arms"], 3)
            self.assertTrue((destination/"arm02.json").is_file()); self.assertTrue((destination/"arm03.partial.json").is_file())
            self.assertFalse((destination/"receipt.json").exists())

    def test_raw_validation_rejects_order_truncation_nonfinite_swap_and_boolean_metadata(self):
        data, binding, make_arm = proof_fixture()
        modifiers = [lambda a: a.update(arm_index=False), lambda a: a.update(quartet=False),
            lambda a: a["rows"].reverse(), lambda a: a["rows"].pop(),
            lambda a: a["native_diagnostic"][0].pop("category"),
            lambda a: a["rows"][16].update(e2e_ms=float("nan")),
            lambda a: a["rows"][16].update(ttft_ms=float("inf")),
            lambda a: a["rows"][16].update(cached_tokens=False),
            lambda a: a["rows"][16].update(token_ids=[10, 2, 10]),
            lambda a: a["swap_before"].update(swapouts=1),
            lambda a: a.update(preparation_peak_memory_bytes=public.LIMIT+1)]
        for modifier in modifiers:
            with self.subTest(modifier=modifier):
                item = make_arm(0); modifier(item)
                with self.assertRaises((ValueError, KeyError)): public.validate_arm(item, 0, data, binding)

    def test_swap_activity_is_telemetry_but_invalid_counters_reject(self):
        data, binding, make_arm = proof_fixture()
        item = make_arm(0)
        item["swap_after"].update(swapins=64, swapouts=2)
        public.validate_arm(item, 0, data, binding)
        for value in (None, True, -1, 0.5, "2"):
            with self.subTest(value=value):
                item["swap_after"]["swapins"] = value
                with self.assertRaises(ValueError): public.validate_arm(item, 0, data, binding)

    def test_finish_job_retains_increasing_swap_with_source_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "target-spec.json").write_text("{}")
            source = {key: key for key in ("manifest_sha256", "source_commit", "delivery_source_commit", "inventory_sha256", "snapshot_sha256")}
            after = {"swapins": 64, "swapouts": 2}
            with patch.object(public, "swap_state", return_value=after), patch.object(public, "verify_source", return_value={k:v for k,v in source.items() if k != "snapshot_sha256"}), patch.object(public, "snapshot", return_value=SimpleNamespace(manifest_sha256=source["snapshot_sha256"])):
                self.assertEqual(public.finish_job(root, source, {"swapins": 0, "swapouts": 0}), after)
                with self.assertRaises(ValueError): public.finish_job(root, source, {"swapins": 65, "swapouts": 0})

    def test_summary_rejects_missing_arm_or_changed_tpot_availability(self):
        data, binding, make_arm = proof_fixture(); arms = [make_arm(i) for i in range(40)]
        with self.assertRaises(ValueError): public.summarize(arms[:-1], data, binding)
        row = arms[1]["rows"][16]
        row.update(token_ids=[10, 2], visible_token_ids=[10], token_arrivals_ms=[1., 4.], tpot_ms=None)
        with self.assertRaisesRegex(ValueError, "TPOT availability"): public.summarize(arms, data, binding)


class ProcessTests(unittest.TestCase):
    def test_inherited_public_lease_survives_forced_intermediate_parent_death(self):
        """No model: real inherited flock survives across a separately owned group."""
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);ready=base/"ready";stop=base/"stop";acquired=base/"acquired";lock=base/"lease.lock"
            descendant=base/"descendant.py"
            descendant.write_text("import sys,time\nfrom pathlib import Path\nwhile not Path(sys.argv[1]).exists(): time.sleep(.01)\n")
            controller=base/"controller.py"
            controller.write_text('''import sys,time,json,os
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from orchestrate.target_m4_realqa import owned_process
with open(os.devnull,"w") as log:
    with owned_process([sys.executable,sys.argv[2],sys.argv[4]],root=sys.argv[1],log=log,grace=.1) as child:
        Path(sys.argv[3]).write_text(json.dumps({"controller":os.getpid(),"descendant":child.pid}))
        while True: time.sleep(.01)
''')
            contender_script=base/"contender.py"
            contender_script.write_text("import sys\nfrom pathlib import Path\nPath(sys.argv[1]).write_text('acquired')\n")
            processes=[];descendant_pid=None
            with open(os.devnull,"w") as log:
                try:
                    holder=subprocess.Popen([sys.executable,"-m","orchestrate.lock_run","--lock",str(lock),"--",sys.executable,str(controller),str(ROOT),str(descendant),str(ready),str(stop)],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
                    processes.append(holder)
                    until=time.monotonic()+4
                    while not ready.exists() and time.monotonic()<until:
                        self.assertIsNone(holder.poll());time.sleep(.01)
                    self.assertTrue(ready.exists())
                    identities=json.loads(ready.read_text());descendant_pid=identities["descendant"]
                    os.kill(identities["controller"],signal.SIGKILL)
                    holder.wait(timeout=3)
                    contender=subprocess.Popen([sys.executable,"-m","orchestrate.lock_run","--lock",str(lock),"--",sys.executable,str(contender_script),str(acquired)],cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
                    processes.append(contender)
                    time.sleep(.15)
                    self.assertIsNone(contender.poll());self.assertFalse(acquired.exists())
                    stop.write_text("exit")
                    self.assertEqual(contender.wait(timeout=3),0);self.assertTrue(acquired.exists())
                finally:
                    stop.write_text("exit")
                    for child in processes:
                        with contextlib.suppress(ProcessLookupError):os.killpg(child.pid,signal.SIGKILL)
                        child.wait()
                    if descendant_pid is not None:
                        with contextlib.suppress(ProcessLookupError,PermissionError):os.killpg(descendant_pid,signal.SIGKILL)

    def test_owned_timeout_terminates_waits_and_kills_group(self):
        with tempfile.TemporaryDirectory() as folder, open(os.devnull, "w") as log:
            process = None
            with self.assertRaises(subprocess.TimeoutExpired):
                with public.owned_process([sys.executable, "-c", "import time; time.sleep(30)"], root=folder, log=log, grace=0.1) as child:
                    process = child; child.wait(timeout=0.03)
            self.assertIsNotNone(process.returncode)
            with self.assertRaises(ProcessLookupError): os.killpg(process.pid, 0)

    def test_repeated_signal_during_cleanup_cannot_abort_wait(self):
        calls = []
        class Process:
            pid = 12345
            def poll(self): return None
            def wait(self, timeout=None):
                calls.append(timeout)
                if timeout is not None:
                    signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
                return 0
        with patch.object(public.subprocess, "Popen", return_value=Process()), patch.object(public.os, "killpg") as kill, patch.object(public, "group_alive", return_value=False):
            with public.owned_process(["cpu-fixture"], root=ROOT, log=io.StringIO(), grace=0.1): pass
        self.assertEqual(calls, [0.1, None]); self.assertGreaterEqual(kill.call_count, 3)

    def test_owned_children_keep_inherited_descriptors_and_absolute_deadline(self):
        process=SimpleNamespace(pid=12345,poll=lambda:None,wait=lambda **kw:0)
        with patch.dict(os.environ,{"ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC":"1500.0"}),patch.object(public.time,"monotonic",return_value=1000.0),patch.object(public.subprocess,"Popen",return_value=process) as launch,patch.object(public.os,"killpg"),patch.object(public,"group_alive",return_value=False):
            with public.owned_process(["cpu-fixture"],root=ROOT,log=io.StringIO(),grace=.1):pass
        options=launch.call_args.kwargs
        self.assertIs(options["close_fds"],False)
        self.assertEqual(options["env"]["ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC"],"1500.0")

    def test_expired_child_cannot_start_a_model_process(self):
        with patch.dict(os.environ,{"ENGINETAILOR_TARGET_COMMAND_DEADLINE_MONOTONIC":"1000.1"}),patch.object(public.time,"monotonic",return_value=1000.0),patch.object(public.subprocess,"Popen") as launch:
            with self.assertRaises(TimeoutError):
                with public.owned_process(["cpu-fixture"],root=ROOT,log=io.StringIO(),grace=.4):pass
            launch.assert_not_called()

    def test_surviving_descendant_is_failed_even_after_leader_green(self):
        class Process:
            pid = 12345
            def poll(self): return 0
            def wait(self, timeout=None): return 0
        with patch.object(public.subprocess, "Popen", return_value=Process()), patch.object(public.os, "killpg"), patch.object(public, "group_alive", side_effect=[True, False, False]):
            with self.assertRaisesRegex(ValueError, "descendants survived"):
                with public.owned_process(["cpu-fixture"], root=ROOT, log=io.StringIO(), grace=0.1): pass

    def test_signal_forwards_then_waits_owned_group(self):
        with tempfile.TemporaryDirectory() as folder, open(os.devnull, "w") as log:
            process = None
            with self.assertRaises(public.OwnedTermination):
                with public.owned_process([sys.executable, "-c", "import time; time.sleep(30)"], root=folder, log=log, grace=0.1) as child:
                    process = child
                    os.kill(os.getpid(), signal.SIGTERM)
            self.assertIsNotNone(process.returncode)
            self.assertFalse(public.group_alive(process.pid))


class PublicPathTests(unittest.TestCase):
    def test_idle_server_expiry_closes_runner_and_fails_arm(self):
        from enginetailor.models.mlx.m4 import support
        data,binding,unused=proof_fixture();closed=[]
        runner=SimpleNamespace(memory_stats=lambda:{"peak_bytes":1000},reset_peak_memory=lambda:None,
            close=lambda:closed.append("runner"))
        http=SimpleNamespace(server_port=12345,server_close=lambda:closed.append("http"))
        with tempfile.TemporaryDirectory() as folder,patch.object(public,"new_runner",return_value=runner),patch.object(support,"load_tokenizer",return_value=None),patch.object(public,"HTTPServer",return_value=http),patch.object(public,"remaining",side_effect=TimeoutError("expired")),patch.object(public.signal,"signal"):
            with self.assertRaisesRegex(TimeoutError,"arm must fail"):
                public.server(None,None,data,binding,Path(folder)/"port")
        self.assertEqual(closed,["http","runner"])

    def test_real_http_bridge_selected_stream_native_and_clean_exit_cpu_only(self):
        data, binding, unused = proof_fixture()
        script = '''
import json, sys
from types import SimpleNamespace
from orchestrate import target_m4_realqa as p
from enginetailor.models.mlx.m4 import support
data,binding=json.loads(sys.argv[2])
class Runner:
    mx=SimpleNamespace(synchronize=lambda: None)
    def stream_tokens(self, ids, *, max_new_tokens, eos_token_ids, teacher_tokens=None):
        yield from ([10,20,2] if teacher_tokens is None else teacher_tokens)
    def memory_stats(self): return {"peak_bytes": 1000000}
    def reset_peak_memory(self): pass
    def close(self): pass
p.new_runner=lambda *a: Runner()
support.load_tokenizer=lambda *a: SimpleNamespace(decode=lambda ids,skip_special_tokens: "answer" if skip_special_tokens else "answer<EOS>")
p.server(None,None,data,binding,sys.argv[1])
'''
        with tempfile.TemporaryDirectory() as folder, open(os.devnull, "w") as log:
            port = Path(folder)/"port"
            with public.owned_process([sys.executable, "-c", script, str(port), json.dumps([data,binding])], root=ROOT, log=log, grace=0.4) as child:
                deadline = time.monotonic()+3
                while not port.exists() and time.monotonic()<deadline:
                    self.assertIsNone(child.poll()); time.sleep(.01)
                self.assertTrue(port.exists())
                url = "http://127.0.0.1:"+port.read_text()
                payload = {"prompt": binding["inputs"]["cases"][0]["prompt_token_ids"], "n_predict": 160, "ignore_eos": False}
                row = public.stream_measure(url, payload, [2])
                self.assertEqual(row["token_ids"], [10,20,2]); self.assertEqual(row["finish_reason"], "eos")
                self.assertTrue(row["done_received"]); self.assertGreater(row["e2e_ms"], row["token_arrivals_ms"][-1])
                info = public._json_request(url)
                self.assertEqual(info["selected_api"], "MlxRunner.stream_tokens")
                native = public._json_request(url+"/native", payload)
                self.assertEqual(native["raw_text"], "answer<EOS>"); self.assertGreater(native["native_e2e_ms"], 0)
            self.assertEqual(child.returncode, 0)

    def test_actual_partial_arm_preserves_first_full_output_on_second_failure(self):
        from enginetailor.models.mlx.m4 import support
        data, binding, make_arm = proof_fixture()
        row = make_arm(0)["rows"][0]
        tokenizer = SimpleNamespace(decode=lambda *a, **kw: "saved complete answer")
        @contextlib.contextmanager
        def owned(argv, **kwargs):
            Path(argv[-1]).write_text("12345")
            yield SimpleNamespace(returncode=0)
        info = {**binding, "selected_api": "Session.prefill_top1/decode_top1", "preparation_peak_memory_bytes": 1000}
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)/"public-realqa-bench"; destination.mkdir()
            with patch.object(support, "load_tokenizer", return_value=tokenizer), patch.object(public, "swap_state", return_value={"swapins":0,"swapouts":0}), patch.object(public, "owned_process", side_effect=owned), patch.object(public, "_json_request", return_value=info), patch.object(public, "stream_measure", side_effect=[row,ValueError("second request failed")]), patch("builtins.print"):
                with self.assertRaisesRegex(ValueError,"second request failed"):
                    public.arm(ROOT,None,data,binding,0,destination)
            partial=json.loads((destination/"arm00.partial.json").read_text())
            self.assertEqual(partial["status"], "failed"); self.assertEqual(len(partial["rows"]),1)
            self.assertEqual(partial["rows"][0]["raw_text"], "saved complete answer")
            self.assertTrue((destination.parent/"public-realqa-logs"/"arm00.server.log").exists())

    def test_gate_requires_original_and_selected_stream_and_both_controls(self):
        from enginetailor.models.mlx import gate_m4 as gate
        from enginetailor.models.mlx.m4 import support
        data, binding, unused = proof_fixture()
        references = tuple(gate.ReferenceQuestion(case, tuple(binding["inputs"]["cases"][i]["prompt_token_ids"]), tuple(range(10,17))) for i,case in enumerate(gate.load_suite()))
        class Runner:
            mx=SimpleNamespace(synchronize=lambda: None)
            def new_session(self):
                return SimpleNamespace(prefill_top1=lambda ids,corrupt=False: 10+int(corrupt), decode_top1=lambda token,corrupt=False: token+1+int(corrupt))
            def memory_stats(self): return {"peak_bytes": 1000000}
            def close(self): pass
        diagnostic=gate.benchmark_decode.__globals__["BenchmarkResult"]((1.,1.,1.,1.,1.),1.,1000.,1000000,127)
        cases=[(False,None,"GATE PASS"),(False,"bad","GATE FAIL"),(True,None,"CONTROL PASS"),(True,"undo_corrupt","CONTROL FAIL")]
        for corrupt, mode, verdict in cases:
            with self.subTest(corrupt=corrupt,mode=mode):
                runner=Runner()
                if mode:
                    def stream(ids,*,max_new_tokens,eos_token_ids,teacher_tokens):
                        yield from ([11]*len(teacher_tokens) if mode=="bad" else [t-1 for t in teacher_tokens])
                    runner.stream_tokens=stream
                capture=io.StringIO()
                with patch.object(gate,"_reference_questions",return_value=references), patch.object(support,"load_tokenizer",return_value=None), patch.object(public,"new_runner",return_value=runner), patch.object(public,"swap_state",return_value={"swapins":0,"swapouts":0}), patch.object(public,"verify_source",return_value={k:binding[k] for k in ("manifest_sha256","source_commit","delivery_source_commit","inventory_sha256")}), patch.object(public,"finish_job",return_value={"swapins":0,"swapouts":0}), patch.object(support,"build_prompt_ids",return_value=[10]*512), patch.object(support,"benchmark_decode",return_value=diagnostic), contextlib.redirect_stdout(capture):
                    result,code=public.quality(ROOT,None,binding,corrupt=corrupt)
                verdicts=[line for line in capture.getvalue().splitlines() if line.startswith(("GATE ","CONTROL "))]
                self.assertEqual(verdicts,[verdict]); self.assertEqual(code,0 if verdict.endswith("PASS") else 1)
                self.assertEqual(result["fixed_shape_diagnostic"] is None,corrupt)

    def test_quality_resource_failure_retains_stage_scores_memory_and_swap(self):
        data,binding,unused=proof_fixture()
        runner=SimpleNamespace(mx=SimpleNamespace(synchronize=lambda:None),memory_stats=lambda:{"peak_bytes":1380000000})
        initial={"swapins":100,"swapouts":0,"usage":"none"}
        changed={"swapins":124,"swapouts":0,"usage":"none"}
        def fail(*args,**kwargs):
            kwargs["observe"]("sessions_complete",runner,aggregate={"agree":220,"total":222})
            raise ValueError("system swapped during public model job")
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/"target";root.mkdir();public.save(root/"target-spec.json",spec())
            evidence=Path(folder)/"evidence"
            with patch.dict(os.environ,{"ENGINETAILOR_TARGET_EVIDENCE_DIR":str(evidence)}),patch.object(public,"_quality",side_effect=fail),patch.object(public,"swap_state",side_effect=[initial,initial,changed,changed]),patch.object(public,"verify_source",return_value={k:binding[k] for k in ("manifest_sha256","source_commit","delivery_source_commit","inventory_sha256")}),patch.object(public,"snapshot",return_value=SimpleNamespace(manifest_sha256=binding["snapshot_sha256"])),patch("builtins.print"):
                with self.assertRaisesRegex(ValueError,"swapped"):
                    public.quality(root,None,binding)
            records=list((evidence/"public-realqa-quality").glob("*.json"))
            self.assertEqual(len(records),1)
            record=json.loads(records[0].read_text());self.assertEqual(record["status"],"failed")
            stage=record["stages"][1]
            self.assertEqual(stage["aggregate"],{"agree":220,"total":222})
            self.assertEqual(stage["memory"]["peak_bytes"],1380000000)
            self.assertEqual(stage["swap"]["swapins"]-record["swap_before"]["swapins"],24)
            self.assertEqual(record["checkpoint_sha256_at_failure"],binding["snapshot_sha256"])

    def test_minimal_delivery_closure_imports_without_campaign_modules(self):
        paths=["enginetailor/__init__.py","enginetailor/models/__init__.py","enginetailor/models/mlx/__init__.py", "enginetailor/models/mlx/m4/__init__.py","orchestrate/__init__.py", "enginetailor/models/mlx/m4/engine.py","enginetailor/models/mlx/m4/prefill_schedule.py","enginetailor/models/mlx/m4/kernels.py","enginetailor/models/mlx/m4/runtime.py", "enginetailor/models/mlx/contracts.py","enginetailor/models/mlx/snapshot.py","enginetailor/models/mlx/m4/support.py", "enginetailor/models/mlx/gate_m4.py","enginetailor/models/mlx/m4/reference.py","enginetailor/checkpoint.py","enginetailor/kv_cache.py", "orchestrate/lock_run.py","orchestrate/target_m4_realqa.py"]
        with tempfile.TemporaryDirectory() as folder:
            destination=Path(folder)
            for name in paths:
                path=destination/name; path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes((ROOT/name).read_bytes())
            env=public._child_environment(); env.pop("PYTHONPATH",None)
            result=subprocess.run([sys.executable,"-c","from orchestrate import target_m4_realqa; from enginetailor.models.mlx import gate_m4; from enginetailor.models.mlx.m4 import engine; print(target_m4_realqa.METRIC)"], cwd=destination,env=env,text=True,capture_output=True)
            self.assertEqual(result.returncode,0,result.stderr); self.assertIn(public.METRIC,result.stdout)


if __name__ == "__main__":
    unittest.main()
