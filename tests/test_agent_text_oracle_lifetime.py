"""CPU checks for scheduling and durable metadata; no model framework imports."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from enginetailor.models.mlx import agent_text_eval as old
from enginetailor.models.mlx import agent_text_oracle_lifetime as lifetime


def request(teacher=False, cap=3):
    return {"id": "case", "prompt": [1, 2], "cap": cap, "eos": [9], "teacher": teacher,
            "vocab_size": 10, "reference_tokens": [3, 8, 9] if teacher else []}


def binding(req):
    return {"case_ids": [req["id"]], "role": "oracle_teacher_forced" if req["teacher"] else "numerical_reference",
        "vocab_size": 10, "eos_token_ids": [9], "warmup": False, "selection": "pytorch_mps",
        "oracle_prefill": {"strategy": "fixed_chunks", "chunk_size": 512},
        "collector_sha256": old.file_digest(lifetime.__file__), "oracle_lifetime": lifetime.lifetime_policy(),
        "oracle_sha256": {name: old.file_digest(lifetime.ROOT / name) for name in lifetime.ORACLE_PATHS}}


def make_collection(root):
    req = request()
    bound = binding(req)
    bsha = old.digest(bound)
    arm = root / "transport" / old.digest(req["id"])
    arm.mkdir(parents=True)
    lifetime.publish_json(arm / "request.json", req)
    lifetime.publish_json(arm / "execution.json", {"binding_sha256": bsha, "request_sha256": old.digest(req),
        "supervisor_pid": 100, "deadline_monotonic": 1234567.0, "snapshot_path": "/test/snapshot"})
    previous, tip, chain = lifetime.initial_state(), None, []
    for index, tokens in enumerate(([4], [4, 5, 9])):
        end, start = 2 + len(tokens) - 1, previous["cache_len"]
        width = (end - start) * lifetime.ROW_BYTES
        raw = bytes([index + 1]) * width * 2 * lifetime.LAYERS
        blob = arm / f"delta-{index:03d}.bin"
        blob.write_bytes(raw)
        entries = []
        for slot in range(2 * lifetime.LAYERS):
            kind, layer = ("k", slot) if slot < lifetime.LAYERS else ("v", slot - lifetime.LAYERS)
            entries.append({"kind": kind, "layer": layer, "layout": lifetime.layout(start, end),
                "byte_offset": slot * width, "byte_count": width,
                "sha256": hashlib.sha256(raw[slot * width:(slot + 1) * width]).hexdigest()})
        state = {"offset": 2, "tokens": tokens, "cache_len": end, "next_input": 4 if index == 0 else None}
        prefixes = [{**lifetime.layout(0, end), "sha256": old.digest([slot, end])} for slot in range(2 * lifetime.LAYERS)]
        calls = [{"phase": "prefill", "offset": 0, "count": 2,
                  "input_layout": {"dtype": "torch.int64", "shape": [2], "stride": [1], "storage_offset": 0}}] if index == 0 else [
                      {"phase": "decode", "index": 0, "input": 4}, {"phase": "decode", "index": 1, "input": 5}]
        item = {"schema": lifetime.SCHEMA, "segment": index, "binding_sha256": bsha,
            "request_sha256": old.digest(req), "reference_tokens_sha256": old.digest([]),
            "predecessor_sha256": tip, "cache_layout": lifetime.layout(0, 5), "state": state,
            "done": index == 1, "forward_calls": calls, "source_intact": True,
            "pid": 101 + index, "parent_pid": 100,
            "samples": [{"active_bytes": 10, "driver_bytes": 20, "process_maxrss_bytes": 30}],
            "delta": {"filename": blob.name, "start": start, "end": end, "bytes": len(raw),
                      "sha256": old.file_digest(blob), "tensors": entries},
            "prefix_bindings": prefixes, "restored_prefix_bindings": chain[-1]["prefix_bindings"] if chain else [],
            "prior_prefix_bindings_after_forward": chain[-1]["prefix_bindings"] if chain else [],
            "restored_exact": True if chain else None}
        lifetime.publish_json(arm / f"dispatch-{index:03d}.json", {"binding_sha256": bsha,
            "predecessor_sha256": tip, "supervisor_pid": 100, "segment": index})
        lifetime.publish_json(arm / f"segment-{index:03d}.json", item)
        tip = old.file_digest(arm / f"segment-{index:03d}.json")
        lifetime.publish_json(arm / f"reaped-{index:03d}.json", {"success": True, "pid": item["pid"], "segment_sha256": tip})
        chain.append(item)
        previous = state
    lifetime.publish_json(arm / "manifest.json", {"schema": lifetime.SCHEMA, "binding_sha256": bsha,
        "case_id": req["id"], "status": "completed", "segments": 2, "tip_sha256": tip,
        "final_prefix_bindings": chain[-1]["prefix_bindings"], "delta_bytes": sum(x["delta"]["bytes"] for x in chain),
        "artifacts": lifetime.transport_files(arm)})
    messages = [{"role": "user", "content": "A real question"}]
    row = {"id": req["id"], "request": {"id": req["id"], "messages": messages,
        "generation": {**old.GENERATION, "max_new_tokens": 3}}, "messages": messages,
        "prompt_ids": req["prompt"], "input_tokens": 2, "token_ids": [4, 5, 9], "output_tokens": 3,
        "text": "answer", "raw_text": "answer<eos>", "finish_reason": "stop", "error": None,
        "timing": {"e2e_ms": 5., "ttft_ms": 1., "tpot_ms": 1., "token_arrivals_ms": [1., 2., 3.],
                   "non_eos_output_tokens": 2, "boundary": lifetime.TIMING_BOUNDARY},
        "oracle_lifetime": {"schema": lifetime.SCHEMA,
            "transport_manifest": f"transport/{old.digest(req['id'])}/manifest.json",
            "transport_manifest_sha256": old.file_digest(arm / "manifest.json")}}
    lifetime.publish_json(root / "manifest.json", {"schema": old.SCHEMA, "binding": bound, "binding_sha256": bsha})
    (root / "cases").mkdir()
    filename = old._case_filename(req["id"])
    lifetime.publish_json(root / filename, {"row": row, "sha256": old.digest(row), "binding_sha256": bsha})
    lifetime.publish_json(root / "receipt.json", {"schema": old.SCHEMA, "status": "completed", "binding_sha256": bsha,
        "artifacts": {"manifest.json": old.file_digest(root / "manifest.json"), filename: old.file_digest(root / filename)}})
    return row, bound, arm, chain


class StateTests(unittest.TestCase):
    def test_prefill_retains_full_prompt_view_offset(self):
        req = request()
        req["prompt"] = [1] * 1025
        before = {"offset": 512, "tokens": [], "next_input": None, "cache_len": 512}
        item = {"state": {"offset": 1024, "tokens": [], "next_input": None, "cache_len": 1024}, "done": False,
            "forward_calls": [{"phase": "prefill", "offset": 512, "count": 512,
                "input_layout": {"dtype": "torch.int64", "shape": [512], "stride": [1], "storage_offset": 512}}]}
        lifetime.validate_transition(before, item, req)
        item["forward_calls"][0]["input_layout"]["storage_offset"] = 0
        with self.assertRaisesRegex(ValueError, "prefill call"):
            lifetime.validate_transition(before, item, req)

    def test_teacher_input_is_reference_previous_even_after_predicted_eos(self):
        req = request(teacher=True)
        before = {"offset": 2, "tokens": [9], "next_input": 3, "cache_len": 2}
        item = {"state": {"offset": 2, "tokens": [9, 7, 4], "next_input": None, "cache_len": 4}, "done": True,
            "forward_calls": [{"phase": "decode", "index": 0, "input": 3}, {"phase": "decode", "index": 1, "input": 8}]}
        lifetime.validate_transition(before, item, req)
        item["forward_calls"][0]["input"] = 9
        with self.assertRaisesRegex(ValueError, "indexing"):
            lifetime.validate_transition(before, item, req)

    def test_free_eos_and_decode_bound_are_enforced(self):
        req = request(cap=40)
        self.assertTrue(lifetime.finished({"offset": 2, "tokens": [9], "next_input": None, "cache_len": 2}, req))
        with self.assertRaisesRegex(ValueError, "EOS"):
            lifetime.validate_state({"offset": 2, "tokens": [9, 2], "next_input": 2, "cache_len": 3}, req)
        before = {"offset": 2, "tokens": [4], "next_input": 4, "cache_len": 2}
        item = {"state": {"offset": 2, "tokens": [4] * 18, "next_input": 4, "cache_len": 19},
                "done": False, "forward_calls": [{"phase": "decode", "index": i, "input": 4} for i in range(17)]}
        with self.assertRaisesRegex(ValueError, "bound"):
            lifetime.validate_transition(before, item, req)

    def test_actual_helper_and_new_collector_hashes_are_distinct(self):
        self.assertEqual(lifetime.lifetime_policy()["helper_sha256"], old.file_digest(old.__file__))
        self.assertNotEqual(old.file_digest(lifetime.__file__), old.file_digest(old.__file__))
        self.assertEqual(lifetime.ROLES, ("numerical_reference", "oracle_teacher_forced"))
        self.assertEqual(lifetime.segment_limit(request(teacher=True)), 2)

    def test_candidate_role_rejected_before_model_import(self):
        with patch.object(old, "_LOCK_FD", 5), patch.object(old, "validate_lock_fd"), patch.object(old, "check_deadline"), patch.object(lifetime, "validate_environment"):
            with self.assertRaisesRegex(ValueError, "only oracle"):
                lifetime.collect("unused", "unused", "unused", "unused", "unused", role="candidate")


class EvidenceTests(unittest.TestCase):
    def test_failed_child_is_recorded_and_never_retried(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            req, memory = request(), {"active_bytes": 0, "driver_bytes": 0, "process_maxrss_bytes": 0}
            with patch.object(old, "_LOCK_FD", 5), patch.object(old, "check_deadline", return_value=1000), patch.dict(
                    "os.environ", {"ENGINETAILOR_ACCEPTANCE_DEADLINE_MONOTONIC": "1234567"}), patch.object(
                    old, "run_owned_process", side_effect=TimeoutError("bounded failure")) as launch:
                with self.assertRaisesRegex(TimeoutError, "bounded failure"):
                    list(lifetime.case_stream(root, req, binding(req), Path("/test/snapshot"), memory))
                arm = root / "transport" / old.digest(req["id"])
                self.assertEqual(json.loads((arm / "manifest.json").read_text())["status"], "failed")
                self.assertTrue((arm / "dispatch-000.json").is_file())
                with self.assertRaises(FileExistsError):
                    list(lifetime.case_stream(root, req, binding(req), Path("/test/snapshot"), memory))
                self.assertEqual(launch.call_count, 1)

    def test_guard_rejects_overlimit_sample(self):
        with self.assertRaisesRegex(ValueError, "10 GiB"):
            lifetime.validate_samples({"source_intact": True, "samples": [{"active_bytes": 1,
                "driver_bytes": lifetime.DRIVER_LIMIT + 1, "process_maxrss_bytes": 1}]})

    def test_receipt_compatibility_and_success_cleanup_reloads_both_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row, bound, arm, chain = make_collection(root)
            self.assertEqual(old.load_collection(root)["rows"], [row])
            self.assertEqual(lifetime.load_collection(root)["rows"], [row])
            with patch.object(old, "check_deadline", return_value=1000):
                self.assertEqual(lifetime.validate_transport(root, row, bound, payloads=True), chain)
            lifetime.cleanup_success(root, row, bound)
            self.assertEqual(list(arm.glob("*.bin")), [])
            self.assertEqual(lifetime.load_collection(root)["rows"], [row])
            lifetime.cleanup_success(root, row, bound)
            self.assertEqual(set(old.load_collection(root)["receipt"]["artifacts"]), {"manifest.json", old._case_filename("case")})

    def test_metadata_tamper_and_path_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row, bound, arm, _ = make_collection(root)
            changed = copy.deepcopy(row)
            changed["oracle_lifetime"]["transport_manifest"] = "../outside.json"
            with self.assertRaisesRegex(ValueError, "identity"):
                lifetime.validate_transport(root, changed, bound)
            (arm / "reaped-001.json").chmod(0o644)
            (arm / "reaped-001.json").write_text('{}')
            with self.assertRaisesRegex(ValueError, "coverage"):
                lifetime.load_collection(root)

    def test_bad_payload_preserves_every_owned_blob(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row, bound, arm, _ = make_collection(root)
            (arm / "delta-001.bin").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "payload integrity"):
                lifetime.cleanup_success(root, row, bound)
            self.assertEqual(len(list(arm.glob("*.bin"))), 2)

    def test_failed_pending_and_foreign_files_cannot_be_cleaned(self):
        for condition in ("row", "failure", "foreign"):
            with self.subTest(condition=condition), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                row, bound, arm, _ = make_collection(root)
                if condition == "row":
                    row["error"] = {"type": "RuntimeError", "message": "failed"}
                elif condition == "failure":
                    (arm / "partial.pending").write_bytes(b"evidence")
                else:
                    (arm / "foreign.bin").write_bytes(b"unowned")
                with self.assertRaises(ValueError):
                    lifetime.cleanup_success(root, row, bound)
                self.assertTrue((arm / "delta-000.bin").exists())

    def test_owned_published_row_is_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row, bound, arm, _ = make_collection(root)
            (root / old._case_filename("case")).unlink()
            with self.assertRaises(ValueError):
                lifetime.cleanup_success(root, row, bound)
            self.assertEqual(len(list(arm.glob("*.bin"))), 2)

    def test_changed_restore_prefix_chain_is_rejected_without_payloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            _, bound, arm, chain = make_collection(root)
            item = copy.deepcopy(chain[1])
            item["restored_prefix_bindings"][0]["sha256"] = "0" * 64
            path = arm / "segment-001.json"
            path.chmod(0o644)
            path.write_text(json.dumps(item))
            with self.assertRaisesRegex(ValueError, "restore/append"):
                lifetime.read_chain(arm, 2, old.digest(bound), request(), old.file_digest(path), payloads=False)

    def test_atomic_publish_never_overwrites(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            lifetime.publish_json(path, {"original": True})
            with self.assertRaises(FileExistsError):
                lifetime.publish_json(path, {"original": False})
            self.assertEqual(json.loads(path.read_text()), {"original": True})
            self.assertTrue(path.with_name("record.json.pending").exists())


if __name__ == "__main__":
    unittest.main()
