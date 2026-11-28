"""Real archive projection: retained originals and fail-closed bindings."""
import hashlib
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SOURCE = Path(__file__).resolve().parents[1]

class ArchiveProjectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.repo = self.root / "repo"
        self.repo.mkdir()
        self.git("init", "-q", "-b", "main")
        self.git("config", "user.email", "test@example.com")
        self.git("config", "user.name", "Test")
        (self.repo / "orchestrate").mkdir()
        for name in ("archive.sh", "archive_intake.py", "archive_projection.py"):
            src = SOURCE / "orchestrate" / name
            if src.exists():
                shutil.copy2(src, self.repo / "orchestrate" / name)
        (self.repo / "code.py").write_text("value = 1\n")
        self.git("add", ".")
        self.git("commit", "-qm", "base")
        self.base = self.git("rev-parse", "HEAD")
        self.wt = self.root / "enginetailor-big"
        self.git("worktree", "add", "-qb", "task/big", str(self.wt))
        (self.wt / ".task-base").write_text(self.base + "\n")
        (self.wt / "TASK.md").write_text("immutable task\n")
        (self.wt / ".task-contract.json").write_text("{}\n")
        (self.wt / "RESULT.md").write_text("report\n")
        self.raw = self.wt / "runs/big/evidence/raw.npz"
        self.raw.parent.mkdir(parents=True)
        self.raw.write_bytes(b"original tensor bytes" * 4096)
        self.small = self.raw.parent / "gate.json"
        self.small.write_text('{"gate":"PASS"}\n')
        self.ext = self.root / "external" / (self.sha(self.raw) + ".npz")
        self.ext.parent.mkdir()
        shutil.copy2(self.raw, self.ext)
        self.spec = self.repo / "campaigns/test/archive-retention/big.json"
        self.spec.parent.mkdir(parents=True)
        self.data = {
            "schema_version": 1, "campaign": "test", "slug": "big",
            "worktree": str(self.wt), "base_commit": self.base,
            "candidate_commit": self.base,
            "task_sha256": self.sha(self.wt / "TASK.md"),
            "contract_sha256": self.sha(self.wt / ".task-contract.json"),
            "retain_local_originals": True, "external_root": str(self.ext.parent),
            "metadata_files": [{"path": "runs/big/evidence/gate.json", "sha256": self.sha(self.small)}],
            "artifacts": [{"source_path": "runs/big/evidence/raw.npz", "external_path": str(self.ext),
                "size_bytes": self.raw.stat().st_size, "sha256": self.sha(self.raw),
                "producer": "fixture-v1", "reproduction": "fixture CPU generation",
                "reason": "raw diagnostic tensor; compact gate and provenance retained"}],
        }
        self.seal()
        self.dest = self.repo / "runs/big"

    def git(self, *args):
        return subprocess.check_output(["git", "-C", str(self.repo), *args], text=True).strip()

    @staticmethod
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def seal(self):
        self.spec.write_text(json.dumps(self.data, indent=2) + "\n")
        self.git("add", str(self.spec.relative_to(self.repo)))
        self.git("commit", "-qm", "review exact retention", "--allow-empty")

    def archive(self, *, with_spec=True):
        env = dict(os.environ)
        # A bounded compact payload, while raw tensor exceeds the per-file cap.
        env.update(ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_FILE_BYTES="8192",
                   ENGINETAILOR_ARCHIVE_EVIDENCE_MAX_BYTES="32768",
                   ENGINETAILOR_ARCHIVE_BASE_COMMIT=self.base,
                   ENGINETAILOR_ARCHIVE_CANDIDATE_COMMIT=self.base)
        if with_spec:
            env["ENGINETAILOR_ARCHIVE_RETENTION_SPEC"] = str(self.spec)
        else:
            env.pop("ENGINETAILOR_ARCHIVE_RETENTION_SPEC", None)
        return subprocess.run(["bash", str(self.repo / "orchestrate/archive.sh"), "big"],
            cwd=self.repo, env=env, capture_output=True, text=True)

    def test_committed_binding_projects_compact_payload_without_touching_originals(self):
        before = self.sha(self.raw)
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("local raw evidence originals, task ref and worktree must remain intact", result.stdout)
        self.assertNotIn("it is safe to", result.stdout)
        self.assertNotIn("git worktree remove", result.stdout)
        self.assertFalse((self.dest / "evidence/evidence/raw.npz").exists())
        self.assertEqual((self.dest / "evidence/evidence/gate.json").read_bytes(), self.small.read_bytes())
        receipt = json.loads((self.dest / "EXTERNAL-RETENTION.json").read_text())
        self.assertTrue(receipt["retain_local_originals"])
        self.assertEqual(receipt["external_bytes"], self.raw.stat().st_size)
        self.assertEqual(self.sha(self.raw), before)
        self.assertEqual(self.sha(self.ext), before)
        self.assertTrue((self.dest / "ARCHIVE-RETENTION-SPEC.json").is_file())

    def add_observer(self):
        self.library = self.raw.parent / "dispatch_observer.dylib"
        self.library.write_bytes(b"CPU fixture observer binary")
        self.producer = self.library.with_suffix(".m")
        self.producer.write_text("// exact diagnostic producer fixture\n")
        self.library_external = self.ext.parent / (self.sha(self.library) + ".dylib")
        shutil.copy2(self.library, self.library_external)
        self.data["schema_version"] = 4
        self.data["artifacts"][0]["kind"] = "diagnostic_npz"
        self.data["metadata_files"].append({"path":str(self.producer.relative_to(self.wt)),
                                           "sha256":self.sha(self.producer)})
        self.data["artifacts"].append({
            "kind":"metal_dispatch_observer_library", "source_path":str(self.library.relative_to(self.wt)),
            "external_path":str(self.library_external), "size_bytes":self.library.stat().st_size,
            "sha256":self.sha(self.library), "source_code_path":str(self.producer.relative_to(self.wt)),
            "source_code_sha256":self.sha(self.producer), "producer":"CPU fixture source/build version",
            "reproduction":"Retain producer and build command; never used by gate",
            "reason":"Diagnostic observer binary is external-only; originals retained"})

    def test_v4_observer_retains_exact_producer_and_blocks_cleanup(self):
        self.add_observer()
        self.seal()
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertFalse((self.dest / "evidence/evidence/dispatch_observer.dylib").exists())
        self.assertEqual((self.dest / "evidence/evidence/dispatch_observer.m").read_bytes(), self.producer.read_bytes())
        self.assertEqual(self.sha(self.library), self.sha(self.library_external))
        self.assertIn("cleanup-task is blocked", result.stdout)
        receipt = json.loads((self.dest / "EXTERNAL-RETENTION.json").read_bytes())
        self.assertEqual(receipt["schema_version"], 4)
        self.assertTrue(receipt["retain_local_originals"])

    def test_v4_observer_exact_scope_and_producer_fail_closed(self):
        mutations = {
            "old schema":lambda f:f.data.update(schema_version=3),
            "unbound producer":lambda f:f.data["metadata_files"].pop(),
            "wrong producer path":lambda f:f.data["artifacts"][1].update(source_code_path=str(f.small.relative_to(f.wt))),
            "producer hash changed":lambda f:f.data["artifacts"][1].update(source_code_sha256="a"*64),
            "producer bytes changed":lambda f:f.producer.write_text("changed"),
            "missing producer":lambda f:f.producer.unlink(),
            "copy missing":lambda f:f.library_external.unlink(),
            "copy tamper":lambda f:f.library_external.write_bytes(b"z"*f.library.stat().st_size),
            "source tamper":lambda f:f.library.write_bytes(b"z"*f.library.stat().st_size),
            "duplicate":lambda f:f.data["artifacts"].append(dict(f.data["artifacts"][1])),
            "escape":lambda f:f.data["artifacts"][1].update(source_path="runs/big/evidence/../evidence/dispatch_observer.dylib"),
            "source symlink":lambda f:(f.library.unlink(),f.library.symlink_to(f.library_external)),
            "copy symlink":lambda f:(f.library_external.unlink(),f.library_external.symlink_to(f.library)),
            "arbitrary library":lambda f:f.data["artifacts"][1].update(source_path=str(f.raw.relative_to(f.wt))),
            "unbound binary":lambda f:(f.raw.parent/"extra_observer.dylib").write_bytes(b"x"),
            "metadata limit":lambda f:f.producer.write_text("x"*8193),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_observer()
                    mutation(fixture)
                    fixture.seal()
                    result = fixture.archive()
                    self.assertNotEqual(result.returncode,0,result.stdout)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_v4_observer_bytes_and_producer_rechecked_after_copy(self):
        import sys
        from unittest import mock
        from orchestrate import archive_intake
        with mock.patch.dict(sys.modules, {"archive_intake": archive_intake}):
            from orchestrate import archive_projection
        for which in ("source", "external", "producer"):
            with self.subTest(which=which):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_observer()
                    fixture.seal()
                    copy = archive_projection.shutil.copy2
                    def mutate_after_producer_copy(source, target):
                        result = copy(source, target)
                        if source == fixture.producer:
                            p = {"source":fixture.library, "external":fixture.library_external,
                                 "producer":fixture.producer}[which]
                            p.write_bytes(b"z" * p.stat().st_size)
                        return result
                    with mock.patch.object(archive_projection.shutil, "copy2", side_effect=mutate_after_producer_copy):
                        with self.assertRaisesRegex(archive_projection.ProjectionError,"digest mismatch"):
                            archive_projection.project(repo=fixture.repo,worktree=fixture.wt,slug="big",
                                base=fixture.base,head=fixture.base,spec_path=fixture.spec,
                                destination=fixture.dest,max_bytes=32768,max_file_bytes=8192)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def add_diagnostics(self):
        root = self.wt / "runs/big"
        self.script = root / "screen.py"
        self.script.write_text("# exact replay producer; CPU fixture\n")
        self.native = root / "dispatch_observer_v2.m"
        self.native.write_text("// exact native stream producer; CPU fixture\n")
        for p in (self.script, self.native):
            self.data["metadata_files"].append({"path": str(p.relative_to(self.wt)), "sha256": self.sha(p)})
        self.data["schema_version"] = 5
        self.data["artifacts"][0]["kind"] = "diagnostic_npz"
        binding = {"commit": self.base, "script_sha256": self.sha(self.script),
                   "observer_source_sha256": self.sha(self.native)}
        arrays = {str(i): {"shape": [1, 8], "dtype": "float32", "full_value_fp32_sha256": "a" * 64,
                          "nonfinite_count": 0, "host_owns_data": True} for i in range(128)}
        arm_payload = {"arm_index": 1, "observer_enabled": True, "binding": binding,
                       "warmup": [{"arrays": arrays, "latency_ms": 2.5, "top1_equal": True}],
                       "samples": [{"arrays": arrays, "latency_ms": 1.5, "top1_equal": True}],
                       "total_consumer_ms": 1.5, "finished": True}
        capture_payload = {"binding": binding, "records": [{"input": {"arrays": arrays, "offset": 3},
                           "output": {"arrays": arrays, "offset": 11}, "capture_latency_ms": 2.5}],
                           "answers": [{"case": "real-question", "text": "Complete original answer."}]}
        self.diagnostics = []
        for name, kind, payload in (("arm-01.json", "diagnostic_arm_json", arm_payload),
                                    ("capture.json", "diagnostic_capture_json", capture_payload),
                                    ("capture-partial.json", "diagnostic_capture_json", capture_payload),
                                    ("arm-01.log", "metal_dispatch_stream", None)):
            p = root / name
            if payload is not None:
                p.write_text(json.dumps(payload) + "\n")
                compact = copy.deepcopy(payload)
                if kind == "diagnostic_arm_json":
                    for phase in ("warmup", "samples"):
                        for row in compact[phase]:
                            del row["arrays"]
                else:
                    for row in compact["records"]:
                        for side in ("input", "output"):
                            del row[side]["arrays"]
            else:
                markers = ["OBSERVER INSTALLED FixtureContext", "PHASE_BEGIN samples", "CALL_BEGIN samples 0",
                           "CALL_END samples 0", "PHASE_END samples"]
                p.write_text("\n".join(markers[:3]) + "\n" +
                             "OBS_GROUPS 1 1 8 TG 32 1 4 PIPELINE gemv_fixture\n" * 512 +
                             "\n".join(markers[3:]) + "\n")
                arm = root / "arm-01.json"
                compact = {"arm_json_path": str(arm.relative_to(self.wt)), "arm_json_sha256": self.sha(arm),
                           "record_counts": {"OBS_GROUPS": 512}, "markers": markers}
            external = self.ext.parent / name
            shutil.copy2(p, external)
            summary = p.with_suffix(p.suffix + ".summary.json")
            summary.write_text(json.dumps({"schema_version": 1, "source_path": str(p.relative_to(self.wt)),
                                          "source_sha256": self.sha(p), "payload": compact}) + "\n")
            entry = {"kind": kind, "source_path": str(p.relative_to(self.wt)), "external_path": str(external),
                     "size_bytes": p.stat().st_size, "sha256": self.sha(p),
                     "source_code_path": str(self.script.relative_to(self.wt)), "source_code_sha256": self.sha(self.script),
                     "summary_path": str(summary.relative_to(self.wt)), "summary_sha256": self.sha(summary),
                     "producer": "exact retained replay and native producer source",
                     "reproduction": "CPU fixture; restore externally retained original by hash",
                     "reason": "large diagnostic records; all timings and answers retained"}
            if kind == "metal_dispatch_stream":
                entry.update(arm_json_path=str(arm.relative_to(self.wt)), arm_json_sha256=self.sha(arm),
                             observer_source_path=str(self.native.relative_to(self.wt)), observer_source_sha256=self.sha(self.native))
            self.data["artifacts"].append(entry)
            self.data["metadata_files"].append({"path": str(summary.relative_to(self.wt)), "sha256": self.sha(summary)})
            self.diagnostics.append(p)

    def rebind_diagnostic(self, index):
        entry = self.data["artifacts"][index]
        p = self.wt / entry["source_path"]
        shutil.copy2(p, entry["external_path"])
        entry.update(sha256=self.sha(p), size_bytes=p.stat().st_size)

    def test_v5_diagnostics_keep_timings_answers_producers_and_originals(self):
        self.add_diagnostics()
        self.seal()
        before = {p: self.sha(p) for p in self.diagnostics}
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        receipt = json.loads((self.dest / "EXTERNAL-RETENTION.json").read_text())
        self.assertEqual(receipt["schema_version"], 5)
        for entry in self.data["artifacts"][1:]:
            p = self.wt / entry["source_path"]
            self.assertEqual(self.sha(p), before[p])
            self.assertEqual(self.sha(Path(entry["external_path"])), before[p])
            self.assertFalse((self.dest / "evidence" / p.name).exists())
            summary = self.wt / entry["summary_path"]
            self.assertEqual((self.dest / "evidence" / summary.name).read_bytes(), summary.read_bytes())
        arm = json.loads((self.dest / "evidence/arm-01.json.summary.json").read_text())["payload"]
        self.assertEqual(arm["samples"], [{"latency_ms": 1.5, "top1_equal": True}])
        capture = json.loads((self.dest / "evidence/capture.json.summary.json").read_text())["payload"]
        self.assertEqual(capture["answers"][0]["text"], "Complete original answer.")
        for p in (self.script, self.native):
            self.assertEqual((self.dest / "evidence" / p.name).read_bytes(), p.read_bytes())
        self.assertIn("cleanup-task is blocked", result.stdout)
        self.assertEqual(self.git("rev-parse", "task/big"), self.base)

    def test_v5_diagnostic_bindings_fail_closed(self):
        def rename(f, index, name):
            entry = f.data["artifacts"][index]
            old = f.wt / entry["source_path"]
            new = old.parent / name
            new.parent.mkdir(parents=True, exist_ok=True)
            old.rename(new)
            entry["source_path"] = str(new.relative_to(f.wt))
        def edit_json(f, index, transform):
            p = f.wt / f.data["artifacts"][index]["source_path"]
            value = json.loads(p.read_text())
            transform(value)
            p.write_text(json.dumps(value))
            f.rebind_diagnostic(index)
        def change_summary(f, type_only=False):
            entry = f.data["artifacts"][1]
            p = f.wt / entry["summary_path"]
            value = json.loads(p.read_text())
            if type_only:
                value["payload"]["finished"] = 1
            else:
                value["payload"]["samples"][0]["latency_ms"] = 0.01
            p.write_text(json.dumps(value))
            entry["summary_sha256"] = f.sha(p)
            next(m for m in f.data["metadata_files"] if m["path"] == entry["summary_path"])["sha256"] = f.sha(p)
        mutations = {
            **{f"legacy schema {v}": lambda f, v=v: f.data.update(schema_version=v) for v in (1, 2, 3, 4)},
            "wrong kind": lambda f: f.data["artifacts"][1].update(kind="diagnostic_json"),
            "non-string kind": lambda f: f.data["artifacts"][1].update(kind={}),
            "missing kind": lambda f: f.data["artifacts"][1].pop("kind"),
            "gate filename": lambda f: rename(f, 1, "gate.json"),
            "review filename": lambda f: rename(f, 2, "review.json"),
            "arbitrary log": lambda f: rename(f, 4, "gate.log"),
            "unbounded arm number": lambda f: rename(f, 1, "arm-001.json"),
            "nested run file": lambda f: rename(f, 1, "nested/arm-01.json"),
            "evidence subtree": lambda f: rename(f, 1, "evidence/arm-01.json"),
            "traversal": lambda f: f.data["artifacts"][1].update(source_path="runs/big/../big/arm-01.json"),
            "arm as capture": lambda f: f.data["artifacts"][1].update(kind="diagnostic_capture_json"),
            "no metadata": lambda f: f.data.update(metadata_files=[]),
            "unbound summary": lambda f: f.data["metadata_files"].pop(),
            "unbound script": lambda f: f.data["metadata_files"].pop(1),
            "unbound observer": lambda f: f.data["metadata_files"].pop(2),
            "wrong producer hash": lambda f: f.data["artifacts"][1].update(source_code_sha256="b" * 64),
            "wrong summary hash": lambda f: f.data["artifacts"][1].update(summary_sha256="b" * 64),
            "wrong arm hash": lambda f: f.data["artifacts"][4].update(arm_json_sha256="b" * 64),
            "wrong native hash": lambda f: f.data["artifacts"][4].update(observer_source_sha256="b" * 64),
            "wrong raw hash": lambda f: f.data["artifacts"][1].update(sha256="b" * 64),
            "wrong raw size": lambda f: f.data["artifacts"][1].update(size_bytes=1),
            "missing external": lambda f: Path(f.data["artifacts"][1]["external_path"]).unlink(),
            "external tamper": lambda f: Path(f.data["artifacts"][2]["external_path"]).write_text("changed"),
            "source symlink": lambda f: (f.diagnostics[0].unlink(), f.diagnostics[0].symlink_to(f.data["artifacts"][1]["external_path"])),
            "moved candidate identity": lambda f: edit_json(f, 1, lambda d: d["binding"].update(commit="b" * 40)),
            "wrong producer identity": lambda f: edit_json(f, 1, lambda d: d["binding"].update(script_sha256="b" * 64)),
            "wrong arm identity": lambda f: edit_json(f, 1, lambda d: d.update(arm_index=2)),
            "boolean arm identity": lambda f: edit_json(f, 1, lambda d: d.update(arm_index=True)),
            "no capture records": lambda f: edit_json(f, 2, lambda d: d.update(records=[])),
            "arbitrary arrays": lambda f: edit_json(f, 1, lambda d: d["samples"][0].update(arrays={"gate": {"verdict": "PASS"}})),
            **{f"invalid descriptor {name}":
               lambda f, field=field, value=value: edit_json(f, 1,
                   lambda d: d["samples"][0]["arrays"]["0"].update({field: value}))
               for name, field, value in (
                   ("nested gate", "shape", {"gate": "FAIL", "latency_ms": 99}),
                   ("nested shape", "shape", [[1]]),
                   ("boolean dimension", "shape", [True]),
                   ("negative dimension", "shape", [-1]),
                   ("float dimension", "shape", [1.0]),
                   ("unbounded rank", "shape", [1] * 65),
                   ("dtype object", "dtype", {"gate": "FAIL"}),
                   ("dtype list", "dtype", ["float32"]),
                   ("unknown dtype", "dtype", "gate_FAIL"),
                   ("unbounded dtype", "dtype", "x" * 65),
                   ("digest object", "full_value_fp32_sha256", {"gate": "FAIL"}),
                   ("digest list", "full_value_fp32_sha256", ["a" * 64]),
                   ("digest uppercase", "full_value_fp32_sha256", "A" * 64),
                   ("digest length", "full_value_fp32_sha256", "a" * 63),
                   ("count object", "nonfinite_count", {"latency_ms": 99}),
                   ("count list", "nonfinite_count", [0]),
                   ("count boolean", "nonfinite_count", False),
                   ("count negative", "nonfinite_count", -1),
                   ("count float", "nonfinite_count", 0.0),
                   ("ownership object", "host_owns_data", {"gate": "FAIL"}),
                   ("ownership list", "host_owns_data", [True]),
                   ("ownership integer", "host_owns_data", 1),
               )},
            "modified compact timing": change_summary,
            "modified compact value type": lambda f: change_summary(f, type_only=True),
            "non-diagnostic stream output": lambda f: (f.diagnostics[3].write_text("GATE PASS\n"), f.rebind_diagnostic(4)),
            "duplicate raw binding": lambda f: f.data["artifacts"].append(dict(f.data["artifacts"][1])),
            "unbound large raw": lambda f: (f.diagnostics[0].parent / "arm-02.json").write_bytes(f.diagnostics[0].read_bytes()),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_diagnostics()
                    mutation(fixture)
                    fixture.seal()
                    result = fixture.archive()
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_v5_diagnostic_dependencies_rechecked_after_copy(self):
        import sys
        from unittest import mock
        from orchestrate import archive_intake
        with mock.patch.dict(sys.modules, {"archive_intake": archive_intake}):
            from orchestrate import archive_projection
        for which in ("source", "external", "script", "observer", "summary"):
            with self.subTest(which=which):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_diagnostics()
                    fixture.seal()
                    original_copy = archive_projection.shutil.copy2
                    changed = False
                    def change_after_copy(source, target):
                        nonlocal changed
                        result = original_copy(source, target)
                        if not changed:
                            entry = fixture.data["artifacts"][1]
                            victim = {"source": fixture.diagnostics[0], "external": Path(entry["external_path"]),
                                      "script": fixture.script, "observer": fixture.native,
                                      "summary": fixture.wt / entry["summary_path"]}[which]
                            victim.write_bytes(b"z" * victim.stat().st_size)
                            changed = True
                        return result
                    with mock.patch.object(archive_projection.shutil, "copy2", side_effect=change_after_copy):
                        with self.assertRaisesRegex(archive_projection.ProjectionError, "digest mismatch"):
                            archive_projection.project(repo=fixture.repo, worktree=fixture.wt, slug="big",
                                base=fixture.base, head=fixture.base, spec_path=fixture.spec,
                                destination=fixture.dest, max_bytes=32768, max_file_bytes=8192)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_v5_keeps_existing_typed_artifacts_supported(self):
        self.add_capture_buffer()
        self.add_observer()
        self.data["schema_version"] = 5
        self.seal()
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_v5_compact_summary_limit_unchanged(self):
        self.add_diagnostics()
        entry = self.data["artifacts"][2]
        raw = self.wt / entry["source_path"]
        summary = self.wt / entry["summary_path"]
        payload = json.loads(raw.read_text())
        compact = json.loads(summary.read_text())
        payload["answers"][0]["text"] = "x" * 8193
        compact["payload"]["answers"][0]["text"] = payload["answers"][0]["text"]
        raw.write_text(json.dumps(payload))
        self.rebind_diagnostic(2)
        compact["source_sha256"] = entry["sha256"]
        summary.write_text(json.dumps(compact))
        entry["summary_sha256"] = self.sha(summary)
        next(m for m in self.data["metadata_files"] if m["path"] == entry["summary_path"])["sha256"] = self.sha(summary)
        self.seal()
        result = self.archive()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("per-file archive limit", result.stderr)
        self.assertFalse(self.dest.exists())

    def test_unbound_large_file_still_rejected(self):
        result = self.archive(with_spec=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("exceeds per-file archive limit", result.stderr)
        self.assertFalse(self.dest.exists())

    def test_invalid_binding_fails_before_any_archive(self):
        mutations = {
            "external missing": lambda f: f.ext.unlink(),
            "external tamper": lambda f: f.ext.write_bytes(b"z" * f.raw.stat().st_size),
            "source tamper": lambda f: f.raw.write_bytes(b"z" * f.raw.stat().st_size),
            "duplicate": lambda f: f.data["artifacts"].append(dict(f.data["artifacts"][0])),
            "traversal": lambda f: f.data["artifacts"][0].update(source_path="runs/big/evidence/../evidence/raw.npz"),
            "outside Git": lambda f: f.data["artifacts"][0].update(external_path=str(f.raw)),
            "root escape": lambda f: f.data.update(external_root=str(f.root / "repo")),
            "not raw": lambda f: f.data["artifacts"][0].update(source_path="runs/big/evidence/gate.json"),
            "stale candidate": lambda f: f.data.update(candidate_commit="a" * 40),
            "stale task": lambda f: f.data.update(task_sha256="a" * 64),
            "metadata tamper": lambda f: f.small.write_text("changed"),
            "unlisted large": lambda f: (f.raw.parent / "unbound.npz").write_bytes(f.raw.read_bytes()),
            "blank producer": lambda f: f.data["artifacts"][0].update(producer=" "),
            "metadata duplicate": lambda f: f.data["metadata_files"].append(dict(f.data["metadata_files"][0])),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    mutation(fixture)
                    fixture.seal()
                    result = fixture.archive()
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_dirty_spec_rejected(self):
        self.spec.write_text(self.spec.read_text() + " ")
        self.assertNotEqual(self.archive().returncode, 0)
        self.assertFalse(self.dest.exists())

    def test_symlink_source_and_external_rejected(self):
        for which in ("source", "external", "external parent"):
            with self.subTest(which=which):
                # Keep the original bytes in a real location; the alias must fail.
                if which == "source":
                    self.raw.unlink()
                    self.raw.symlink_to(self.ext)
                elif which == "external":
                    self.raw.unlink(missing_ok=True)
                    self.raw.write_bytes(b"original tensor bytes" * 4096)
                    self.ext.unlink()
                    self.ext.symlink_to(self.raw)
                else:
                    self.ext.unlink()
                    self.ext.write_bytes(self.raw.read_bytes())
                    alias = self.root / "alias"
                    alias.symlink_to(self.ext.parent, target_is_directory=True)
                    self.data["artifacts"][0]["external_path"] = str(alias / self.ext.name)
                    self.seal()
                result = self.archive()
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.dest.exists())

    def test_selected_payload_limits_and_overlap_still_apply(self):
        self.small.write_bytes(b"x" * 8193)
        self.data["metadata_files"][0]["sha256"] = self.sha(self.small)
        self.seal()
        result = self.archive()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("per-file archive limit", result.stderr)
        self.assertFalse(self.dest.exists())

    def test_compact_archive_cannot_authorize_cleanup_of_raw_originals(self):
        from types import SimpleNamespace
        from unittest import mock
        from orchestrate.campaign import cleanup
        self.dest.mkdir(parents=True)
        (self.dest / "META.md").write_text("candidate receipt")
        (self.dest / "EXTERNAL-RETENTION.json").write_text('{"retain_local_originals":true}')
        state = SimpleNamespace(tasks={"big": {"merge": {"archived": True}}}, cleanup_policy="safe")
        before = self.sha(self.raw)
        with mock.patch.object(cleanup, "_git", side_effect=AssertionError("cleanup must not touch refs/worktree")):
            result = cleanup.cleanup_task(state, "big", repo=self.repo)
        self.assertEqual(result["status"], "blocked")
        self.assertIn("local originals", result["reason"])
        self.assertEqual(self.sha(self.raw), before)
        self.assertTrue(self.wt.exists())

    def add_capture(self):
        self.capture = self.raw.parent / "actual-layer0-attention.gputrace/231131F2A31A0D0D"
        self.capture.parent.mkdir()
        self.capture.write_bytes(b"opaque native capture" * 4096)
        self.capture_external = self.ext.parent / (self.sha(self.capture) + ".gputraceblob")
        shutil.copy2(self.capture, self.capture_external)
        self.capture_metadata = self.capture.parent / "metadata.json"
        self.capture_metadata.write_text('{"scope":"one real layer0 SDPA; not production GPU busy"}\n')
        self.data["schema_version"] = 2
        self.data["artifacts"][0]["kind"] = "diagnostic_npz"
        self.data["artifacts"].append({
            "kind": "metal_capture_blob", "source_path": str(self.capture.relative_to(self.wt)),
            "external_path": str(self.capture_external), "size_bytes": self.capture.stat().st_size,
            "sha256": self.sha(self.capture), "producer": "bounded public MLX Metal capture fixture",
            "reproduction": "restore exact blob at original bundle path beside retained metadata",
            "reason": "opaque native diagnostic; no physical attribution claim",
        })
        self.data["metadata_files"].append({"path": str(self.capture_metadata.relative_to(self.wt)),
                                             "sha256": self.sha(self.capture_metadata)})
        self.seal()

    def test_v2_typed_capture_retention_keeps_metadata_and_all_originals(self):
        self.add_capture()
        before = self.capture.read_bytes()
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.capture.read_bytes(), before)
        self.assertEqual(self.capture_external.read_bytes(), before)
        self.assertFalse((self.dest / "evidence/evidence/actual-layer0-attention.gputrace/231131F2A31A0D0D").exists())
        self.assertEqual((self.dest / "evidence/evidence/actual-layer0-attention.gputrace/metadata.json").read_bytes(), self.capture_metadata.read_bytes())
        receipt = json.loads((self.dest / "EXTERNAL-RETENTION.json").read_text())
        self.assertEqual([x["kind"] for x in receipt["external_artifacts"]], ["diagnostic_npz", "metal_capture_blob"])
        self.assertEqual(receipt["schema_version"], 2)
        self.assertIn("local raw evidence originals, task ref and worktree must remain intact", result.stdout)
        self.assertNotIn("git worktree remove", result.stdout)

    def test_capture_kinds_and_paths_fail_closed(self):
        mutations = {
            "v1 cannot gain capture support": lambda f: f.data.update(schema_version=1),
            "missing kind": lambda f: f.data["artifacts"][1].pop("kind"),
            "unknown kind": lambda f: f.data["artifacts"][1].update(kind="arbitrary_blob"),
            "non-string kind": lambda f: f.data["artifacts"][1].update(kind={}),
            "boolean schema": lambda f: f.data.update(schema_version=True),
            "tensor labelled capture": lambda f: f.data["artifacts"][0].update(kind="metal_capture_blob"),
            "capture labelled tensor": lambda f: f.data["artifacts"][1].update(kind="diagnostic_npz"),
            "text labelled capture": lambda f: f.data["artifacts"][1].update(source_path="runs/big/evidence/gate.json"),
            "capture metadata labelled raw": lambda f: f.data["artifacts"][1].update(source_path=str(f.capture_metadata.relative_to(f.wt))),
            "source tamper": lambda f: f.capture.write_bytes(b"z" * f.capture.stat().st_size),
            "external tamper": lambda f: f.capture_external.write_bytes(b"z" * f.capture.stat().st_size),
            "missing external": lambda f: f.capture_external.unlink(),
            "duplicate capture": lambda f: f.data["artifacts"].append(dict(f.data["artifacts"][1])),
            "symlink source": lambda f: (f.capture.unlink(), f.capture.symlink_to(f.capture_external)),
            "symlink external": lambda f: (f.capture_external.unlink(), f.capture_external.symlink_to(f.capture)),
            "unbound capture": lambda f: (f.capture.parent / "AAAAAAAAAAAAAAAA").write_bytes(f.capture.read_bytes()),
            "metadata tamper": lambda f: f.capture_metadata.write_text("changed"),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_capture()
                    mutation(fixture)
                    fixture.seal()
                    result = fixture.archive()
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_capture_copies_are_rechecked_after_compact_copy(self):
        import sys
        from unittest import mock
        from orchestrate import archive_intake
        with mock.patch.dict(sys.modules, {"archive_intake": archive_intake}):
            from orchestrate import archive_projection
        for which in ("source", "external"):
            with self.subTest(which=which):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_capture()
                    original_copy = archive_projection.shutil.copy2
                    changed = False
                    def change_after_copy(source, target):
                        nonlocal changed
                        result = original_copy(source, target)
                        if not changed:
                            victim = fixture.capture if which == "source" else fixture.capture_external
                            victim.write_bytes(b"z" * victim.stat().st_size)
                            changed = True
                        return result
                    with mock.patch.object(archive_projection.shutil, "copy2", side_effect=change_after_copy):
                        with self.assertRaisesRegex(archive_projection.ProjectionError, "digest mismatch"):
                            archive_projection.project(repo=fixture.repo, worktree=fixture.wt,
                                slug="big", base=fixture.base, head=fixture.base,
                                spec_path=fixture.spec, destination=fixture.dest,
                                max_bytes=32768, max_file_bytes=8192)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def add_capture_buffer(self):
        self.add_capture()
        self.buffer = self.capture.parent / "MTLBuffer-1280-0"
        self.buffer.write_bytes(b"live captured BF16 resource" * 4096)
        self.buffer_external = self.ext.parent / (self.sha(self.buffer) + ".mtlbuffer")
        shutil.copy2(self.buffer, self.buffer_external)
        self.sidecar = self.capture.parent / "device-resources-0x1234"
        self.sidecar.write_bytes(b"native resource table")
        self.data["schema_version"] = 3
        self.data["artifacts"].append({
            "kind": "metal_capture_buffer", "source_path": str(self.buffer.relative_to(self.wt)),
            "external_path": str(self.buffer_external), "size_bytes": self.buffer.stat().st_size,
            "sha256": self.sha(self.buffer), "producer": "bounded native capture fixture",
            "reproduction": "restore snapshot at exact bundle path with retained resource sidecars",
            "reason": "failed diagnostic retains live resource snapshots; not lowering proof",
        })
        self.seal()

    def test_v3_buffer_snapshot_keeps_sidecars_originals_and_cleanup_block(self):
        self.add_capture_buffer()
        before = [self.sha(p) for p in (self.raw, self.capture, self.buffer)]
        result = self.archive()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        receipt = json.loads((self.dest / "EXTERNAL-RETENTION.json").read_text())
        self.assertEqual(receipt["schema_version"], 3)
        self.assertEqual([x["kind"] for x in receipt["external_artifacts"]],
                         ["diagnostic_npz", "metal_capture_blob", "metal_capture_buffer"])
        self.assertEqual(receipt["external_bytes"], sum(p.stat().st_size for p in
                                                      (self.raw, self.capture, self.buffer)))
        self.assertEqual([self.sha(p) for p in (self.raw, self.capture, self.buffer)], before)
        self.assertEqual([self.sha(p) for p in (self.ext, self.capture_external, self.buffer_external)], before)
        self.assertFalse((self.dest / "evidence/evidence" / self.buffer.parent.name / self.buffer.name).exists())
        for p in (self.capture_metadata, self.sidecar):
            self.assertEqual((self.dest / "evidence/evidence" / p.parent.name / p.name).read_bytes(), p.read_bytes())
        self.assertIn("local raw evidence originals, task ref and worktree must remain intact", result.stdout)
        self.assertNotIn("git worktree remove", result.stdout)
        from types import SimpleNamespace
        from unittest import mock
        from orchestrate.campaign import cleanup
        state = SimpleNamespace(tasks={"big": {"merge": {"archived": True}}}, cleanup_policy="safe")
        with mock.patch.object(cleanup, "_git", side_effect=AssertionError("must retain originals/ref")):
            self.assertEqual(cleanup.cleanup_task(state, "big", repo=self.repo)["status"], "blocked")

    def test_buffer_snapshots_fail_closed_and_cannot_hide_sidecars(self):
        def rename_buffer(f, name):
            target = f.buffer.with_name(name)
            f.buffer.rename(target)
            f.data["artifacts"][2]["source_path"] = str(target.relative_to(f.wt))
        def move_buffer(f, target):
            target.parent.mkdir(parents=True, exist_ok=True)
            f.buffer.rename(target)
            f.data["artifacts"][2]["source_path"] = str(target.relative_to(f.wt))
        mutations = {
            "schema2 rejects buffer kind": lambda f: f.data.update(schema_version=2),
            "missing type": lambda f: f.data["artifacts"][2].pop("kind"),
            "buffer labelled library": lambda f: f.data["artifacts"][2].update(kind="metal_capture_blob"),
            "library labelled buffer": lambda f: f.data["artifacts"][1].update(kind="metal_capture_buffer"),
            "sidecar labelled buffer": lambda f: f.data["artifacts"][2].update(source_path=str(f.sidecar.relative_to(f.wt))),
            "wrong case": lambda f: rename_buffer(f, "mtlbuffer-1280-0"),
            "extra suffix": lambda f: rename_buffer(f, "MTLBuffer-1280-0.json"),
            "negative id": lambda f: rename_buffer(f, "MTLBuffer--1-0"),
            "noncanonical id": lambda f: rename_buffer(f, "MTLBuffer-01280-0"),
            "nested resource": lambda f: move_buffer(f, f.buffer.parent / "nested" / f.buffer.name),
            "outside capture": lambda f: move_buffer(f, f.raw.parent / f.buffer.name),
            "wrong bundle suffix": lambda f: move_buffer(f, f.raw.parent / "capture.trace" / f.buffer.name),
            "traversal": lambda f: f.data["artifacts"][2].update(source_path="runs/big/evidence/../evidence/actual-layer0-attention.gputrace/MTLBuffer-1280-0"),
            "missing snapshot": lambda f: f.buffer.unlink(),
            "missing copy": lambda f: f.buffer_external.unlink(),
            "source changed": lambda f: f.buffer.write_bytes(b"z" * f.buffer.stat().st_size),
            "copy changed": lambda f: f.buffer_external.write_bytes(b"z" * f.buffer.stat().st_size),
            "duplicate buffer": lambda f: f.data["artifacts"].append(dict(f.data["artifacts"][2])),
            "source symlink": lambda f: (f.buffer.unlink(), f.buffer.symlink_to(f.buffer_external)),
            "copy symlink": lambda f: (f.buffer_external.unlink(), f.buffer_external.symlink_to(f.buffer)),
            "unbound large snapshot": lambda f: (f.buffer.parent / "MTLBuffer-9-0").write_bytes(f.buffer.read_bytes()),
            "sidecar limit unchanged": lambda f: f.sidecar.write_bytes(b"x" * 8193),
        }
        for name, mutation in mutations.items():
            with self.subTest(name=name):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_capture_buffer()
                    mutation(fixture)
                    fixture.seal()
                    result = fixture.archive()
                    self.assertNotEqual(result.returncode, 0, result.stdout)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()

    def test_buffer_snapshot_bytes_rechecked_after_compact_copy(self):
        import sys
        from unittest import mock
        from orchestrate import archive_intake
        with mock.patch.dict(sys.modules, {"archive_intake": archive_intake}):
            from orchestrate import archive_projection
        for which in ("source", "external"):
            with self.subTest(which=which):
                fixture = ArchiveProjectionTests()
                fixture.setUp()
                try:
                    fixture.add_capture_buffer()
                    copy = archive_projection.shutil.copy2
                    changed = False
                    def change_after_copy(source, target):
                        nonlocal changed
                        result = copy(source, target)
                        if not changed:
                            p = fixture.buffer if which == "source" else fixture.buffer_external
                            p.write_bytes(b"z" * p.stat().st_size)
                            changed = True
                        return result
                    with mock.patch.object(archive_projection.shutil, "copy2", side_effect=change_after_copy):
                        with self.assertRaisesRegex(archive_projection.ProjectionError, "digest mismatch"):
                            archive_projection.project(repo=fixture.repo, worktree=fixture.wt,
                                slug="big", base=fixture.base, head=fixture.base,
                                spec_path=fixture.spec, destination=fixture.dest,
                                max_bytes=32768, max_file_bytes=8192)
                    self.assertFalse(fixture.dest.exists())
                finally:
                    fixture.doCleanups()
