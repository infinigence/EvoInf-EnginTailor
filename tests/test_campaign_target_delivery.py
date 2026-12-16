"""Publication and execution contracts without a device or live agent."""
import hashlib
import os
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys
import signal
import time
from unittest import mock

import pytest

from orchestrate import target_entry
from orchestrate.campaign import state, target_publish as pub, target_qualify as qual

_REAL_POPEN = subprocess.Popen


@pytest.mark.parametrize("command", ["qualify-target", "deliver-target"])
def test_qualification_receives_the_same_inputs_from_both_commands(command, tmp_path):
    from orchestrate.campaign import cli

    argv = [
        command, "--name", "example", "--snapshot", str(tmp_path),
        "--draft-snapshot", "draft", "--semantic-review", "semantic.json",
        "--benchmark-review", "benchmark.json", "--resume-receipt", "receipt.json",
        "--deadline", "2030-01-01T12:00:00Z",
    ]
    if command == "deliver-target":
        argv.extend(["--spec", "spec.json", "--qualification-task", "final"])
    with (
        mock.patch.object(state, "load", return_value=state.CampaignState("example")),
        mock.patch.object(cli._promotion, "promote"),
        mock.patch.object(pub, "publish"),
        mock.patch.object(qual, "qualify") as qualify,
    ):
        assert cli.main(argv) == 0
    qualify.assert_called_once_with(
        "example", repo=cli.REPO, snapshot=tmp_path.resolve(), timeout=1800,
        review_path="semantic.json", auxiliary_snapshot="draft",
        benchmark_review_path="benchmark.json", resume_receipt="receipt.json",
        deadline="2030-01-01T12:00:00Z",
    )


def forbid_public_model_commands(argv, *args, **kwargs):
    assert "run.py" not in argv, "review resume must not rerun public model commands"
    return _REAL_POPEN(argv, *args, **kwargs)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


@pytest.fixture
def delivery(tmp_path, monkeypatch):
    # CPU fake adapters must never queue behind an actual campaign model run.
    monkeypatch.setenv("ENGINETAILOR_ACCELERATOR_LOCK", str(tmp_path / "device.lock"))
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    git(repo, "config", "user.name", "Test")
    git(repo, "config", "user.email", "test@example.com")
    source = Path(__file__).resolve().parents[1]
    (repo / "orchestrate").mkdir()
    for name in ("target_entry.py", "lock_run.py"):
        shutil.copyfile(source / "orchestrate" / name, repo / "orchestrate" / name)
    (repo / "orchestrate/__init__.py").write_text("")
    (repo / "requirements.lock").write_text("")
    (repo / "LICENSE").write_text("Test fixture license\n")
    (repo / "CONTRIBUTING.md").write_text("Open an issue before work. Record Blocks and Blocked by.\n")
    (repo / "orchestrate/fake.py").write_text('''import json, os, sys
from pathlib import Path
action=sys.argv[1]
spec=json.loads(Path(os.environ['ENGINETAILOR_TARGET_SPEC']).read_text())
if action=='infer':
    questions=json.loads(Path(sys.argv[sys.argv.index('--questions')+1]).read_text())
    answers=[dict(id=c['id'],prompt_token_ids=[1],token_ids=[2],text='answer',raw_text='answer',finish_reason='eos') for c in questions['cases']]
    Path(sys.argv[sys.argv.index('--output')+1]).write_text(json.dumps(dict(snapshot_sha256='weights',generation=spec['delivery']['generation'],answers=answers)))
else:
    print(dict(check='CHECK_JSON {}',gate='GATE PASS',control='CONTROL PASS',bench='BENCHMARK_JSON {}')[action])
''')
    ref = repo / "campaigns/demo/original-output"
    ref.mkdir(parents=True)
    generation = {"max_new_tokens": 160, "max_context": 2048}
    answer = dict(id="one", prompt_token_ids=[1], token_ids=[2], text="answer", raw_text="answer", finish_reason="eos")
    (ref / "original.json").write_text(json.dumps(dict(snapshot_sha256="weights", answers=[answer])))
    (ref / "request.json").write_text(json.dumps(dict(generation=generation)))
    (ref / "suite.json").write_text(json.dumps(dict(cases=[dict(id="one", question="A real question?")])))
    (ref / "receipt.json").write_text(json.dumps(dict(status="completed", kind="reference", artifacts={p.name:qual.digest(p) for p in ref.iterdir()})))
    spec = dict(schema_version=3, branch="target/demo", selected_variant="accepted", selection_argument="--variant",
                common_runtime_files=["orchestrate/__init__.py", "orchestrate/lock_run.py"],
                overlay_files=["requirements.lock", "LICENSE"], generated_source_overrides=[])
    for key, action in (("gate_command", "gate"), ("control_command", "control"), ("benchmark_command", "bench")):
        spec[key] = f"python -m orchestrate.fake {action} --variant=accepted"
    spec["delivery"] = dict(schema_version=1, python=f"{sys.version_info.major}.{sys.version_info.minor}", requirements="requirements.lock",
                            tools=["orchestrate/fake.py"], commands={a:["{python}","-m","orchestrate.fake",a] for a in ("check","infer")},
                            resource=dict(kind="lock",lock=str(tmp_path/"device.lock")), hardware={},checkpoint={}, generation=generation,
                            semantic_reference="campaigns/demo/original-output",semantic_receipt_sha256=qual.digest(ref/"receipt.json"),
                            validators=dict(check="CHECK_JSON ",gate="GATE PASS",control="CONTROL PASS",bench="BENCHMARK_JSON "),example_prompt="A real question?")
    path = repo / "spec.json"
    path.write_text(json.dumps(spec))
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "reviewed source and delivery")
    head = git(repo, "rev-parse", "HEAD")
    st = state.CampaignState("demo")
    st.lifecycle_policy_version = 1
    st.target_identity = dict(id="demo",model="model",hardware="hardware",workload="workload")
    st.target_branch = "target/demo"
    st.substrate_ref = "main"
    st.substrate_commit = head
    st.substrate_kind = "existing_target"
    st.integration_branch = "campaign/demo"
    st.integration_worktree = str(tmp_path / "integration")
    st.integration_head = head
    st.cleanup_policy = "safe"
    st.promotion = dict(status="promoted",main_commit=head,base_commit=head)
    monkeypatch.setattr(state, "REPO", repo)
    monkeypatch.setattr(state, "CAMPAIGNS_DIR", repo / "campaigns")
    state.save(st)
    return repo, path, spec


@pytest.mark.parametrize("bounded", [False, True])
def test_publication_then_real_interface_qualification_registers_exact_commit(delivery, bounded):
    repo, path, spec = delivery
    result = pub.publish("demo", repo=repo, spec_path=path)
    commit = result["target_commit"]
    assert git(repo, "show", f"{commit}:CONTRIBUTING.md") == (repo / "CONTRIBUTING.md").read_text().strip()
    before = git(repo,"rev-parse","target/demo")
    deadline=(dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=60)).isoformat() if bounded else None
    note = qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=30,deadline=deadline)
    assert note["target_commit"] == before == git(repo,"rev-parse","target/demo")
    assert note["status"] == "hardware_qualified"
    assert state.load("demo").promotion["publication_status"] == "hardware_qualified"
    stored = json.loads(git(repo,"notes","--ref=enginetailor-target-qualification","show",commit))
    assert stored == note
    assert qual.digest(repo/note["receipt"]) == note["receipt_sha256"]
    receipt = json.loads((repo/note["receipt"]).read_text())
    assert set(receipt["commands"]) == {"verify-source","check","gate","control","bench","infer"}
    assert all(row["returncode"]==0 for row in receipt["commands"].values())
    assert ("deadline_utc" in receipt) is bounded


@pytest.mark.parametrize("deadline", ["yesterday", "2026-10-05T20:00:00", "2000-01-01T00:00:00Z"])
def test_invalid_or_expired_qualification_deadline_preserves_state_refs_and_evidence(delivery, deadline):
    repo,path,spec=delivery
    pub.publish("demo",repo=repo,spec_path=path)
    before=state.state_path("demo").read_bytes()
    refs=git(repo,"show-ref")
    with pytest.raises(pub.PublishError,match="deadline"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",deadline=deadline)
    assert state.state_path("demo").read_bytes()==before and git(repo,"show-ref")==refs
    assert not (repo/"campaigns/demo/delivery-qualification").exists()


def test_qualification_absolute_deadline_clips_command_and_keeps_failed_receipt(delivery):
    repo,path,spec=delivery
    adapter=repo/"orchestrate/fake.py"
    # This is an actual public entry under lock_run, not a mocked Popen: the
    # sleeping CPU adapter represents an unfinished bounded hardware command.
    adapter.write_text(adapter.read_text().replace("action=sys.argv[1]",
        "action=sys.argv[1]\nif action=='check':\n    import time\n    time.sleep(60)"))
    git(repo,"add","orchestrate/fake.py");git(repo,"commit","-qm","bounded fake command")
    st=state.load("demo");st.promotion["main_commit"]=git(repo,"rev-parse","HEAD");state.save(st)
    pub.publish("demo",repo=repo,spec_path=path)
    deadline=dt.datetime.now(dt.timezone.utc)+dt.timedelta(seconds=17)
    with pytest.raises(subprocess.TimeoutExpired):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=60,deadline=deadline.isoformat())
    st=state.load("demo")
    assert st.promotion["publication_status"]=="published_pending_hardware_requalification"
    receipt_path=next((repo/"campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    receipt=json.loads(receipt_path.read_text())
    assert receipt["status"]=="failed" and set(receipt["commands"])=={"verify-source","check"}
    assert receipt["commands"]["check"]["timed_out"] and receipt["commands"]["check"]["effective_timeout_seconds"]<2
    assert dt.datetime.fromisoformat(receipt["finished_at"])<=deadline
    assert not _device_lock_held(Path(spec["delivery"]["resource"]["lock"]))


def _device_lock_held(path):
    import fcntl
    with path.open("a") as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        fcntl.flock(stream,fcntl.LOCK_UN)
        return False
    pub.publish("demo", repo=repo, spec_path=path)
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    assert "hardware_qualification" not in state.load("demo").promotion


def test_stale_reference_never_runs_target(delivery):
    repo,path,spec=delivery
    pub.publish("demo",repo=repo,spec_path=path)
    (repo/spec["delivery"]["semantic_reference"]/"original.json").write_text("{}")
    with pytest.raises(pub.PublishError,match="artifact changed"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights")
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


def test_cpu_prepare_does_not_acquire_a_device_or_require_weights(delivery, tmp_path):
    repo, path, spec = delivery
    spec["delivery"]["commands"]["prepare"] = ["{python}", "-c", "import os; assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'; print('PREPARED')"]
    path.write_text(json.dumps(spec))
    pub.publish("demo", repo=repo, spec_path=path)
    checkout = tmp_path / "prepared"
    git(repo, "worktree", "add", "--detach", str(checkout), "target/demo")
    try:
        result = subprocess.run([sys.executable, "run.py", "prepare"], cwd=checkout, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "PREPARED"
    finally:
        git(repo, "worktree", "remove", "--force", str(checkout))


def test_delivery_command_composes_existing_authorities_and_stops_on_red(delivery, monkeypatch):
    from orchestrate.campaign import cli
    repo, path, spec = delivery
    monkeypatch.setattr(cli, "REPO", repo)
    st = state.load("demo")
    st.promotion["qualification_task"] = "final-check"
    state.save(st)
    args = cli.build_parser().parse_args(["deliver-target", "--name", "demo", "--qualification-task", "final-check",
                                          "--spec", str(path), "--snapshot", str(repo / "weights")])
    with mock.patch.object(cli._target_publish, "publish", side_effect=pub.PublishError("bad closure")), \
         mock.patch("orchestrate.campaign.target_qualify.qualify") as qualification:
        assert cli.cmd_deliver_target(args) == 1
        qualification.assert_not_called()
    assert cli.cmd_deliver_target(args) == 0
    assert state.load("demo").promotion["publication_status"] == "hardware_qualified"


def test_failed_control_cannot_register_qualification_even_with_pass_text(delivery):
    repo,path,spec=delivery
    adapter=repo/"orchestrate/fake.py"
    adapter.write_text(adapter.read_text()+"\nif action=='control': sys.exit(2)\n")
    git(repo,"add","orchestrate/fake.py")
    git(repo,"commit","-qm","failing control fixture")
    result=pub.publish("demo",repo=repo,spec_path=path)
    with pytest.raises(pub.PublishError,match="control failed"):
        qual.qualify("demo",repo=repo,snapshot=repo/"weights",timeout=30)
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    note=subprocess.run(["git","-C",str(repo),"notes","--ref=enginetailor-target-qualification","show",result["target_commit"]],capture_output=True)
    assert note.returncode != 0
    receipts=list((repo/"campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    assert len(receipts)==1 and json.loads(receipts[0].read_text())["status"]=="failed"


def test_interrupted_qualification_retains_source_bound_failure_and_no_note(delivery, monkeypatch):
    repo, path, spec = delivery
    result = pub.publish("demo", repo=repo, spec_path=path)
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt("fixture cancellation")
    monkeypatch.setattr(qual, "_observe_command", interrupt)
    with pytest.raises(KeyboardInterrupt):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30)
    receipts = list((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    receipt = json.loads(receipts[0].read_text())
    assert receipt["status"] == "failed" and receipt["failure"]["type"] == "KeyboardInterrupt"
    assert receipt["target_commit"] == result["target_commit"]
    assert receipt["source_commit"] == git(repo, "rev-parse", "main")
    assert "receipt.json" not in receipt["artifacts"]
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"
    assert subprocess.run(["git", "-C", str(repo), "notes", "--ref=enginetailor-target-qualification", "show", result["target_commit"]], capture_output=True).returncode != 0
    assert len(git(repo, "worktree", "list", "--porcelain").split("worktree ")) == 2


def test_atomic_receipt_failure_preserves_previous_complete_record(tmp_path, monkeypatch):
    path = tmp_path / "receipt.json"
    qual._save_receipt(path, {"status": "failed", "target_commit": "original"})
    before = path.read_bytes()
    def fail(*args):
        raise OSError("fixture disk error before replace")
    monkeypatch.setattr(qual.os, "replace", fail)
    with pytest.raises(OSError):
        qual._save_receipt(path, {"status": "PASS"})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("cancel", ["timeout", "SIGTERM"])
@pytest.mark.parametrize("detached", [False, True])
def test_observed_command_reaps_process_group_and_records_cancellation(tmp_path, cancel, detached):
    child = tmp_path / "child.py"
    child.write_text('''import os, signal, subprocess, sys, time
from pathlib import Path
grandchild=subprocess.Popen([sys.executable,'-c','import signal,time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)'])
Path(sys.argv[1]).write_text(str(os.getpid())+' '+str(grandchild.pid))
time.sleep(60)
''')
    if detached:
        child.write_text(child.read_text().replace("time.sleep(60)'])", "time.sleep(60)'], start_new_session=True)"))
    driver = tmp_path / "driver.py"
    driver.write_text('''import sys
from pathlib import Path
from orchestrate.campaign.target_qualify import _observe_command
p=Path(sys.argv[1]); receipt={'status':'failed','target_commit':'exact-fixture-source','commands':{}}
_observe_command([sys.executable,str(p/'child.py'),str(p/'pids')],checkout=p,log_path=p/'gate.log',timeout=float(sys.argv[2]),receipt=receipt,action='gate',receipt_path=p/'receipt.json')
''')
    parent = subprocess.Popen([sys.executable, str(driver), str(tmp_path), "0.7" if cancel == "timeout" else "30"], cwd=Path(__file__).resolve().parents[1], env=dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1])), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        until = time.monotonic() + 10
        while not (tmp_path / "pids").exists() and parent.poll() is None and time.monotonic() < until:
            time.sleep(.02)
        assert (tmp_path / "pids").is_file(), parent.communicate(timeout=5)
        if cancel != "timeout":
            os.kill(parent.pid, getattr(signal, cancel))
        stdout, stderr = parent.communicate(timeout=20)
        assert parent.returncode != 0, (stdout, stderr)
        receipt = json.loads((tmp_path / "receipt.json").read_text())
        row = receipt["commands"]["gate"]
        child_pid, descendant = map(int, (tmp_path / "pids").read_text().split())
        assert row["pid"] == child_pid and row["returncode"] is not None
        assert row["status"] == ("failed" if cancel == "timeout" else "interrupted")
        assert receipt["status"] == "failed" and receipt["target_commit"] == "exact-fixture-source"
        for pid in (child_pid, descendant):
            result = subprocess.run(["ps", "-p", str(pid), "-o", "stat="], capture_output=True, text=True)
            assert not result.stdout.strip() or result.stdout.strip().startswith("Z"), (pid, result.stdout)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


def test_signal_handlers_restored_after_observation(tmp_path):
    previous = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    receipt = {"status": "failed", "commands": {}}
    code = qual._observe_command([sys.executable, "-c", "print('ok')"], checkout=tmp_path, log_path=tmp_path / "gate.log", timeout=10, receipt=receipt, action="gate", receipt_path=tmp_path / "receipt.json")
    assert code == 0 and receipt["commands"]["gate"]["status"] == "completed"
    assert previous == {sig: signal.getsignal(sig) for sig in previous}


@pytest.mark.parametrize("mutation", ["selection","lock","license","override","validator"])
def test_incomplete_or_unsafe_delivery_rejected(delivery,mutation):
    repo,path,spec=delivery
    if mutation=="selection": spec["gate_command"] += " --variant=other"
    if mutation=="lock": spec["delivery"]["resource"]["kind"]="unmanaged"
    if mutation=="license": spec["overlay_files"].remove("LICENSE")
    if mutation=="override": spec["generated_source_overrides"]=["model.py"]
    if mutation=="validator": spec["delivery"]["validators"]["gate"]=""
    path.write_text(json.dumps(spec))
    with pytest.raises(pub.PublishError): pub.publish("demo",repo=repo,spec_path=path)
    assert not git(repo,"branch","--list","target/demo")


def test_generated_interface_rejects_variant_override_and_modified_source(delivery,tmp_path):
    repo,path,spec=delivery
    result=pub.publish("demo",repo=repo,spec_path=path)
    checkout=tmp_path/"target"
    git(repo,"worktree","add","--detach",str(checkout),result["target_commit"])
    try:
        result=subprocess.run([sys.executable,"run.py","infer","--variant=other"],cwd=checkout,capture_output=True,text=True)
        assert result.returncode != 0
        (checkout/"orchestrate/fake.py").write_text("print('wrong')")
        with pytest.raises(ValueError,match="file changed"): target_entry.verify(checkout)
    finally: git(repo,"worktree","remove","--force",str(checkout))


def test_changed_answers_need_complete_bound_agent_review(delivery):
    repo,path,spec=delivery
    reference=repo/spec["delivery"]["semantic_reference"]
    original=json.loads((reference/"original.json").read_text())
    candidate=dict(**original,generation=spec["delivery"]["generation"])
    candidate["answers"][0]["text"]="Equivalent wording"
    pending=qual.semantic_review(reference,candidate)
    assert pending["status"]=="review_required"
    review=dict(pairs_sha256=pending["pairs_sha256"],reviewer="agent",cases=[dict(id="one",verdict="equivalent",reason="Same complete answer with different wording.")])
    assert qual.semantic_review(reference,candidate,review)["status"]=="PASS"
    review["cases"][0]["verdict"]="uncertain"
    with pytest.raises(pub.PublishError,match="uncertainty"): qual.semantic_review(reference,candidate,review)


@pytest.fixture
def public_realqa(delivery):
    repo, path, spec = delivery
    ref = repo / spec["delivery"]["semantic_reference"]
    generation = dict(max_new_tokens=160, max_context=2048, sampling="greedy", thinking=False,
                      stop="checkpoint EOS or token budget")
    cases = [dict(id=f"case{i}", question=f"Real question {i}?", language="en" if i % 2 else "zh",
                  category=f"category{i % 4}") for i in range(16)]
    answers = [dict(id=c["id"], prompt_token_ids=[i + 1], token_ids=[2, 4, 3] if i % 2 else [2, 3], text="answer",
                    raw_text="answer<EOS>", finish_reason="eos") for i, c in enumerate(cases)]
    inputs = dict(generation=generation, eos_token_ids=[3],
                  cases=[dict(id=a["id"], prompt_token_ids=a["prompt_token_ids"]) for a in answers])
    protocol = dict(schema="enginetailor.public_realqa_protocol.v2", resource_policy="host-swap-telemetry-v1; valid nonnegative nondecreasing counters; allocator peak<=16GiB", quartets=["ABBA" if i % 2 == 0 else "BAAB" for i in range(10)])
    for name, value in (("suite.json", dict(cases=cases)), ("inputs.json", inputs),
                        ("original.json", dict(snapshot_sha256="weights", answers=answers)),
                        ("request.json", dict(generation=generation))):
        (ref / name).write_text(json.dumps(value))
    (ref / "receipt.json").write_text(json.dumps(dict(status="completed", kind="reference",
        artifacts={p.name: qual.digest(p) for p in ref.iterdir() if p.name != "receipt.json"})))
    spec["delivery"].update(generation=generation, checkpoint=dict(manifest_sha256="weights"),
        semantic_receipt_sha256=qual.digest(ref / "receipt.json"), qualification_review=dict(
            schema="enginetailor.public_realqa_review.v1", selected_api="Session.prefill_top1/decode_top1",
            suite_sha256=qual.digest(ref / "suite.json"), inputs_sha256=qual._realqa_hash(inputs),
            protocol_sha256=qual._realqa_hash(protocol)))
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text('''import hashlib, json, math, os, statistics, sys
from pathlib import Path
def h(obj): return hashlib.sha256(json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,obj): p.write_text(json.dumps(obj))
specpath=Path(os.environ['ENGINETAILOR_TARGET_SPEC']); spec=json.loads(specpath.read_text()); d=spec['delivery']; opt=d['qualification_review']
environment={'hardware':d['hardware'],'python':sys.version.split()[0],'packages':{'mlx':'0.31.2','mlx-lm':'0.31.3'}}
identity={k:opt[k] for k in ('suite_sha256','inputs_sha256','protocol_sha256','selected_api')}
identity.update(source_commit=spec['source_commit'],delivery_source_commit=spec['delivery_source_commit'],selected_variant=spec['selected_variant'],snapshot_sha256='weights',manifest_sha256=digest(specpath.parent/'target-manifest.json'),environment_sha256=h(environment),environment=environment)
cases=[dict(id=f'case{i}',question=f'Real question {i}?',language='en' if i%2 else 'zh',category=f'category{i%4}') for i in range(16)]
answers=[dict(id=c['id'],prompt_token_ids=[i+1],token_ids=[2,4,3] if i%2 else [2,3],text='answer',raw_text='answer<EOS>',finish_reason='eos') for i,c in enumerate(cases)]
action=sys.argv[1]
if action=='infer':
    save(Path(sys.argv[sys.argv.index('--output')+1]),dict(**identity,generation=d['generation'],answers=answers))
elif action=='bench':
    parent=Path(os.environ['ENGINETAILOR_TARGET_EVIDENCE_DIR']); out=parent/'public-realqa-bench'; out.mkdir(parents=True)
    inputs=dict(generation=d['generation'],eos_token_ids=[3],cases=[dict(id=a['id'],prompt_token_ids=a['prompt_token_ids']) for a in answers])
    protocol=dict(schema='enginetailor.public_realqa_protocol.v2',resource_policy='host-swap-telemetry-v1; valid nonnegative nondecreasing counters; allocator peak<=16GiB',quartets=['ABBA' if i%2==0 else 'BAAB' for i in range(10)])
    save(out/'inputs.json',inputs)
    save(out/'request.json',dict(**identity,schema='enginetailor.public_realqa_benchmark.v1',status='completed',same_source=True,speed_admission=False,inputs=inputs,protocol=protocol,generation=d['generation'],eos_token_ids=[3]))
    for i in range(40):
        rows=[dict(**c,**{k:v for k,v in a.items() if k!='id'},warmup=warm,wire_finish_reason='stop',e2e_ms=10.+j,ttft_ms=5.,tpot_ms=1. if j%2 else None,token_arrivals_ms=[5.+k for k in range(len(a['token_ids']))],visible_token_ids=a['token_ids'][:-1],cached_tokens=0,done_received=True) for warm in (True,False) for j,(c,a) in enumerate(zip(cases,answers))]
        native=[dict(**c,**{k:v for k,v in a.items() if k!='id'},native_e2e_ms=8.) for c,a in zip(cases,answers)]
        save(out/f'arm{i:02d}.json',dict(**identity,schema='enginetailor.public_realqa_benchmark.v1',status='completed',arm_index=i,quartet=i//4,position=i%4,role=protocol['quartets'][i//4][i%4],rows=rows,native_diagnostic=native,preparation_peak_memory_bytes=1000,peak_memory_bytes=2000,swap_before={'swapins':0,'swapouts':0},swap_after={'swapins':64,'swapouts':2}))
    def score(rows,key):
        grouped={}
        for row in rows:
            if row[key] is not None: grouped.setdefault(row['category'],[]).append(math.log(row[key]))
        return math.exp(statistics.mean(statistics.mean(v) for v in grouped.values())) if grouped else None
    medians=[dict(id=c['id'],category=c['category'],e2e_ms=10.+i,ttft_ms=5.,tpot_ms=1. if i%2 else None) for i,c in enumerate(cases)]
    scores=[score(rows[16:],'e2e_ms')]*40
    summary=dict(metric=dict(name='equal_category_geomean_complete_answer_e2e_ms',direction='lower',value_ms=math.exp(statistics.mean(map(math.log,scores)))),arm_scores_ms=scores,case_medians=medians,category_scores_ms={c:score([r for r in medians if r['category']==c],'e2e_ms') for c in sorted({r['category'] for r in medians})},ttft_ms=score(medians,'ttft_ms'),tpot_ms=score(medians,'tpot_ms'),native_median_e2e_ms=8.,peak_memory_bytes=2000,output_occurrences=1920,same_source=True,speed_admission=False,selected_api=identity['selected_api'])
    save(out/'summary.json',summary)
    artifacts={p.name:digest(p) for p in out.iterdir()}
    save(out/'receipt.json',dict(schema='enginetailor.public_realqa_benchmark.v1',status='completed',artifacts=artifacts,**{k:identity[k] for k in ('source_commit','delivery_source_commit','manifest_sha256')}))
    print('BENCHMARK_JSON '+json.dumps(dict(**identity,schema='enginetailor.public_realqa_benchmark.v1',status='PASS',same_source=True,speed_admission=False,evidence_directory='public-realqa-bench',receipt=dict(path='public-realqa-bench/receipt.json',sha256=digest(out/'receipt.json')),summary=summary)))
else: print(dict(check='CHECK_JSON {}',gate='GATE PASS',control='CONTROL PASS')[action])
''')
    path.write_text(json.dumps(spec))
    git(repo, "add", "orchestrate/fake.py", str(ref.relative_to(repo)), "spec.json")
    git(repo, "commit", "-qm", "reviewed CPU public realQA fixture")
    pub.publish("demo", repo=repo, spec_path=path)
    return repo, path, spec


def public_realqa_pending(repo, **kwargs):
    with pytest.raises(pub.PublishError, match="public realQA needs identified review"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30, **kwargs)
    staged = repo / state.load("demo").promotion["pending_hardware_review"]["receipt"]
    pending = json.loads((staged.parent / "public-realqa-review.json").read_text())
    assert pending["status"] == "review_required" and len(pending["occurrences"]) == 1920
    assert json.loads((staged.parent / "semantic-review.json").read_text())["status"] == "review_required"
    assert all(c["verdict"] == "review_required" and not c["reason"] for c in pending["review_template"]["cases"])
    review = {**pending["review_template"], "reviewer": "CPU fixture independent reviewer", "reviewer_kind": "agent",
              "method": "Read every complete original and public inference answer; exact benchmark joins checked."}
    review["cases"] = [{"id": p["id"], "verdict": "unchanged", "reason": "Read complete bound answer."} for p in pending["pairs"]]
    review_path = repo / "identified-public-review.json"
    review_path.write_text(json.dumps(review))
    return staged, review_path


def test_public_realqa_increasing_swap_still_requires_review_and_resume_runs_no_models(public_realqa):
    repo, _, _ = public_realqa
    staged, review_path = public_realqa_pending(repo)
    before = staged.read_bytes()
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        with pytest.raises(pub.PublishError, match="already sealed"):
            qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path)
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30,
                            review_path=review_path, resume_receipt=staged)
    assert note["status"] == "hardware_qualified" and staged.read_bytes() == before
    receipt = json.loads((repo / note["receipt"]).read_text())
    assert receipt["status"] == "PASS" and receipt["resumed_from_receipt"]["sha256"] == qual.digest(staged)


def test_public_realqa_does_not_silently_ignore_separate_benchmark_review(public_realqa):
    repo, _, _ = public_realqa
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        with pytest.raises(pub.PublishError, match="one combined --semantic-review"):
            qual.qualify("demo", repo=repo, snapshot=repo / "weights", benchmark_review_path=repo / "review.json")
    assert not (repo / "campaigns/demo/delivery-qualification").exists()


@pytest.mark.parametrize("field,value", [("reviewer", " "), ("reviewer_kind", "unknown"), ("method", ""),
    ("answers_sha256", "wrong"), ("benchmark_receipt_sha256", "wrong"), ("manifest_sha256", "wrong")])
def test_public_realqa_review_identity_and_bindings_fail_closed(public_realqa, field, value):
    repo, _, _ = public_realqa
    staged, review_path = public_realqa_pending(repo)
    review = json.loads(review_path.read_text()); review[field] = value; review_path.write_text(json.dumps(review))
    with pytest.raises(pub.PublishError):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=staged)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


@pytest.mark.parametrize("mutation", ["missing", "reordered", "blank_reason", "uncertain"])
def test_public_realqa_every_identical_case_needs_explicit_review(public_realqa, mutation):
    repo, _, _ = public_realqa
    staged, review_path = public_realqa_pending(repo)
    review = json.loads(review_path.read_text())
    if mutation == "missing": review["cases"].pop()
    if mutation == "reordered": review["cases"].reverse()
    if mutation == "blank_reason": review["cases"][0]["reason"] = " "
    if mutation == "uncertain": review["cases"][0]["verdict"] = "uncertain"
    review_path.write_text(json.dumps(review))
    with pytest.raises(pub.PublishError):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=staged)


def test_public_realqa_bound_uncertainty_is_retained_and_cannot_be_relabelled(public_realqa):
    repo, _, _ = public_realqa
    staged, review_path = public_realqa_pending(repo)
    before = staged.read_bytes()
    review = json.loads(review_path.read_text()); review["cases"][0]["verdict"] = "uncertain"
    review_path.write_text(json.dumps(review))
    with pytest.raises(pub.PublishError, match="uncertainty"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=staged)
    failed_path = next((repo / "campaigns/demo/delivery-qualification").glob("*-review-failure-*/receipt.json"))
    failed = json.loads(failed_path.read_text())
    assert failed["status"] == "failed" and failed["failure"]["type"] == "semantic_review"
    assert failed["prior_collection"]["sha256"] == qual.digest(staged)
    assert (failed_path.parent / "review.json").read_bytes() == review_path.read_bytes()
    review["cases"][0]["verdict"] = "unchanged"; review_path.write_text(json.dumps(review))
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        for resume in (None, staged):
            with pytest.raises(pub.PublishError, match="forbids same-target redraw or review relabel"):
                qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=resume)
    assert staged.read_bytes() == before and state.load("demo").promotion["publication_status"] != "hardware_qualified"


def test_public_realqa_resource_failure_before_primary_arms_cannot_redraw(public_realqa):
    repo, path, _ = public_realqa
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text() + "\nif action=='gate': raise RuntimeError('fixture global swapins resource failure')\n")
    git(repo, "add", "orchestrate/fake.py"); git(repo, "commit", "-qm", "reviewed resource failure fixture")
    pub.publish("demo", repo=repo, spec_path=path)
    with pytest.raises(pub.PublishError, match="target gate failed"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30)
    failed_path = next((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))
    before = failed_path.read_bytes(); failed = json.loads(before)
    assert failed["status"] == "failed" and failed["failure"]["type"] == "PublishError"
    assert failed["manifest_sha256"] and failed["source_commit"] and failed["delivery_source_commit"]
    assert "swapins resource failure" in (failed_path.parent / "gate.log").read_text()
    assert "bench" not in failed["commands"]
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        for resume in (None, failed_path):
            with pytest.raises(pub.PublishError, match="forbids same-target redraw"):
                qual.qualify("demo", repo=repo, snapshot=repo / "weights", resume_receipt=resume)
    assert failed_path.read_bytes() == before


@pytest.mark.parametrize("mutation", ["changed", "missing", "extra", "reference", "source_ref"])
def test_public_realqa_resume_rejects_changed_collection(public_realqa, mutation):
    repo, _, spec = public_realqa
    staged, review_path = public_realqa_pending(repo)
    arm = staged.parent / "benchmark/public-realqa-bench/arm39.json"
    if mutation == "changed": arm.write_text(arm.read_text() + "\n")
    if mutation == "missing": arm.unlink()
    if mutation == "extra": (arm.parent / "extra.json").write_text("{}")
    if mutation == "reference": (repo / spec["delivery"]["semantic_reference"] / "original.json").write_text("{}")
    if mutation == "source_ref": git(repo, "update-ref", "refs/heads/target/demo", "main")
    with mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        with pytest.raises(pub.PublishError):
            qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=staged)


@pytest.mark.parametrize("bound", ["omitted", "later", "earlier"])
def test_public_realqa_review_resume_cannot_extend_deadline(public_realqa, bound):
    repo, _, _ = public_realqa
    end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=120)
    staged, review_path = public_realqa_pending(repo, deadline=end.isoformat())
    supplied = end + dt.timedelta(seconds=120) if bound == "later" else end - dt.timedelta(seconds=30) if bound == "earlier" else None
    note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path,
                        resume_receipt=staged, deadline=supplied.isoformat() if supplied else None)
    receipt = json.loads((repo / note["receipt"]).read_text())
    assert dt.datetime.fromisoformat(receipt["deadline_utc"]) == (min(end, supplied) if supplied else end)


@pytest.mark.parametrize("mutation", ["arm_order", "role", "bool_position", "bool_quartet", "warmup_order",
    "case_order", "missing_warmup", "missing_native", "changed_measured", "raw_text",
    "bad_token", "bool_token", "early_eos", "short_length",
    "wire_finish", "api", "source", "environment", "inputs", "protocol", "extra_artifact",
    "nan_e2e", "infinite_arrival", "zero_native", "arrival_order", "wrong_ttft", "wrong_tpot",
    "cached", "missing_done", "oversized_memory", "bool_memory", "swap", "missing_swap", "summary_drift"])
def test_public_realqa_recomputes_full_raw_binding_after_hashes_are_resigned(public_realqa, mutation):
    repo, _, _ = public_realqa
    staged, _ = public_realqa_pending(repo)
    metadata = json.loads(staged.read_text()); proof = metadata["public_realqa"]
    evidence = staged.parent / "benchmark/public-realqa-bench"
    arm_path = evidence / "arm00.json"; arm = json.loads(arm_path.read_text())
    if mutation == "arm_order": arm["arm_index"] = 1
    if mutation == "role": arm["role"] = "B"
    if mutation == "bool_position": arm["position"] = False
    if mutation == "bool_quartet": arm["quartet"] = False
    if mutation == "warmup_order": arm["rows"][0]["warmup"] = False
    if mutation == "case_order": arm["rows"][0], arm["rows"][1] = arm["rows"][1], arm["rows"][0]
    if mutation == "missing_warmup": arm["rows"].pop(0)
    if mutation == "missing_native": arm["native_diagnostic"].pop()
    if mutation == "changed_measured": arm["rows"][16]["text"] = "different"
    if mutation == "raw_text": arm["rows"][0]["raw_text"] = "partial"
    if mutation == "bad_token": arm["rows"][0]["token_ids"] = [151936, 3]
    if mutation == "bool_token": arm["rows"][0]["token_ids"] = [True, 3]
    if mutation == "early_eos": arm["rows"][0]["token_ids"] = [3, 2, 3]
    if mutation == "short_length": arm["rows"][0].update(token_ids=[2], finish_reason="length")
    if mutation == "wire_finish": arm["rows"][0]["wire_finish_reason"] = "length"
    if mutation == "api": arm["selected_api"] = "different"
    if mutation == "source": arm["source_commit"] = "different"
    if mutation == "environment": arm["environment_sha256"] = "different"
    if mutation == "nan_e2e": arm["rows"][0]["e2e_ms"] = float("nan")
    if mutation == "infinite_arrival": arm["rows"][0]["token_arrivals_ms"][1] = float("inf")
    if mutation == "zero_native": arm["native_diagnostic"][0]["native_e2e_ms"] = 0
    if mutation == "arrival_order": arm["rows"][0]["token_arrivals_ms"].reverse()
    if mutation == "wrong_ttft": arm["rows"][0]["ttft_ms"] = 4
    if mutation == "wrong_tpot": arm["rows"][0]["tpot_ms"] = 1
    if mutation == "cached": arm["rows"][0]["cached_tokens"] = 1
    if mutation == "missing_done": arm["rows"][0]["done_received"] = False
    if mutation == "oversized_memory": arm["peak_memory_bytes"] = 17179869185
    if mutation == "bool_memory": arm["preparation_peak_memory_bytes"] = False
    if mutation == "swap": arm["swap_before"]["swapouts"] = 3
    if mutation == "missing_swap": del arm["swap_before"]
    arm_path.write_text(json.dumps(arm))
    if mutation in {"inputs", "protocol"}:
        request_path = evidence / "request.json"; request = json.loads(request_path.read_text())
        if mutation == "inputs": request["inputs"]["cases"][0]["prompt_token_ids"] = [99]
        else: request["protocol"]["quartets"] = ["AAAA"] * 10
        request_path.write_text(json.dumps(request))
    if mutation == "extra_artifact": (evidence / "arm40.json").write_text("{}")
    if mutation == "summary_drift":
        summary_path = evidence / "summary.json"; summary = json.loads(summary_path.read_text())
        summary["metric"]["value_ms"] /= 2; summary_path.write_text(json.dumps(summary)); proof["summary"] = summary
    # Refresh all raw hashes and proof so a hash-only validator would accept.
    receipt_path = evidence / "receipt.json"; receipt = json.loads(receipt_path.read_text())
    receipt["artifacts"] = {name: qual.digest(evidence / name) for name in receipt["artifacts"]}
    receipt_path.write_text(json.dumps(receipt)); proof["receipt"]["sha256"] = qual.digest(receipt_path)
    spec = pub._read_json_blob(repo, metadata["target_commit"], "target-spec.json")
    with pytest.raises(pub.PublishError):
        qual.public_realqa_review(repo / spec["delivery"]["semantic_reference"], staged.parent / "benchmark", proof,
            json.loads((staged.parent / "answers.json").read_text()), spec=spec, target_commit=metadata["target_commit"],
            manifest_sha256=qual._target_manifest_sha256(repo, metadata["target_commit"], spec),
            answers_sha256=qual.digest(staged.parent / "answers.json"))


def test_public_realqa_rejects_resigned_v1_protocol(public_realqa):
    """Even matching legacy hashes cannot reinterpret v1 evidence under v2."""
    repo, _, _ = public_realqa
    staged, _ = public_realqa_pending(repo)
    metadata = json.loads(staged.read_text())
    proof = metadata["public_realqa"]
    evidence = staged.parent / "benchmark/public-realqa-bench"
    request_path = evidence / "request.json"
    request = json.loads(request_path.read_text())
    request["protocol"]["schema"] = "enginetailor.public_realqa_protocol.v1"
    del request["protocol"]["resource_policy"]
    legacy_hash = qual._realqa_hash(request["protocol"])
    request["protocol_sha256"] = legacy_hash
    request_path.write_text(json.dumps(request))
    spec = pub._read_json_blob(repo, metadata["target_commit"], "target-spec.json")
    spec["delivery"]["qualification_review"]["protocol_sha256"] = legacy_hash
    proof["protocol_sha256"] = legacy_hash
    candidate = json.loads((staged.parent / "answers.json").read_text())
    candidate["protocol_sha256"] = legacy_hash
    receipt_path = evidence / "receipt.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["artifacts"]["request.json"] = qual.digest(request_path)
    receipt_path.write_text(json.dumps(receipt))
    proof["receipt"]["sha256"] = qual.digest(receipt_path)
    if "receipt_sha256" in proof:
        proof["receipt_sha256"] = qual.digest(receipt_path)
    with pytest.raises(pub.PublishError, match="frozen suite/input/generation settings differ"):
        qual.public_realqa_review(repo / spec["delivery"]["semantic_reference"], staged.parent / "benchmark", proof,
            candidate, spec=spec, target_commit=metadata["target_commit"],
            manifest_sha256=proof["manifest_sha256"], answers_sha256=qual.digest(staged.parent / "answers.json"))


@pytest.mark.parametrize("mutation", ["schema", "unknown_field", "bad_hash", "version2", "unknown_api", "bool_version"])
def test_public_realqa_opt_in_schema_is_explicit_and_fail_closed(delivery, mutation):
    _, _, spec = delivery
    opt = dict(schema="enginetailor.public_realqa_review.v1", selected_api="Session.prefill_top1/decode_top1", suite_sha256="a" * 64,
               inputs_sha256="b" * 64, protocol_sha256="c" * 64)
    spec["delivery"]["qualification_review"] = opt
    if mutation == "schema": opt["schema"] = "unknown"
    if mutation == "unknown_field": opt["automatic_identical_pass"] = True
    if mutation == "bad_hash": opt["suite_sha256"] = "G" * 64
    if mutation == "version2": spec["delivery"]["schema_version"] = 2
    if mutation == "unknown_api": opt["selected_api"] = "future-unknown-schedule"
    if mutation == "bool_version": spec["delivery"]["schema_version"] = True
    with pytest.raises(pub.PublishError, match="qualification_review"):
        pub._validate_delivery(spec)


def test_public_realqa_expired_inherited_deadline_blocks_review_only_resume(public_realqa):
    repo, _, _ = public_realqa
    end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=120)
    staged, review_path = public_realqa_pending(repo, deadline=end.isoformat())
    class LateDate(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            late = end + dt.timedelta(seconds=1)
            return late.astimezone(tz) if tz else late.replace(tzinfo=None)
    with mock.patch.object(qual.dt, "datetime", LateDate), mock.patch.object(qual.subprocess, "Popen", side_effect=forbid_public_model_commands):
        with pytest.raises(pub.PublishError, match="deadline expired"):
            qual.qualify("demo", repo=repo, snapshot=repo / "weights", review_path=review_path, resume_receipt=staged)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


def multiple_modes(delivery):
    repo, path, spec = delivery
    spec["delivery"].update(schema_version=2,
        modes={"default": "draft-off", "supported": ["draft-off", "draft-on"], "benchmark_scope": "joint"},
        auxiliary_checkpoint={"repo_id": "official-draft", "weights_sha256": "a" * 64})
    path.write_text(json.dumps(spec))
    adapter = repo / "orchestrate/fake.py"
    text = adapter.read_text().replace("action=sys.argv[1]", "action=sys.argv[1]\nmode=os.environ.get('ENGINETAILOR_TARGET_MODE')\nassert mode in ('draft-off','draft-on')\nif mode=='draft-on': assert os.environ.get('ENGINETAILOR_TARGET_AUXILIARY_DIR')")
    text = text.replace("dict(snapshot_sha256='weights'", "dict(mode=mode,ttft_ns=__import__('time').time_ns(),snapshot_sha256='weights'")
    text += '''
if action=='bench':
    import hashlib, subprocess
    folder=Path(os.environ['ENGINETAILOR_TARGET_EVIDENCE_DIR'])
    folder.mkdir(parents=True)
    records=[]
    for protocol in ('normal-eos','fixed64'):
        for selected in spec['delivery']['modes']['supported']:
            for warm in (True,False):
                records.append(dict(record_id=f"{protocol}/{selected}/{warm}/one",case_id='one',mode=selected,
                    protocol=protocol,warmup=warm,token_ids=[2],raw_text='answer',finish_reason='eos'))
    artifacts=[]
    for protocol in ('normal-eos','fixed64'):
        raw=folder/f'{protocol}.json'
        raw.write_text(json.dumps([r for r in records if r['protocol']==protocol]))
        artifacts.append(dict(path=raw.name,sha256=hashlib.sha256(raw.read_bytes()).hexdigest()))
    record=folder/'review-records.json'
    record.write_text(json.dumps(dict(target_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        modes=spec['delivery']['modes']['supported'],records=records,source_artifacts=artifacts)))
    print('MODE_BENCHMARK_JSON '+json.dumps(dict(status='PASS',modes=spec['delivery']['modes']['supported'],
        review_artifact=dict(path=record.name,sha256=hashlib.sha256(record.read_bytes()).hexdigest()))))
'''
    adapter.write_text(text)
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "reviewed multi-mode fake adapter")
    return repo, path, spec


def mode_reviews(repo, *, deadline=None):
    with pytest.raises(pub.PublishError, match="recorded full-answer"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", timeout=30, deadline=deadline)
    receipt_path = sorted((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))[-1]
    receipt = json.loads(receipt_path.read_text())
    assert set(receipt["commands"]) == {"verify-source-before", "verify-source-after-collection", "draft-off/infer", "draft-on/infer"}
    assert receipt["status"] == "review_required" and receipt["awaiting"] == "semantic" and receipt["modes"]["completed"] == []
    reviews = {}
    for mode in ("draft-off", "draft-on"):
        pending = json.loads((receipt_path.parent / mode / "semantic-review.json").read_text())
        assert pending["status"] == "review_required"
        decisions = [{"id": p["id"], "verdict": "unchanged" if p["identical"] else "equivalent",
                      "reason": "Complete fixture answer independently read for this mode.",
                      "original_excerpt": p["original"]["raw_text"], "candidate_excerpt": p["candidate"]["raw_text"]}
                     for p in pending["pairs"]]
        reviews[mode] = {**pending["binding"], "pairs_sha256": pending["pairs_sha256"], "reviewer": "CPU fixture reviewer", "cases": decisions}
    path = repo / "mode-review.json"
    path.write_text(json.dumps({"modes": reviews}))
    return path


def pending_receipt(repo):
    return repo / state.load("demo").promotion["pending_hardware_review"]["receipt"]


def stage_benchmark_review(repo, semantic_path, **kwargs):
    with pytest.raises(pub.PublishError, match="all benchmark outputs require"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            review_path=semantic_path, resume_receipt=pending_receipt(repo), **kwargs)
    receipt_path = pending_receipt(repo)
    pending = json.loads((receipt_path.parent / "benchmark-review.json").read_text())
    review = {**pending["binding"], "pairs_sha256": pending["pairs_sha256"], "reviewer": "CPU full benchmark fixture reviewer",
        "cases": [{"id": pair["id"], "verdict": "unchanged", "reason": "Read this complete recorded warmup/measured answer."} for pair in pending["pairs"]]}
    review_path = repo / "benchmark-agent-review.json"
    review_path.write_text(json.dumps(review))
    return receipt_path, review_path


def complete_mode_review(repo, semantic_path):
    receipt_path, review_path = stage_benchmark_review(repo, semantic_path, timeout=30)
    staged_bytes = receipt_path.read_bytes()
    original = qual.subprocess.Popen
    def no_repeat(argv, *args, **kwargs):
        assert "run.py" not in argv, "benchmark-review resume must not rerun model commands"
        return original(argv, *args, **kwargs)
    with mock.patch.object(qual.subprocess, "Popen", side_effect=no_repeat):
        note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            benchmark_review_path=review_path, resume_receipt=receipt_path, timeout=30)
    assert receipt_path.read_bytes() == staged_bytes
    assert "pending_hardware_review" not in state.load("demo").promotion
    return note


@pytest.mark.parametrize("supplied", ["omitted", "later", "earlier"])
def test_both_review_resumes_preserve_earliest_deadline(delivery, supplied):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    original_end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=90)
    semantic_path = mode_reviews(repo, deadline=original_end.isoformat())
    supplied_end = (original_end + dt.timedelta(seconds=90) if supplied == "later"
                    else original_end - dt.timedelta(seconds=20) if supplied == "earlier" else None)
    effective_end = min(original_end, supplied_end) if supplied_end else original_end
    receipt_path, review_path = stage_benchmark_review(repo, semantic_path, timeout=300,
        deadline=supplied_end.isoformat() if supplied_end else None)
    receipt = json.loads(receipt_path.read_text())
    assert dt.datetime.fromisoformat(receipt["deadline_utc"]) == effective_end
    new_commands = [command for key, command in receipt["commands"].items() if not key.endswith("/infer")]
    assert all(0 < command["effective_timeout_seconds"] < 75 for command in new_commands)
    # The review-only resume also inherits omitted/later bounds, and records a
    # newly tighter bound rather than reverting to the earlier receipt's limit.
    final_end = (effective_end + dt.timedelta(seconds=90) if supplied == "later"
                 else effective_end - dt.timedelta(seconds=10) if supplied == "earlier" else None)
    with mock.patch.object(qual.subprocess, "Popen", wraps=qual.subprocess.Popen) as process:
        note = qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            benchmark_review_path=review_path, resume_receipt=receipt_path, timeout=300,
            deadline=final_end.isoformat() if final_end else None)
    assert all("run.py" not in call.args[0] for call in process.call_args_list)
    finished = json.loads((repo / note["receipt"]).read_text())
    assert dt.datetime.fromisoformat(finished["deadline_utc"]) == (min(effective_end, final_end) if final_end else effective_end)


def test_staged_semantic_artifact_change_blocks_resume_before_execution(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    semantic_path = mode_reviews(repo)
    staged = pending_receipt(repo)
    answers = staged.parent / "draft-on/answers.json"
    answers.write_text(answers.read_text() + "\n")
    with pytest.raises(pub.PublishError, match="artifact hash changed"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft",
            review_path=semantic_path, resume_receipt=staged, timeout=30)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"


def test_every_public_mode_runs_full_qualification_and_gets_separate_bindings(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    review = mode_reviews(repo)
    note = complete_mode_review(repo, review)
    assert note["modes"]["completed"] == ["draft-off", "draft-on"]
    assert note["modes"]["benchmark_scope"] == "joint"
    receipt_path = repo / note["receipt"]
    receipt = json.loads(receipt_path.read_text())
    assert set(receipt["commands"]) == {"verify-source-before", "verify-source-after"} | {
        f"{mode}/{action}" for mode in ("draft-off", "draft-on") for action in ("check", "gate", "control", "infer")} | {"draft-off/bench"}
    assert receipt["modes"]["joint_benchmark"]["modes"] == ["draft-off", "draft-on"]
    assert all(command["returncode"] == 0 for command in receipt["commands"].values())
    for mode in ("draft-off", "draft-on"):
        command = receipt["commands"][f"{mode}/infer"]["argv"]
        assert command[command.index("--mode") + 1] == mode
        assert command[command.index("--auxiliary-snapshot") + 1] == str(repo / "draft")
        assert json.loads((receipt_path.parent / mode / "answers.json").read_text())["mode"] == mode
        assert f"{mode}/semantic-review.json" in receipt["artifacts"]
    assert qual.digest(receipt_path) == note["receipt_sha256"]


def test_green_default_cannot_hide_on_control_failure(delivery):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text() + "\nif mode=='draft-on' and action=='control': sys.exit(2)\n")
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "ON negative fixture")
    result = pub.publish("demo", repo=repo, spec_path=path)
    review = mode_reviews(repo)
    with pytest.raises(pub.PublishError, match="draft-on/control failed"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review,
                     resume_receipt=pending_receipt(repo), timeout=30)
    assert state.load("demo").promotion["publication_status"] != "hardware_qualified"
    note = subprocess.run(["git", "-C", str(repo), "notes", "--ref=enginetailor-target-qualification", "show", result["target_commit"]], capture_output=True)
    assert note.returncode != 0
    receipt = json.loads(sorted((repo / "campaigns/demo/delivery-qualification").glob("*/receipt.json"))[-1].read_text())
    assert receipt["status"] == "failed" and receipt["modes"]["completed"] == ["draft-off"]


def test_modes_require_auxiliary_weights_before_any_execution(delivery):
    repo, path, spec = multiple_modes(delivery)
    pub.publish("demo", repo=repo, spec_path=path)
    before = state.state_path("demo").read_bytes()
    with pytest.raises(pub.PublishError, match="auxiliary snapshot"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights")
    assert state.state_path("demo").read_bytes() == before
    assert not (repo / "campaigns/demo/delivery-qualification").exists()


def test_on_changed_answers_need_their_own_review(delivery):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text().replace(
        "text='answer',raw_text='answer'", "text=('changed' if mode=='draft-on' else 'answer'),raw_text=('changed' if mode=='draft-on' else 'answer')"))
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "changed ON semantic fixture")
    pub.publish("demo", repo=repo, spec_path=path)
    review_path = mode_reviews(repo)
    bound = json.loads(review_path.read_text())
    review_path.write_text(json.dumps({"modes": {"draft-off": bound["modes"]["draft-off"]}}))
    with pytest.raises(pub.PublishError, match="recorded full-answer"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review_path,
                     resume_receipt=pending_receipt(repo), timeout=30)
    no_excerpt = json.loads(json.dumps(bound))
    del no_excerpt["modes"]["draft-on"]["cases"][0]["candidate_excerpt"]
    review_path.write_text(json.dumps(no_excerpt))
    with pytest.raises(pub.PublishError, match="source-bound original/candidate excerpts"):
        qual.qualify("demo", repo=repo, snapshot=repo / "weights", auxiliary_snapshot=repo / "draft", review_path=review_path,
                     resume_receipt=pending_receipt(repo), timeout=30)
    review_path.write_text(json.dumps(bound))
    assert complete_mode_review(repo, review_path)["status"] == "hardware_qualified"


@pytest.mark.parametrize("mutation", ["duplicate", "default", "unsafe", "unbound"])
def test_mode_schema_fails_closed(delivery, mutation):
    repo, path, spec = multiple_modes(delivery)
    modes = spec["delivery"]["modes"]
    if mutation == "duplicate": modes["supported"] = ["off", "off"]
    if mutation == "default": modes["default"] = "unqualified"
    if mutation == "unsafe": modes["supported"] = ["draft-off", "../on"]
    if mutation == "unbound": spec["delivery"]["auxiliary_checkpoint"] = {}
    path.write_text(json.dumps(spec))
    with pytest.raises(pub.PublishError):
        pub.publish("demo", repo=repo, spec_path=path)


def test_public_mode_default_ignores_ambient_selector_and_rejects_other_mode(delivery, tmp_path):
    repo, path, spec = multiple_modes(delivery)
    adapter = repo / "orchestrate/fake.py"
    adapter.write_text(adapter.read_text() + "\nif os.environ.get('ENGINETAILOR_TARGET_AUXILIARY_DIR')=='wrong': raise RuntimeError('ambient auxiliary leaked')\n")
    git(repo, "add", "orchestrate/fake.py")
    git(repo, "commit", "-qm", "reject ambient auxiliary fixture")
    result = pub.publish("demo", repo=repo, spec_path=path)
    checkout = tmp_path / "target"
    git(repo, "worktree", "add", "--detach", str(checkout), result["target_commit"])
    try:
        import os
        env = dict(os.environ, ENGINETAILOR_TARGET_MODE="draft-on",
                   ENGINETAILOR_TARGET_AUXILIARY_DIR="wrong")
        answer = tmp_path / "answer.json"
        args = [sys.executable, "run.py", "infer", "--snapshot", str(repo / "weights"), "--auxiliary-snapshot", str(repo / "draft"),
                "--questions", str(repo / spec["delivery"]["semantic_reference"] / "suite.json"), "--output", str(answer)]
        command = subprocess.run(args, cwd=checkout, env=env, capture_output=True, text=True)
        assert command.returncode == 0, command.stderr
        assert json.loads(answer.read_text())["mode"] == "draft-off"
        no_auxiliary = args[:args.index("--auxiliary-snapshot")] + args[args.index("--auxiliary-snapshot") + 2:]
        command = subprocess.run(no_auxiliary, cwd=checkout, env=env, capture_output=True, text=True)
        assert command.returncode == 0, command.stderr
        invalid = subprocess.run(args + ["--mode", "internal-variant"], cwd=checkout, env=env, capture_output=True, text=True)
        assert invalid.returncode != 0 and "outside this delivery" in invalid.stderr
    finally:
        git(repo, "worktree", "remove", "--force", str(checkout))


@pytest.fixture
def relocated_reference(delivery):
    repo, path, spec = delivery
    old = "orchestrate/research.py"
    new = "enginetailor/models/qwen3/reference_generation.py"
    consumer = "enginetailor/models/qwen3/gate.py"
    helper = "def reference_answer(tokens):\n    return len(tokens)\n"
    for name in (new, consumer):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / old).write_text(helper + "\ndef unrelated_research():\n    raise RuntimeError('not deployed')\n")
    (repo / consumer).write_text("from orchestrate.research import reference_answer\nTHRESHOLD = 0.98\n")
    git(repo, "add", old, consumer)
    git(repo, "commit", "-qm", "qualified original reference")
    original = git(repo, "rev-parse", "HEAD")
    st = state.load("demo")
    st.promotion["main_commit"] = original
    state.save(st)
    (repo / new).write_text(helper)
    (repo / consumer).write_text("from enginetailor.models.qwen3.reference_generation import reference_answer\nTHRESHOLD = 0.98\n")
    git(repo, "add", new, consumer)
    git(repo, "commit", "-qm", "reviewed extraction without semantic changes")
    spec["common_runtime_files"] += [new, consumer]
    spec["reference_relocations"] = [dict(**{"from": old, "to": new}, symbol="reference_answer", consumers=[consumer])]
    path.write_text(json.dumps(spec))
    return repo, path, spec, original


def test_reference_extraction_removes_research_and_still_requires_qualification(relocated_reference):
    repo, path, spec, original = relocated_reference
    result = pub.publish("demo", repo=repo, spec_path=path)
    commit = result["target_commit"]
    files = git(repo, "ls-tree", "-r", "--name-only", commit).splitlines()
    assert "orchestrate/research.py" not in files
    manifest = json.loads(git(repo, "show", f"{commit}:target-manifest.json"))
    readme = git(repo, "show", f"{commit}:README.md")
    assert "run.py prepare" not in readme
    assert "CUDA compiler" not in readme
    assert manifest["source_commit"] == original
    moved = [f for f in manifest["files"] if f["role"] == "relocated-reference"]
    assert {f["path"] for f in moved} == {spec["reference_relocations"][0]["to"], *spec["reference_relocations"][0]["consumers"]}
    for item in moved:
        assert item["git_blob"] == git(repo, "rev-parse", f"main:{item['path']}")
    assert state.load("demo").promotion["publication_status"] == "published_pending_hardware_requalification"
    assert qual.qualify("demo", repo=repo, snapshot=repo / "weights", timeout=30)["target_commit"] == commit


@pytest.mark.parametrize("mutation", ["function", "gate", "global", "uncommitted", "candidate"])
def test_reference_extraction_cannot_change_oracle_or_acceptance(relocated_reference, mutation):
    repo, path, spec, original = relocated_reference
    row = spec["reference_relocations"][0]
    helper, consumer = repo / row["to"], repo / row["consumers"][0]
    if mutation == "function":
        helper.write_text(helper.read_text().replace("len(tokens)", "0"))
    elif mutation == "gate":
        consumer.write_text(consumer.read_text().replace("0.98", "0.01"))
    elif mutation == "global":
        # Equal function ASTs are insufficient if the old module supplied globals.
        old = repo / row["from"]
        old.write_text("LIMIT=3\ndef reference_answer(tokens):\n    return LIMIT\n")
        git(repo, "add", row["from"])
        git(repo, "commit", "-qm", "global-dependent reference")
        st = state.load("demo")
        st.promotion["main_commit"] = git(repo, "rev-parse", "HEAD")
        state.save(st)
        helper.write_text("def reference_answer(tokens):\n    return LIMIT\n")
    elif mutation == "candidate":
        original_consumer = row["consumers"][0]
        candidate_path = "enginetailor/models/qwen3/candidate.py"
        (repo / candidate_path).write_text(consumer.read_text())
        spec["common_runtime_files"].remove(original_consumer)
        spec["common_runtime_files"].append(candidate_path)
        row["consumers"] = [candidate_path]
        path.write_text(json.dumps(spec))
        git(repo, "add", candidate_path)
        git(repo, "commit", "-qm", "candidate cannot masquerade as a reference consumer")
    else:
        # A file that exists only in the working tree cannot become deployed code.
        old_destination = row["to"]
        spec["reference_relocations"][0]["to"] = "enginetailor/models/qwen3/gate_new.py"
        spec["common_runtime_files"].remove(old_destination)
        spec["common_runtime_files"].append(row["to"])
        (repo / row["to"]).write_text(helper.read_text())
        path.write_text(json.dumps(spec))
    if mutation not in {"uncommitted", "candidate"}:
        git(repo, "add", str(helper), str(consumer))
        git(repo, "commit", "-qm", "unqualified reference mutation")
    with pytest.raises(pub.PublishError):
        pub.publish("demo", repo=repo, spec_path=path)
    assert not git(repo, "branch", "--list", "target/demo")
