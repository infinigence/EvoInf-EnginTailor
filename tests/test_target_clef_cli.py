"""Execute the exact public adapter in a manifest-bound standalone CPU fixture.

The fixture replaces only model-side modules with explicit fake predictors.
It makes zero real model requests and must never be used as qualification data.
"""
from __future__ import annotations
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

from orchestrate import target_clef as adapter

REPO = Path(__file__).resolve().parents[1]
TARGET = 'targets/clef-flash9b-4bit-m1pro-text-b1-4k'


@unittest.skipUnless(sys.platform == 'darwin' and sys.version_info[:2] == (3, 11), 'uses pinned Mac Python3.11 environment; no model imports')
class ProjectedPublicCliTests(unittest.TestCase):
    def test_real_adapter_projected_cli_fake_611_and_cpu_controls(self):
        with tempfile.TemporaryDirectory(prefix='clef-public-cli-') as temporary:
            base=Path(temporary).resolve();target=base/'target';target.mkdir();pack=base/'pack';snapshot=base/'weights';snapshot.mkdir();calls=base/'fake-calls.jsonl'
            builder_path=REPO/TARGET/'delivery/build_validation_pack.py'
            spec=importlib.util.spec_from_file_location('cli_pack_builder',builder_path);builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
            from enginetailor.models.clef_flash.protocol_contract import CAMPAIGN_PATH, data_path
            manifest_hash=builder.build(data_path(CAMPAIGN_PATH).parents[1],pack)
            declaration=json.loads((REPO/TARGET/'delivery/target-spec.proposal.json').read_text())
            declaration['delivery']['validation_manifest_sha256']=manifest_hash
            declaration['delivery']['resource']['lock']=str(base/'fixture-only.lock')
            for name in declaration['common_runtime_files']+declaration['overlay_files']+declaration['delivery']['tools']:
                path=target/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(REPO/name,path)
            shutil.copyfile(REPO/'orchestrate/target_clef.py',target/'run.py')
            self.assertEqual(adapter.sha256(target/'run.py'),adapter.sha256(REPO/'orchestrate/target_clef.py'))
            adapter.save(target/'target-spec.json',declaration)
            data=adapter.load_pack(target,pack)
            identity=data['identity']
            for name in identity['files']:(snapshot/name).write_text('CPU FIXTURE; NOT MODEL WEIGHTS\n')
            config={'identity':identity,'calls':str(calls),'outputs':{adapter.record_hash(c['record']):r for c,r in zip(data['cases'],data['originals'])}}
            (snapshot/'config.json').write_text(json.dumps(config,ensure_ascii=False))
            family=target/adapter.FAMILY
            (family/'loader.py').write_text('''import json
from pathlib import Path

def validate_snapshot(snapshot):
    root=Path(snapshot).resolve();identity=json.loads((root/'config.json').read_text())['identity']
    return root,{key:identity[key] for key in ('model','revision','files','backbone_weight_keys')}
''')
            (family/'reference.py').write_text('class ContextTooLong(ValueError):\n    pass\n')
            (family/'engine.py').write_text('''import json
from pathlib import Path

class FixtureModel:
    def __init__(self,config):
        self.config=config;self.backbone=self;self._text_model=self;self.head=self
    def logits(self,*args,**kwargs):
        raise AssertionError('fixture predictor must be the shared public prediction entry')

def load(snapshot):
    print('CLEF CACHE LIMIT old=123 new=1073741824')
    config=json.loads((Path(snapshot)/'config.json').read_text())
    return FixtureModel(config),config['identity']
''')
            (family/'prediction.py').write_text('''import hashlib,json
from copy import deepcopy
from pathlib import Path
from .reference import ContextTooLong

def predict(model,record):
    key=hashlib.sha256(json.dumps(record,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    with Path(model.config['calls']).open('a') as stream:
        stream.write(json.dumps({'record_sha256':key,'prediction_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})+'\\n')
    if key not in model.config['outputs']:
        raise ContextTooLong('CPU refusal fixture')
    return deepcopy(model.config['outputs'][key])
''')
            (target/'mlx').mkdir();(target/'mlx/__init__.py').write_text('"""Explicit CPU fake backend, never shipped."""\n')
            (target/'mlx/core.py').write_text('def synchronize(): pass\ndef reset_peak_memory(): pass\ndef get_active_memory(): return 1234\ndef get_cache_memory(): return 5678\ndef get_peak_memory(): return 9012\n')
            # Trap private imports even if accidental paths would otherwise exist.
            (target/'orchestrate/__init__.py').write_text("raise AssertionError('public CLI imported orchestration package')\n")
            entries=[]
            for path in sorted(target.rglob('*')):
                if path.is_file():
                    raw=path.read_bytes();entries.append({'path':path.relative_to(target).as_posix(),'mode':'100644','git_blob':hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest(),'role':'explicit-cpu-fixture'})
            inventory=hashlib.sha256((json.dumps(entries,indent=2,sort_keys=True)+'\n').encode()).hexdigest()
            adapter.save(target/'target-manifest.json',{'schema_version':1,'files':entries,'file_count':len(entries),'inventory_sha256':inventory})
            def git(*args):
                return subprocess.run(['git','-c','core.hooksPath=/dev/null','-c','commit.gpgsign=false',*args],cwd=target,check=True,capture_output=True,text=True)
            git('init','-q');git('add','.');git('-c','user.name=CPU Fixture','-c','user.email=fixture@invalid','commit','-qm','CPU-only public adapter fixture')
            environment=adapter.sanitized_environment();environment['PYTHONPATH']=str(base/'foreign-repository-path-must-be-ignored')
            entry=[sys.executable,'-I','-B',str(target/'run.py')]
            def cli(*args):
                return subprocess.run([*entry,*map(str,args)],cwd=base,env=environment,capture_output=True,text=True,timeout=180)
            self.assertEqual(cli('verify-source').returncode,0)
            self.assertEqual(cli('check','--snapshot',snapshot).returncode,0)
            evidence=base/'gate-evidence';run_id='explicit-cpu-cli-fixture'
            process=subprocess.Popen([*entry,'gate','--snapshot',str(snapshot),'--validation-pack',str(pack),'--evidence',str(evidence),'--run-id',run_id,'--deadline-unix',str(time.time()+180)],cwd=base,env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
            try:
                end=time.time()+120
                while not (evidence/'binding.json').exists() and process.poll() is None and time.time()<end:time.sleep(.02)
                if not (evidence/'binding.json').exists():
                    stdout,stderr=process.communicate(timeout=10);self.fail('gate failed before review: '+stdout+stderr)
                rows=[json.loads(line) for line in calls.read_text().splitlines()]
                self.assertEqual(len(rows),555);self.assertFalse((evidence/'samples.json').exists())
                binding=adapter.read_json(evidence/'binding.json')
                review={key:binding[key] for key in ('schema','candidate_commit','pairs_sha256','semantic_output_sha256','original_manifest_sha256','evidence_bindings')}
                review.update(reviewer='Explicit CPU fixture, not scientific review',method='This automated CPU fixture copies frozen observations only to test public command orchestration and complete review ordering.',cases=[{'id':cid,'verdict':'equivalent','reason':'CPU fixture uses complete original observations to exercise protocol ordering.'} for cid in binding['required_ids']],category_quality_verdict='no_substantive_regression',category_quality_reason='Synthetic CPU fixture, not target qualification.')
                adapter.save(evidence/'review.json',review)
                stdout,stderr=process.communicate(timeout=120)
                self.assertEqual(process.returncode,0,stdout+stderr);self.assertIn('GATE PASS',stdout)
            finally:
                if process.poll() is None:process.kill();process.wait()
            rows=[json.loads(line) for line in calls.read_text().splitlines()];self.assertEqual(len(rows),611)
            receipt=adapter.read_json(evidence/'receipt.json');self.assertEqual(receipt['attempts'],611)
            self.assertEqual(len(adapter.read_json(evidence/'samples.json')['samples']),40)
            for action in ('verify-bundle','control'):
                result=cli(action,'--validation-pack',pack,'--evidence',evidence,'--run-id',run_id)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            self.assertEqual(len(calls.read_text().splitlines()),611)
            foreign=cli('verify-bundle','--validation-pack',pack,'--evidence',evidence,'--run-id','foreign')
            self.assertNotEqual(foreign.returncode,0)
            (evidence/'receipt.json').unlink()
            sealed=cli('verify-bundle','--validation-pack',pack,'--evidence',evidence,'--run-id',run_id,'--seal')
            self.assertEqual(sealed.returncode,0,sealed.stdout+sealed.stderr);self.assertEqual(len(calls.read_text().splitlines()),611)
            request=base/'request.json';adapter.save(request,{'id':data['cases'][0]['id'],'record':data['cases'][0]['record']})
            result=cli('infer','--snapshot',snapshot,'--request',request)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            output=json.loads(result.stdout);self.assertEqual(output['status'],'ok');self.assertIn('CLEF CACHE LIMIT',result.stderr)
            rows=[json.loads(line) for line in calls.read_text().splitlines()]
            self.assertEqual(len(rows),612);self.assertEqual(len({r['prediction_sha256'] for r in rows}),1)
            benchmark=base/'standalone-benchmark'
            measured=cli('bench','--snapshot',snapshot,'--validation-pack',pack,'--evidence',benchmark,'--run-id','cpu-benchmark-fixture')
            self.assertEqual(measured.returncode,0,measured.stdout+measured.stderr)
            benchmark_receipt=adapter.read_json(benchmark/'benchmark-receipt.json')
            self.assertEqual(benchmark_receipt['attempts'],56);self.assertIn('not qualified',benchmark_receipt['qualification'])
            self.assertFalse((benchmark/'receipt.json').exists());self.assertEqual(len(calls.read_text().splitlines()),668)
            cannot_qualify=cli('verify-bundle','--validation-pack',pack,'--evidence',benchmark,'--run-id','cpu-benchmark-fixture')
            self.assertNotEqual(cannot_qualify.returncode,0)
            self.assertEqual(cli('verify-source').returncode,0)
            self.assertFalse(list(target.rglob('__pycache__')))
            plain=subprocess.run([sys.executable,str(target/'run.py'),'verify-source'],cwd=base,env=environment,capture_output=True,text=True,timeout=30)
            self.assertEqual(plain.returncode,0,plain.stdout+plain.stderr)
            (target/'json.py').write_text("raise AssertionError('SHADOW_MODULE_EXECUTED')\n")
            shadow=subprocess.run([sys.executable,str(target/'run.py'),'verify-source'],cwd=base,env=environment,capture_output=True,text=True,timeout=30)
            self.assertNotEqual(shadow.returncode,0);self.assertNotIn('SHADOW_MODULE_EXECUTED',shadow.stderr)
            (target/'json.py').unlink()
            cache=target/adapter.FAMILY/'__pycache__';cache.mkdir();(cache/'unreviewed.pyc').write_bytes(b'fake bytecode')
            self.assertNotEqual(cli('verify-source').returncode,0)


if __name__=='__main__':unittest.main()
