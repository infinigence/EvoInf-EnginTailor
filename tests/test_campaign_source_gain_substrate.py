"""Shared merge policy must remain usable without any concrete model family."""
import json
from pathlib import Path
import subprocess
import sys


def test_legacy_decisions_do_not_import_absent_model_family(tmp_path):
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({"acceptance": {"gate_module": "enginetailor.models.llama.gate"}}))
    script = """
import importlib.abc,json,sys
class AbsentFamily(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith('enginetailor.models.'):
            raise ModuleNotFoundError('model family intentionally absent in substrate', name=fullname)
sys.meta_path.insert(0,AbsentFamily())
from orchestrate.campaign import merge
summary={'present':True,'task_done':True,'verdict':'STOP','gate':'PASS'}
for task in ({},{'task_material':{'contract_snapshot':sys.argv[1]}}):
    assert merge.decide_for_task(summary,True,task)==merge.decide(summary,True)
print('ABSENT FAMILY LEGACY POLICY PASS')
"""
    result = subprocess.run([sys.executable, "-c", script, str(contract)],
                            cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "ABSENT FAMILY LEGACY POLICY PASS" in result.stdout
