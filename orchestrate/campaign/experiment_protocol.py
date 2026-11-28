"""Bind advisory feedback to compiled TASKs and one existing measurement schema.

This reader does not execute a gate or certify acceptance. An unsupported gate
keeps its numeric result unknown, even when the controller recorded green.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import statistics

from orchestrate.gate_registry import capability
from .experiment_files import check_binding, contained_path, file_sha, read_json

REALQA_GATE = "enginetailor.models.mlx.gate_realqa"
REALQA_METRIC = "equal_category_geomean_complete_answer_e2e_ms"
TEXT_AGENT_GATE = "enginetailor.models.mlx.gate_agent_text"


def protocol_for(contract: dict) -> dict | None:
    module = contract["acceptance"]["gate_module"]
    registered = capability(module)
    if module not in {REALQA_GATE, TEXT_AGENT_GATE} or not registered.trusted_entry:
        return None
    # The existing declaration is CPU-only. Do not import or instantiate a runner.
    if module == TEXT_AGENT_GATE:
        from enginetailor.models.mlx.agent_text_protocol import PROTOCOL, METRIC
    else:
        from enginetailor.models.mlx.bench_realqa import PROTOCOL
        METRIC = REALQA_METRIC

    return {"id": PROTOCOL["schema"], "gate_module": module,
            "metric_name": METRIC, "direction": "lower",
            "measurement_boundary": PROTOCOL["primary"],
            "state_protocol": PROTOCOL["generation"],
            "protocol": copy.deepcopy(PROTOCOL)}


def _semantic_contract(contract: dict) -> dict:
    return {key: value for key, value in contract.items() if key != "source"}


def capture_plan(repo: Path, document: dict) -> dict:
    from orchestrate.task_contract import compile_task_contract

    path = contained_path(repo, document["task_path"])
    before = file_sha(path)
    contract = compile_task_contract(path, strict=True, repo_root=repo)
    if before != file_sha(path) or contract["source_sha256"] != before:
        raise ValueError("TASK changed while recording the plan")
    if document["metric_name"] != contract["benchmark"]["primary_metric"]:
        raise ValueError("plan metric differs from the compiled TASK")
    protocol = protocol_for(contract)
    if protocol:
        for key in ("metric_name", "measurement_boundary", "state_protocol"):
            if document[key] != protocol[key]:
                raise ValueError(f"plan {key} differs from the registered protocol")
        if contract["benchmark"]["direction"] != protocol["direction"]:
            raise ValueError("TASK metric direction differs from the registered protocol")
    return {"path": document["task_path"], "sha256": before,
            "contract": _semantic_contract(contract), "measurement_protocol": protocol}


def dispatched_contract(repo: Path, task: dict) -> dict:
    material = task["task_material"]
    paths = {}
    for name in ("task", "contract"):
        raw = material[name + "_snapshot"]
        absolute = Path(raw)
        relative = str(absolute.relative_to(repo.resolve())) if absolute.is_absolute() else raw
        paths[name] = check_binding(repo, {"path": relative,
                                         "sha256": material[name + "_sha256"]})
    contract = read_json(paths["contract"])
    if contract.get("source_sha256") != material["task_sha256"]:
        raise ValueError("dispatch TASK and compiled contract disagree")
    return _semantic_contract(contract)


def plan_binding(repo: Path, record: dict | None, task: dict, *, check: bool) -> dict:
    if not record:
        return {"status": "no_plan"}
    if not check:
        return {"status": "not_checked"}
    if record["plan"]["schema_version"] == 1:
        return {"status": "unbound_legacy", "reason": "v1 has no TASK snapshot"}
    try:
        snapshot = record["task_snapshot"]
        check_binding(repo, snapshot)
        if task and dispatched_contract(repo, task) != snapshot["contract"]:
            raise ValueError("dispatched TASK differs from the prospective TASK")
        protocol = snapshot["measurement_protocol"]
        if protocol is None:
            return {"status": "unsupported", "task_contract": "matched" if task else "prospective",
                    "reason": "this gate has no advisory measurement adapter"}
        if protocol != protocol_for(snapshot["contract"]):
            raise ValueError("registered protocol changed after the plan")
        return {"status": "matched" if task else "prospective", "protocol_id": protocol["id"],
                "task_contract": "matched" if task else "prospective"}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {"status": "invalid", "error": str(exc)}


def _positive(value) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("measurement requires finite positive values")
    return float(value)


def _faithful_record(receipt_path: Path, receipt: dict, module: str) -> dict | None:
    for prefix in ("tools", "source", "inputs"):
        before, after = receipt[prefix + "_before"], receipt[prefix + "_after"]
        if not isinstance(before, list) or before != after or any("error" in item for item in before):
            raise ValueError("historical verification bindings disagree")
    gate_path = module.replace(".", "/") + ".py"
    gates = [item for item in receipt["tools_before"] if item.get("path") == gate_path]
    if len(gates) != 1 or not gates[0].get("sha256"):
        raise ValueError("receipt does not bind the registered gate bytes")
    raw = receipt["raw_output"]
    if len(raw) != 2 or {item["path"] for item in raw} != {"stdout.log", "stderr.log"}:
        raise ValueError("receipt must bind both raw streams")
    for item in raw:
        check_binding(receipt_path.parent, item)
    faithful = []
    with (receipt_path.parent / "stdout.log").open() as stream:
        while line := stream.readline(2 * 1024 * 1024 + 1):
            if len(line) > 2 * 1024 * 1024:
                raise ValueError("measurement line exceeds 2 MiB")
            if not line.startswith("MEASUREMENT_JSON "):
                continue
            record = json.loads(line[len("MEASUREMENT_JSON "):])
            if not isinstance(record, dict):
                raise ValueError("measurement must be an object")
            if record.get("trusted_gate_sha256") == gates[0]["sha256"] and record.get("corrupt") is False:
                faithful.append(record)
    if len(faithful) > 1:
        raise ValueError("receipt contains multiple faithful measurements")
    return faithful[0] if faithful else None


def _quartet_values(paired: dict, protocol: dict) -> dict:
    quartets = paired["quartets"]
    if not isinstance(quartets, list) or len(quartets) != len(protocol["quartets"]):
        raise ValueError("measurement lacks the complete fixed quartet draw")
    values = {"base": [], "candidate": []}
    for index, quartet in enumerate(quartets):
        if quartet["quartet"] != index or quartet["order"] != protocol["quartets"][index]:
            raise ValueError("measurement quartet order differs")
        for role in values:
            scores = quartet["scores_ms"][role]
            if not isinstance(scores, list) or len(scores) != 2:
                raise ValueError("each quartet needs two scores for each source")
            values[role].extend(_positive(score) for score in scores)
    return {role: math.exp(statistics.mean(math.log(value) for value in scores))
            for role, scores in values.items()}


def measurement(repo: Path, task: dict, receipt_path: Path, receipt: dict) -> dict:
    """Read one controller-bound draw. Manager records are not inputs."""
    result = {"status": "unavailable", "metric": None, "measurement_completion": "unknown"}
    material = task.get("task_material") or {}
    if not all(key in material for key in ("task_snapshot", "task_sha256", "contract_snapshot", "contract_sha256")):
        return {**result, "reason": "historical task has no complete dispatch snapshot"}
    try:
        contract = dispatched_contract(repo, task)
        protocol = protocol_for(contract)
        if protocol is None:
            return {**result, "status": "unsupported", "reason": "no adapter for the registered gate"}
        if receipt.get("selected_gate") != protocol["gate_module"]:
            raise ValueError("receipt and TASK select different gates")
        if receipt.get("source_tools_unchanged") is not True:
            raise ValueError("receipt does not establish unchanged measurement sources")
        if (contract["benchmark"]["primary_metric"] != protocol["metric_name"]
                or contract["benchmark"]["direction"] != protocol["direction"]):
            raise ValueError("TASK and measurement metric disagree")
        measured = _faithful_record(receipt_path, receipt, protocol["gate_module"])
        if measured is None:
            return {**result, "reason": "no complete faithful measurement record"}
        schema = "enginetailor.text_agent_gate.v1" if protocol["gate_module"] == TEXT_AGENT_GATE else "enginetailor.realqa_gate.v1"
        if (measured.get("schema") != schema
                or measured.get("source_commit") != task["candidate_commit"]):
            raise ValueError("measurement schema or candidate differs")
        paired = measured.get("paired")
        if paired is None:
            return {**result, "measurement_completion": "not_reached",
                    "reason": "faithful gate returned without a paired measurement"}
        mode = measured.get("mode")
        if mode not in {"gain", "qualify", "calibrate"}:
            raise ValueError("unsupported RealQA measurement mode")
        argv = contract["acceptance"]["argv"]
        modes = [arg.split("=", 1)[1] for arg in argv if arg.startswith("--mode=")]
        if (modes or ["gain"]) != [mode]:
            raise ValueError("measurement mode differs from TASK")
        base = task["base_commit"] if mode == "gain" else task["candidate_commit"]
        if paired.get("base_commit") != base or paired.get("candidate_commit") != task["candidate_commit"]:
            raise ValueError("measurement source pair differs from TASK")
        expected = protocol["protocol"]
        encoded = json.dumps(expected, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        if paired.get("protocol") != expected or paired.get("protocol_sha256") != hashlib.sha256(encoded).hexdigest():
            raise ValueError("measurement protocol or boundary differs")
        metric = measured["metric"]
        if metric.get("name") != protocol["metric_name"] or metric.get("direction") != protocol["direction"]:
            raise ValueError("measurement metric differs from registered protocol")
        before, after = (_positive(metric[key]) for key in ("base_ms", "candidate_ms"))
        ratio = _positive(metric["candidate_base_ratio"])
        if protocol["gate_module"] == TEXT_AGENT_GATE:
            pairs = paired["pairs"]
            if (len(pairs) != len(expected["pairs"])
                    or [(pair["pair"], pair["order"]) for pair in pairs] != list(enumerate(expected["pairs"]))):
                raise ValueError("text-agent pairs differ from the fixed order")
            computed = {role: math.exp(statistics.mean(math.log(_positive(pair["scores_ms"][role]))
                                                      for pair in pairs)) for role in ("base", "candidate")}
        else:
            computed = _quartet_values(paired, expected)
        if (not math.isclose(ratio, after / before, rel_tol=1e-9)
                or not math.isclose(before, computed["base"], rel_tol=1e-9)
                or not math.isclose(after, computed["candidate"], rel_tol=1e-9)
                or paired["primary_values_ms"] != {"base": metric["base_ms"], "candidate": metric["candidate_ms"]}
                or paired["candidate_base_ratio"] != metric["candidate_base_ratio"]):
            raise ValueError("measurement values and ratio disagree")
        return {"status": "available", "measurement_completion": "complete",
                "metric": {"name": protocol["metric_name"], "direction": protocol["direction"],
                           "base_value": before, "candidate_value": after, "unit": "ms",
                           "gain_percent": 100 * (1 - ratio) if mode == "gain" else None,
                           "base_commit": base, "candidate_commit": task["candidate_commit"],
                           "mode": mode, "protocol_id": protocol["id"],
                           "measurement_boundary": protocol["measurement_boundary"],
                           "state_protocol": protocol["state_protocol"],
                           "authority": "controller-bound historical measurement; not new acceptance"}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        return {**result, "status": "invalid", "error": str(exc)}
