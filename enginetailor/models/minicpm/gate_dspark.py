"""Trusted official BF16 DSpark support gate on this experiment's real inputs.

The immutable original scorer is reused. Runtime code is imported only from the
explicit candidate checkout; judge, inputs and corpus stay control-owned.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

CONTROL_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(CONTROL_ROOT))
from enginetailor.models.minicpm.contract import SUITE_PATH, sha256_file, validate_corpus
from enginetailor.models.minicpm.dspark_contract import (
    BLOCK_SIZE, SUPPORTED_MARKOV_W2_PRECISIONS, SUPPORTED_PROPOSALS, REFERENCE_PATH,
    REFERENCE_SHA256, draft_identity, expected_tensor_shapes, verify_width)
from enginetailor.models.minicpm.gate import collect_teacher_forced, score


def clean_commit(worktree):
    worktree = Path(worktree).resolve(strict=True)
    dirty = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all", "--", "enginetailor"],
                                    cwd=worktree, text=True)
    if any(line[3:].endswith((".py", ".so", ".dylib")) for line in dirty.splitlines()):
        raise ValueError("commit runtime source before collecting registered evidence")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=worktree, text=True).strip()


def runtime_modules(worktree):
    worktree = Path(worktree).resolve(strict=True)
    # Protected modules above retain the trusted bytes. Candidate execution
    # modules and their relative dependencies come from one exact worktree.
    for name in ("enginetailor", "enginetailor.models", "enginetailor.models.minicpm"):
        package = sys.modules[name]
        package.__path__ = [str(worktree.joinpath(*name.split(".")))]
    engine = importlib.import_module("enginetailor.models.minicpm.engine")
    dspark = importlib.import_module("enginetailor.models.minicpm.dspark")
    for module in (engine, dspark):
        if not Path(module.__file__).resolve().is_relative_to(worktree):
            raise ValueError("candidate runtime import escaped its pinned checkout")
    return engine, dspark


def contiguous_acceptance(proposals, predictions):
    count = 0
    for proposal, prediction in zip(proposals, predictions):
        if proposal != prediction:
            break
        count += 1
    return count


def check_answer(tokens, eos, budget):
    if (not isinstance(tokens, list) or not 1 <= len(tokens) <= budget
            or any(type(t) is not int or not 0 <= t < 130560 for t in tokens)):
        raise ValueError("DSpark emitted invalid tokens or exceeded its output budget")
    if any(t in eos for t in tokens[:-1]):
        raise ValueError("DSpark published a suffix after EOS")
    return "eos" if tokens[-1] in eos else "length"


def collect_block_teacher_forced(target, cases, *, corrupt=False, width):
    predictions, observations = {}, []
    for case in cases:
        session = target.new_session()
        actual = [session.prefill_top1(case["prompt_token_ids"])]
        tokens = case["token_ids"][:-1]
        for start in range(0, len(tokens), width):
            originals = tokens[start:start + width]
            rows = session.verify_top1(originals)
            if not isinstance(rows, list) or len(rows) != len(originals):
                raise ValueError("verification must retain each target logit row")
            actual.extend(rows)
            observations.append({"id": case["id"], "start": start,
                                 "input_tokens": originals, "predictions": rows})
        if corrupt:
            actual = [(t + 1) % 130560 for t in actual]
        predictions[case["id"]] = actual
    target.synchronize()
    return predictions, observations


class RuntimeAudit:
    """Observe runtime calls and actual cache buffers, independently of counters.

    Rollback is exact prefix identity against the SAME verification buffer.
    No tolerance is applied and no comparison to a reordered recomputation is
    used. Capacity beyond offset is allowed; logical suffix commitment is not.
    """
    def __init__(self, engine):
        self.engine = engine
        self.mx = engine.target_engine.mx
        self.records = []
        self.proposals = []
        # The count the engine actually selected, which the drafter must match
        # per round. Distinct from self.proposals, which accumulates the
        # observed proposal lists.
        self.proposal_count = engine.proposals
        self.draft_records = []
        self.sessions = []
        self.hidden_segments = []
        self.new_session = engine.target_engine.new_session
        self.propose = engine.draft.propose
        self.forward_block = engine.draft.forward_block

    def snapshot(self, cache, offset):
        # BF16->FP32 materialization makes independent immutable buffers before
        # candidate trim/write operations can mutate an array object in place.
        states = [tuple(v[..., :offset, :].astype(self.mx.float32) for v in c.state) for c in cache]
        self.mx.eval(states)
        return states

    def observe_hidden(self, session, before, count):
        taps = session.last_hidden_taps
        if list(taps.shape) != [1, count, 10240] or str(taps.dtype).split(".")[-1] != "bfloat16":
            raise ValueError("actual target tap buffer geometry/precision mismatch")
        frozen = taps.astype(self.mx.float32)
        self.mx.eval(frozen)
        self.hidden_segments.append({"start": before, "end": before + count, "data": frozen})

    def hidden_prefix(self, start, end):
        chunks = []
        while start < end:
            # Later verification recomputes only the previously rejected tail.
            segment = next((s for s in reversed(self.hidden_segments) if s["start"] <= start < s["end"]), None)
            if segment is None:
                raise ValueError("judge has no computed target hidden prefix for draft context")
            until = min(segment["end"], end)
            until = min([until, *(s["start"] for s in self.hidden_segments
                                   if start < s["start"] < until)])
            chunks.append(segment["data"][:, start - segment["start"]:until - segment["start"], :])
            start = until
        if not chunks:
            return self.mx.zeros((1, 0, 10240), dtype=self.mx.float32)
        return self.mx.concatenate(chunks, axis=1)

    def assert_hidden(self, actual, start, end):
        if list(actual.shape) != [1, end - start, 10240]:
            raise ValueError("draft pending/context buffer length mismatch")
        equal = self.mx.array_equal(actual, self.hidden_prefix(start, end))
        self.mx.eval(equal)
        if not equal.item():
            raise ValueError("draft pending/context buffer changed the committed target tap prefix")

    def assert_prefix(self, session, recorded, expected_layers=42):
        offset = session.offset
        if not recorded["before"] <= offset <= recorded["after"]:
            raise ValueError("target rollback offset is outside the computed block")
        if len(session.cache) != expected_layers:
            raise ValueError("runtime must retain every required KV cache")
        for cache, state in zip(session.cache, recorded["states"], strict=True):
            if cache.offset != offset:
                raise ValueError("target layer KV offset diverged")
            for actual, computed in zip(cache.state, state, strict=True):
                if actual.shape[-2] < offset or computed.shape[-2] < offset:
                    raise ValueError("KV prefix is shorter than its logical offset")
                equal = self.mx.array_equal(actual[..., :offset, :], computed[..., :offset, :])
                self.mx.eval(equal)
                if not equal.item():
                    raise ValueError("KV rollback changed the retained computed prefix")

    def __enter__(self):
        def create():
            session = self.new_session()
            self.sessions.append(session)
            verify = session.verify_top1
            prefill = session.prefill_top1
            records = []

            def observed_prefill(tokens):
                result = prefill(tokens)
                self.observe_hidden(session, 0, len(tokens))
                return result

            def observed(tokens):
                if records:
                    self.assert_prefix(session, records[-1])
                    # Only the latest computed buffer is needed for exact
                    # trim checking; keep earlier token/counter observations.
                    records[-1].pop("states")
                before = session.offset
                rows = verify(tokens)
                self.observe_hidden(session, before, len(tokens))
                record = {"before": before, "after": session.offset,
                          "input_tokens": list(tokens), "predictions": list(rows),
                          "states": self.snapshot(session.cache, session.offset)}
                if len(rows) != len(tokens) or session.offset != before + len(tokens):
                    raise ValueError("target verification row/offset mismatch")
                records.append(record)
                self.records.append(record)
                return rows

            session.verify_top1 = observed
            session.prefill_top1 = observed_prefill
            return session

        def forward_block(context_hidden, block_tokens, cache):
            if list(block_tokens.shape) != [1, BLOCK_SIZE]:
                raise ValueError("actual official drafter backbone did not receive seven slots")
            if len(context_hidden.shape) != 3 or context_hidden.shape[0] != 1 or context_hidden.shape[2] != 10240:
                raise ValueError("draft context must contain the five real post-layer taps")
            offsets = [int(c.offset) for c in cache]
            if len(offsets) != 5 or len(set(offsets)) != 1:
                raise ValueError("draft pre-forward KV offsets diverged")
            before = offsets[0]
            context_length = int(context_hidden.shape[1])
            current_target_offset = self.sessions[-1].offset
            if before + context_length != current_target_offset:
                raise ValueError("draft context length does not equal newly committed target consumption")
            self.assert_hidden(context_hidden, before, current_target_offset)
            result = self.forward_block(context_hidden, block_tokens, cache)
            after = before + context_length + BLOCK_SIZE
            if any(c.offset != after for c in cache):
                raise ValueError("draft forward did not compute context plus real seven-slot block")
            self.draft_records.append({"before": before, "after": after,
                                       "retained": before + context_length, "cache": cache,
                                       "states": self.snapshot(cache, after)})
            return result

        def propose(*args, **kwargs):
            before = len(self.draft_records)
            proposals = self.propose(*args, **kwargs)
            if len(self.draft_records) != before + 1:
                raise ValueError("proposal did not execute exactly one actual trained backbone block")
            recorded = self.draft_records[-1]
            cache = recorded["cache"]
            if any(c.offset != recorded["retained"] for c in cache):
                raise ValueError("uncommitted draft block suffix remained in logical KV")
            self.assert_prefix(SimpleNamespace(offset=recorded["retained"], cache=cache), recorded, 5)
            # Retain source-bound observations, release the temporary snapshots.
            recorded.pop("states")
            recorded.pop("cache")
            if (not isinstance(proposals, list) or len(proposals) != self.proposal_count
                    or any(type(t) is not int or not 0 <= t < 130560 for t in proposals)):
                raise ValueError("drafter must propose exactly the selected number of tokens")
            self.proposals.append(list(proposals))
            return proposals

        self.engine.target_engine.new_session = create
        self.engine.draft.propose = propose
        self.engine.draft.forward_block = forward_block
        return self

    def __exit__(self, *args):
        self.engine.target_engine.new_session = self.new_session
        self.engine.draft.propose = self.propose
        self.engine.draft.forward_block = self.forward_block

    def finish(self, result, prompt, eos, budget, proposal_override=None):
        tokens = result["token_ids"]
        reason = check_answer(tokens, eos, budget)
        if result.get("finish_reason") != reason:
            raise ValueError("DSpark finish reason mismatch")
        session = self.engine.last_session.target_session
        if session not in self.sessions:
            raise ValueError("DSpark did not use an observed fresh target session")
        expected_offset = len(prompt) + len(tokens) - 1
        if session.offset != expected_offset:
            raise ValueError("unpublished/EOS suffix advanced target logical state")
        if self.records:
            self.assert_prefix(session, self.records[-1])
        elif any(c.offset != expected_offset for c in session.cache):
            raise ValueError("fresh target cache offset mismatch")
        # Draft projected context may be pending in a BF16 hidden buffer, but
        # committed KV plus that pending prefix must equal target consumption.
        draft = self.engine.last_session
        offsets = [int(c.offset) for c in draft.draft_cache]
        pending = int(draft.pending_context.shape[1])
        if int(draft.pending_context_tokens) != pending:
            raise ValueError("candidate pending-context count differs from actual hidden buffer")
        if len(offsets) != 5 or len(set(offsets)) != 1 or offsets[0] + pending != expected_offset:
            raise ValueError("draft committed/pending context differs from target prefix")
        self.assert_hidden(draft.pending_context, offsets[0], expected_offset)
        derived_accepted = sum(contiguous_acceptance(r["input_tokens"][1:], r["predictions"])
                               for r in self.records)
        if len(self.records) != len(self.proposals):
            raise ValueError("each actual verification must consume one observed draft proposal")
        for i, (record, proposed) in enumerate(zip(self.records, self.proposals, strict=True)):
            expected_proposal = proposal_override if i == 0 and proposal_override is not None else proposed
            consumed = record["input_tokens"][1:]
            if consumed != expected_proposal[:len(consumed)]:
                raise ValueError("target verification did not consume genuine official draft proposals")
        stats = result["stats"]
        expected = {"proposal_calls": len(self.proposals),
                    "proposed_tokens": sum(map(len, self.proposals)),
                    "verify_calls": len(self.records), "accepted_proposals": derived_accepted}
        if any(stats.get(k) != v for k, v in expected.items()):
            raise ValueError("candidate counters disagree with observed calls/target rows")
        if type(stats.get("fallback_calls")) is not int or stats["fallback_calls"] < 0:
            raise ValueError("generation must record explicit fallback count")
        for phase in ("prefill", "draft", "verify", "emit"):
            value = stats.get("timing_ms", {}).get(phase)
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("generation must record finite phase timing")
        return {**expected, "tokens": tokens, "finish_reason": reason,
                "output_tokens_per_verify": len(tokens) / len(self.records) if self.records else 0,
                "target_offset": expected_offset, "draft_offsets": offsets,
                "pending_context_tokens": pending,
                "draft_blocks": self.draft_records,
                "verification": [{k: v for k, v in r.items() if k != "states"} for r in self.records],
                "genuine_draft_proposals": self.proposals}


def audited_generate(engine, prompt, *, budget, eos, proposal_override=None):
    with RuntimeAudit(engine) as audit:
        result = engine.generate(prompt, max_new_tokens=budget, eos_token_ids=list(eos),
                                 proposal_override=proposal_override)
        observation = audit.finish(result, prompt, set(eos), budget, proposal_override)
    return result, observation


def block_fixture(target, prompt, count):
    """Judge-owned causal fixed point in the SAME verification shape as the run.

    `count` is the engine's selected proposal count, so the fixture is built at
    the width the round actually verifies rather than at the drafter geometry.

    Each iteration fixes another causal position. No single-token/multirow
    bit-identity requirement is introduced; the independent numerical scorer
    still permits its prospectively fixed rare rounding differences.
    """
    proposals = [0] * count
    for _ in range(verify_width(count) + 1):
        session = target.new_session()
        anchor = session.prefill_top1(prompt)
        predictions = session.verify_top1([anchor, *proposals])
        if predictions[:-1] == proposals:
            return [anchor, *proposals], predictions
        proposals = predictions[:-1]
    raise ValueError("causal block-shaped fixture did not reach a stable prefix")


def edge_positions(count):
    """Fixture slots that must be distinct, derived from the selected count.

    Slot 0 is the anchor and slots 1..count are the proposals, so this asks for
    the anchor, the first proposal, the two around the middle and the last. At
    seven this is the historical (0, 1, 3, 4, 7); narrower counts collapse the
    duplicates away rather than demanding slots the round does not have.
    """
    return sorted({0, 1, count // 2, count // 2 + 1, count})


def acceptance_patterns(count):
    """None, partial and all-accept, as positions within the selected count."""
    return sorted({0, count // 2, count})


def check_edges(engine, cases):
    # Prospective deterministic fixture selection: first suite question with
    # enough output and distinct first occurrences for anchor, first/middle/
    # final proposal, partial replacement and the independently derived bonus.
    # These are protocol edges; this does not filter any acceptance input.
    count = engine.proposals
    width = verify_width(count)
    required = edge_positions(count)
    for case in cases:
        if len(case["token_ids"]) < width + 1:
            continue
        prompt = case["prompt_token_ids"]
        expected, fixture_predictions = block_fixture(engine.target_engine, prompt, count)
        if (all(expected.index(expected[i]) == i for i in required)
                and fixture_predictions[-1] not in expected):
            break
    else:
        raise ValueError("suite has no distinct model-derived EOS fixture for all required positions")
    rows = []
    for accepted in acceptance_patterns(count):
        proposals = expected[1:count + 1].copy()
        if accepted < count:
            proposals[accepted] = (proposals[accepted] + 1) % 130560
        result, observation = audited_generate(engine, prompt, budget=width + 1, eos=[],
                                               proposal_override=proposals)
        first = observation["verification"][0]
        if first["input_tokens"] != [expected[0], *proposals]:
            raise ValueError("forced proposal test did not reach actual target verification")
        derived = contiguous_acceptance(proposals, first["predictions"])
        if derived != accepted or not observation["proposal_calls"]:
            raise ValueError("model-backed forced acceptance pattern was not exercised")
        published = [expected[0], *proposals[:derived], first["predictions"][derived]]
        if result["token_ids"][:len(published)] != published:
            raise ValueError("accept/reject replacement publication mismatch")
        rows.append({"test": f"accepted-prefix-{accepted}", **observation})
        eos = first["predictions"][derived]
        if eos in published[:-1]:
            raise ValueError("replacement/bonus EOS fixture collapsed to an earlier position")
        stopped, eos_observation = audited_generate(engine, prompt, budget=width + 1, eos=[eos],
                                                    proposal_override=proposals)
        if stopped["token_ids"] != published:
            raise ValueError("independently derived replacement/bonus EOS publication mismatch")
        label = "bonus-eos-all-accept" if accepted == count else f"replacement-eos-accepted-{accepted}"
        rows.append({"test": label, **eos_observation})
    for budget in range(1, width + 2):
        _, observation = audited_generate(engine, prompt, budget=budget, eos=[])
        if len(observation["tokens"]) != budget:
            raise ValueError("output tail did not exactly honor the requested budget")
        rows.append({"test": f"budget-{budget}", **observation})
    # Judge-selected stopping IDs simulate EOS at actual model-derived slots;
    # the target computation remains real and the trained drafter still
    # computes its seven rows whatever count is offered.
    for index in [i for i in edge_positions(count) if i != count // 2 + 1]:
        eos = expected[index]
        first_occurrence = expected.index(eos)
        if first_occurrence != index:
            raise ValueError("EOS fixture silently collapsed its required position")
        result, observation = audited_generate(engine, prompt, budget=width + 1, eos=[eos],
                                               proposal_override=expected[1:count + 1])
        if result["token_ids"] != expected[:first_occurrence + 1]:
            raise ValueError("EOS block boundary differs from independently derived prefix")
        rows.append({"test": f"model-derived-eos-slot-{index}", **observation})
    # Reversed and repeated fresh requests must reproduce each own diagnostic
    # output. This checks request isolation, not BF16-vs-oracle token identity.
    prompts = [cases[0]["prompt_token_ids"], prompt]
    first = [audited_generate(engine, p, budget=width, eos=[])[0]["token_ids"] for p in prompts]
    reverse = [audited_generate(engine, p, budget=width, eos=[])[0]["token_ids"] for p in reversed(prompts)]
    repeat = audited_generate(engine, prompts[0], budget=width, eos=[])[0]["token_ids"]
    if first != list(reversed(reverse)) or repeat != first[0]:
        raise ValueError("request state leaked between fresh DSpark sessions")
    rows.append({"test": "fresh-reversed-repeated", "outputs": first})
    # Fill the context so the last emitted token lands exactly on 4095, which is
    # what makes the final round hit the 4096 cap and exercise the truncating
    # `min(proposals + 1, 4096 - before)`. The prompt length follows the budget,
    # which follows the selected width; at seven proposals this is the
    # historical 4087.
    span = 4096 - (width + 1)
    boundary = (prompt * ((span + len(prompt) - 1) // len(prompt)))[:span]
    _, observation = audited_generate(engine, boundary, budget=width + 1, eos=[])
    if not observation["verification"] or observation["target_offset"] != 4095:
        raise ValueError("valid context boundary did not exercise anchor/verification/tail")
    rows.append({"test": "valid-4096-span", **observation})
    for length, budget in ((4096, 1), (4095, 2)):
        try:
            engine.generate([prompt[0]] * length, max_new_tokens=budget, eos_token_ids=[])
        except ValueError:
            pass
        else:
            raise ValueError("unsupported context/output span did not fail explicitly")
    rows.append({"test": "context-overflow-rejected"})
    return rows


def run(snapshot, draft_snapshot, *, runtime_worktree=CONTROL_ROOT, corrupt=False,
        reference_path=REFERENCE_PATH, suite_path=SUITE_PATH):
    corpus = validate_corpus(reference_path, suite_path, snapshot, expected_sha256=REFERENCE_SHA256)
    identity = draft_identity(draft_snapshot)
    source = clean_commit(Path(runtime_worktree))
    _, runtime = runtime_modules(runtime_worktree)
    engine = runtime.DSparkEngine(snapshot, draft_snapshot, variant="candidate",
                                  block_size=BLOCK_SIZE, lookup=False)
    try:
        if engine.target_engine.weight_dtypes != {"bfloat16"} or engine.draft.weight_dtypes != {"bfloat16"}:
            raise ValueError("target and actual loaded draft must remain BF16")
        loaded = engine.draft.loaded_tensors
        shapes = expected_tensor_shapes()
        if set(loaded) != set(shapes) or any(
                list(loaded[k].shape) != shape or str(loaded[k].dtype).split(".")[-1] != "bfloat16"
                for k, shape in shapes.items()):
            raise ValueError("actual loaded official drafter tensor dtype/geometry mismatch")
        if (engine.block_size != BLOCK_SIZE or engine.lookup is not False
                or engine.proposals not in SUPPORTED_PROPOSALS
                or engine.markov_w2_precision not in SUPPORTED_MARKOV_W2_PRECISIONS):
            # The drafter geometry stays pinned at seven rows, which is what it
            # was trained for and what its config.json declares. The proposal
            # count is separate: the audit below derives its verification width,
            # fixture slots and acceptance patterns from the selected count, so
            # this gate certifies whichever supported count the engine reports
            # rather than only the full seven. The Markov projection's runtime
            # precision is read the same way, and for the same reason: the
            # BF16 pins above check the checkpoint and cannot see it, so
            # without this the receipt would not say which kernel ran.
            raise ValueError("unsupported drafter block/proposal/lookup/precision selection")
        width = verify_width(engine.proposals)
        off_predictions, timings = collect_teacher_forced(engine.target_engine, corpus["cases"], corrupt=corrupt)
        block_predictions, block_rows = collect_block_teacher_forced(engine.target_engine, corpus["cases"],
                                                                     corrupt=corrupt, width=width)
        off, block = score(corpus["cases"], off_predictions), score(corpus["cases"], block_predictions)
        negative = score(corpus["cases"], {c["id"]: [(t + 1) % 130560 for t in c["token_ids"]]
                                                for c in corpus["cases"]})
        actual = []
        for case in corpus["cases"]:
            started = time.perf_counter()
            result, observation = audited_generate(engine, case["prompt_token_ids"], budget=256,
                                                   eos=corpus["eos_token_ids"])
            actual.append({"id": case["id"], "result": result, "observed": observation,
                           "latency_ms": (time.perf_counter() - started) * 1000})
        if not sum(r["observed"]["proposal_calls"] for r in actual):
            raise ValueError("no genuine official drafter participation")
        if not sum(r["observed"]["accepted_proposals"] for r in actual):
            raise ValueError("no actual draft proposal accepted by the target")
        edges = check_edges(engine, corpus["cases"])
        peak = engine.target_engine.mx.get_peak_memory()
        if peak > 17179869184:
            raise ValueError("DSpark peak allocation exceeds16GiB")
    finally:
        engine.close()
    if clean_commit(Path(runtime_worktree)) != source:
        raise ValueError("candidate source changed during the registered gate")
    passed = off["passed"] and block["passed"] and not negative["passed"]
    result = {"schema_version": 1, "source_commit": source,
              "trusted_gate_sha256": sha256_file(__file__), "reference_sha256": REFERENCE_SHA256,
              "suite_sha256": corpus["suite_sha256"], "draft": identity,
              "proposals": engine.proposals,
              "markov_w2_precision": engine.markov_w2_precision,
              "off_teacher_forced": off, "block_teacher_forced": block,
              "block_rows": block_rows, "negative_control_rejected": not negative["passed"],
              "generation": actual, "edges": edges, "peak_memory_bytes": peak,
              "generation_latency_scope": "instrumented support audit; includes judge cache snapshots, not speed admission",
              "timing_samples_ms_per_token": [t["ms_per_token"] for t in timings],
              "passed": passed, "corrupt": corrupt}
    print("MEASUREMENT_JSON " + json.dumps(result, sort_keys=True), flush=True)
    control_passed = not off["passed"] and not block["passed"] and not negative["passed"]
    ok = control_passed if corrupt else passed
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
