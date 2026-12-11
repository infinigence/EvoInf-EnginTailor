---
id: mlx-lazy-node-construction-is-not-submission
op: e2e.pipeline
technique: scheduling
bottleneck: queue-submission
hardware: Apple M1 Pro
regime: Clef per-call BF16 MLP decode plus native GDN, B1, T1/128/512/2048
verdict: CONDITIONAL
effect: r05/r06 preserve frozen output/state fidelity; neither passes all four timing cells; r06 has positive evidence in two cells only
evidence: docs/research/layer-optimization-20261013/evidence/clef/r05.json and r06.json
source: archived r05/r06 commits in docs/research/layer-optimization-20261013/CATALOG.json
date: 2026-10-13
preconditions: independent work exists, every required decode remains inside run, stream lifetime and dependency boundaries explicit
failure-modes: inferring overlap from Python source order, hidden persistent dense weights, extra synchronization costs, memory contention, selecting post-hoc winning shapes
transfer: Qwen3-0.6B/M4 16K prefill 2026-11-05 RE-VERIFIED: the probe built the logits nodes (patch fired, last widths 1024 vs 151936) but the cache_state window showed -7.54 ms (noise); forcing mx.eval(chunk_logits) submitted them for +1906.80 ms (+14.21 %) — construction and submission remain separate boundaries on M4 too; applegpu_g17d/Inkling-2-Mini MLX 0.32.4 2026-11-24 HELD (decode built step t+1 lazily but submitted after the host read; explicit async_eval before .item() was the boundary that paid, judge trial 15; same lesson within a cycle: split-submitted MTP verify, trial 50, see mlx-split-submit-speculative-verify)
code: enginetailor/models/mlx/runtime.py:MlxSession,MlxSession.append_logits,MlxSession.materialize_logits,MlxSession.top1; enginetailor/models/mlx/m4/runtime.py:MlxSession,MlxSession.append_logits,MlxSession.top1
---
# Constructing a lazy node does not prove that it was submitted early

Separate stream selection, graph construction, async evaluation and final synchronization. The r05 reference creates decode nodes before GDN. The r06 reference adds explicit batched asynchronous evaluation. This is a different submission boundary, not proof of physical overlap or recoverable critical-path cost.

All three affine Q4/group64 matrices still decode to BF16 per call. Dense-array lifetime, extra queue/fence work and contention are costs to measure. The ordinary full-call evaluator completes output and both states.

The preserved trials reject an all-shape improvement. r06's partial positive results do not authorize a shape-selected implementation or explain the limiter. Reopen only with a material change and a new prospective task; retain full raw calls and the native rollback.

**catalog: mlx-session-lazy-graph-state-ownership.** One fresh cache per request; chunk-prefill then final-token geometry, with prediction and cache state explicitly evaluated before synchronization or scalar retirement. The session wrapper is scheduling/timing-boundary reference only and carries no separate optimization result of its own.
