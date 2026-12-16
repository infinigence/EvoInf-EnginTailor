# Qwen3.5-4B with the DLite speculative draft on the Apple M4, BF16, serial B1

One target: `Qwen/Qwen3.5-4B` revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` (32 layers: 24 Gated
DeltaNet, 8 full attention, hidden 2560, tied 248320-token embedding) on an Apple M4 16 GB GPU in BF16,
decoded greedily with the `SJTU-DAI-Sys/Qwen3.5-4B-DLite` draft (revision
`bf98d74ae84ac9cd74219a73b4a603f16ff42332`, MIT, 0.6B parameters) through
`enginetailor.models.qwen35_dlite`. One request at a time, fresh state, no thinking.

## Engine

The draft reads the target's hidden states at 12 layers for the current anchor position and keeps no
draft KV history. A 5-layer bidirectional block over the anchor and 7 MASK slots feeds a low-rank RNN
sequential head that proposes 7 tokens. The target verifies the anchor plus the 7 proposals in one 8-row
forward; the longest prefix equal to the target's own argmax is kept, followed by the target's next token.
On partial acceptance the Gated DeltaNet and conv states are restored and the kept rows are re-run, as in
the upstream release. The MLX draft port matched the upstream PyTorch CPU proposals on 27 of 28 tokens.

Weights stay outside the repository: target files and draft files are pinned by sha256 in
`enginetailor/models/qwen35_dlite/contract.py`.

## Workload

`workload.json` freezes 26 cases with their tokenized prompts (chat template applied, thinking off) and
prompt-id hashes:

- 16 short agent cases from `targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json`: tool use, coding,
  retrieval and conversation, each in Chinese and English, 64 to 2115 prompt tokens.
- 10 long-context cells from the corpus in `corpus/`: documents at 1K, 2K, 4K, 8K, 16K and 32K, and agent
  at 4K, 8K, 16K and 32K input tokens. The corpus is this repository's own documentation at revision
  `a3820b4`; `corpus/README.md` describes it and `corpus/sources.json` pins every document by `sha256`.

Every case generates up to 256 tokens and stops at EOS (248044 or 248046).

Ten cases carry the timing weights (owner 2026-10-29: agent-type work about 60 %, retrieval, documents and
conversation about 40 %): agent-4K and agent-8K 0.15 each; tool-zh-search, tool-en-route, code-en-test and
code-zh-fix 0.075 each; retrieve-en-summary, history-zh-plan, documents-2K and documents-8K 0.10 each. The
other 16 cases are zero-weight guards measured in final qualification.

## Correctness

- `reference/originals.json`: stock mlx-lm greedy answers for all 26 cases, the frozen originals for
  complete-answer semantic review.
- `reference/oracle.json`: the same BF16 weights with FP32 activations and logits, teacher-forced along each
  original answer; FP32 argmax and top-1/top-2 margin at every answer position.
- Registered gate `enginetailor.models.qwen35_dlite.gate_final` (owner rule 2026-10-29, DSpark style):
  teacher-forced through the candidate's prefill and 8-row verification, the candidate argmax agrees with the
  FP32 oracle at 98 % or more of positions overall and in each language; every token the candidate's
  speculative `generate` emits agrees with the candidate's own verification argmax at 98 % or more;
  `--negative-control` shifts every prediction and must be rejected. Bit-identity with single-row decode is
  not required: BF16 8-row verification legitimately changes near-tied argmaxes.
- Complete original/candidate answer pairs are reviewed for semantic equivalence; the numerical gate does not
  replace that review.
- `reference/gate.receipt.json` and `reference/control.receipt.json` record the registered gate and its
  negative control as they ran on the target device. [CALIBRATION.md](CALIBRATION.md) reports them.

Calibration and known answers: [CALIBRATION.md](CALIBRATION.md).

## Timing

`enginetailor.models.qwen35_dlite.bench`: candidate tree against a detached baseline worktree, one fresh
process per visit, ABBA/BAAB blocks, `rank_stats.timing_verdict` with the timing weights, optional A/A twin.
A visit times one speculative generation of each of the 10 timing cases after a short warmup.

`enginetailor.models.qwen35_dlite.baseline`: the baseline-only companion for campaign windows. It measures
a detached worktree at `--baseline-ref` (the installed rollback path) with `--cases
timing|all|guards|group:<name>|<ids>` and `--rounds` valid ABBA/BAAB blocks; the default `--arms
baseline,twin` is a same-tree A/A calibration and never claims a candidate speedup. Candidate admission
remains `gate_final`, `bench.py` and the complete-answer semantic review. Campaign gate/regression
scaffolding: `experiments/dlite-prefill-ane-20261113/`.

## Scope

Out of scope: other chips, batching and concurrency, prefix or KV reuse across requests, sampling, thinking
mode and the ANE.
