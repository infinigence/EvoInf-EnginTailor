---
id: metal-mpp-cooperative-operand-contract
op: gemm.projection
technique: kernel-substitution
bottleneck: API-and-lifetime-compatibility
hardware: Apple M4, installed Metal SDK, MLX 0.32.3
regime: Qwen Image projection and staged cooperative operands
verdict: CONDITIONAL
effect: fc20 and fc21 implementation faults preceded fc22 complete exact-RGB wide image at450.927859s; unpaired observation, no accepted gain
evidence: campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc22/ROOT-REVIEW.json
source: campaigns/qwen-image21-m4-flame-12h-20261011-s02/archive/fc20, fc21, fc22; s03/hmz/r28-input-response
date: 2026-10-12
preconditions: Exact installed SDK pinned, operand types and execution scope checked, collective completion and scratch lifetime established before reuse
failure-modes: Unsupported const operand, guessed get_mask API, transferring GEMM scope to cooperative input reductions, treating declarations as a scratch-reuse contract
---

MPP portability depends on the installed API's operand types, execution scope
and lifetime contract. The fc20 const-bfloat implementation failed compilation;
fc21 repaired that fault but failed on the unavailable `get_mask` API. fc22 used
`is_valid_element` and completed with exact decoded RGB. These were implementation
faults, not evidence that MPP cannot help. Their abort durations are not image
latencies. The successful image alone does not establish a speed benefit.

For staged operands, inspect the actual overload validators and selected
implementation route. The s03 R28 SDK audit found device-bfloat/threadgroup-bfloat
routes with FP32 cooperative destinations, but their implementation bodies were
external declarations. Builtin tensor constructor/stride representation and
collective operand-consumption/completion guarantees remained unavailable.
Comments allowing independent thread entry and exit do not prove that shared
scratch can be overwritten after a caller returns. That exact staged design was
parked without a compiler or model trial.

Bind SDK hashes and geometry, verify supported APIs, and establish completion
before scratch reuse. If a deciding contract is missing, request that precise
input or park the design. A successful multi-SIMD GEMM does not establish the
execution scope allowed by cooperative input or reduction APIs in attention.

Bounded installed-SDK audit and unresolved contracts (`../campaigns/qwen-image21-m4-ralph-15h-20261012-s03/hmz/r28-input-response/ROOT-RESPONSE.md`, not distributed).
