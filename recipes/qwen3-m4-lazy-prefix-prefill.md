---
id: qwen3-m4-lazy-prefix-prefill
op: e2e.pipeline
technique: deferred-sync
bottleneck: host-sync
hardware: Apple M4, MLX BF16
regime: prefill B=1, prompt 1-513 at chunk 512, synchronized decode
verdict: CONDITIONAL
effect: Independent complete-answer 214.813499 -> 213.283103 ms (ratio 0.992878, upper95 0.998216), TTFT/TPOT guards pass, all 16 answers unchanged
evidence: All 16 answers unchanged, integrated 84ab19d7; narrow native filter (1 < len <= 513 at chunk 512) and incomplete full-step/host-feedback coverage keep it CONDITIONAL
source: metal-library catalog migration + qwen3-m4-lazy-prefix-prefill
date: 2026-10-31
preconditions: Only fresh native single-chunk B1 prefix with 1<len<=513 and chunk 512; retain prefix KV roots until final token completion or exception/early-close drain
code: enginetailor/models/mlx/m4/prefill_schedule.py:LazyPrefillSession,LazyPrefillSession.prefill_logits,LazyPrefillSession.top1,LazyPrefillSession.materialize_logits,LazyPrefillSession.close
---

Submit the native prefix chunk asynchronously and defer its wait to first-token completion: keep the submitted prefix KV roots owned until the inherited top1 boundary (which evaluates logits and all cache roots, synchronizes and retires the scalar) or an explicit exception/early-close drain. Only a fresh native single-chunk prefill with 1 < len <= 513 at chunk 512 is eligible; every other chunk size stays on the native session. Independent complete-answer 214.813499 -> 213.283103 ms (ratio 0.992878, upper95 0.998216), TTFT/TPOT guards pass, all 16 answers unchanged, integrated 84ab19d7. The narrow native filter and incomplete full-step/host-feedback coverage keep it CONDITIONAL, and kernel-time overlap is never equated with a complete-answer gain.

Source records a narrow native filter and requires full HTTP/quality source confirmation; do not equate kernel-time overlap with complete-answer gain.
