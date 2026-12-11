---
id: qwen3-token-lookahead-kv-presizing
op: e2e.pipeline
technique: kv-presize-async-lookahead
bottleneck: queue-submission
hardware: Apple M4, MLX BF16
regime: decode, B=1, 1K/4K/16K context
verdict: CONDITIONAL
effect: Screening TPOT 15.904/19.813/34.959 -> 14.730/18.797/33.700 ms at 1K/4K/16K with all 128 tokens exact in 18 paired requests; registered m4ctx-pipelined-generate suite TPOT 70.747 -> 67.509 ms but rejected by semantic review
evidence: 18 paired screening requests with exact 128-token outputs; registered run passed gate/control numerically but was rejected by SEMANTIC review, so a screening gain is not acceptance and the composed context task remains unqualified
source: metal-library catalog migration + qwen3-token-lookahead-kv-presizing
date: 2026-10-31
preconditions: Fresh request-owned native KV, rounded capacity, 4096-token prefix chunks, one token lookahead, token-only async_eval; allocation remains within TTFT and written-prefix visibility is preserved
code: enginetailor/models/mlx/candidate_fusion.py:generate_tokens,_prefill_logits
---

Pre-size the request-owned KV to a rounded cache step, prefill in 4096-token cache-only chunks, and issue async_eval on the single next token (one token of lookahead) so decode evaluates token dependencies only -- evaluating separate KV views can prevent backing-buffer donation. Screening TPOT 15.904/19.813/34.959 -> 14.730/18.797/33.700 ms at 1K/4K/16K with all 128 tokens exact in 18 paired requests; allocation stays inside TTFT and upstream updates expose only written rows. The registered m4ctx-pipelined-generate run then passed gate/control numerically (70.747 -> 67.509 ms suite TPOT) but was rejected by SEMANTIC review, so a screening gain is not acceptance and the composed context task remains unqualified.

Module header still marks composed context task pending. Recorded per-case screens do not qualify whole declared range; do not evaluate extra cache views if that prevents donation.
