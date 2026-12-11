---
id: token-truncation-speeds-attention-but-fails-long-infographic-semantic-review
op: attention.prefill
technique: layout-change
bottleneck: compute-bound
hardware: M4 (Mac mini 16 GB)
regime: diffusion denoise, B1, 1024x1024, image_kv=4096 + text_kv 55..2034, 10-40 steps
verdict: ANTI
effect: 10-step paired long-zh (4,278 chars) baseline (max_length 2048) -> token-cap 512: text_kv 2,034 -> 498, mean per-step 22.31 -> 21.14 s (-1.17 s, -5.2%), text_cache 20.68 -> 7.39 s (-64%), generate 255.68 -> 229.91 s (-10.1%), peak 6.00 -> 5.99 GB / swap flat; forced-eval locus shows attention +1.45 s/step (8.53 -> 9.97) while MLP is text-length-invariant (12.58 s). BUT long-zh same-seed semantic review FAIL 5/5 dims (PSNR 11.685 dB, SSIM 0.71765, OCR full/lines unequal) -> falsifier L2 FIRED. A007 four-case reviewed-tolerance-v1 bit-exact PASS because all four prompts are <512 tokens (lever is a no-op there)
evidence: pre-registered #200 comment 6686828658; runs/qwen-image21-round12-long-prompt-per-step-20261106/RESULT.md §2-§4; raw receipts experiments/qwen-image21-timeline-m4-20261105/runs/round12/ (local)
source: runs/qwen-image21-round12-long-prompt-per-step-20261106
date: 2026-11-06
model-scope: Qwen-Image-2.1 diffusion T2I (mflux) with concatenated text+image SDPA; tokenizer max_length/truncation
preconditions: single long prompt whose text_kv dominates the per-step attention delta; the prompt is already near or over the stock token cap so truncation is lossy; a semantic bar (reviewed-tolerance-v1 / OCR / agent review) that can see the loss; NOT for repeated same-prompt requests (in-process prompt-embedding and text-KV caches already make text_cache ~0 there)
failure-modes: pricing the lever from short-prompt A007 only (bit-exact control, never exercises truncation); claiming "required text preserved" = semantic parity when OCR lines/layout changed; using a per-token linear extrapolation from 55->917 tokens when the 917->2034 segment is 2.1x steeper (O(L^2) text-cache term); treating step-0 JIT growth (+17.4 s long-short) as a per-step cost; assuming embedding precompute helps a one-shot request
---

# Truncating the prompt (token cap) buys attention time but loses long-infographic semantics

## Mechanism

Qwen-Image-2.1 concatenates text and image keys for the diffusion
denoise attention (`key = concat(text_k, image_k, axis=-2)`), so text
length enters every image step through the attention key length, and it
enters once more through the text-cache text-stream pass. A tokenizer
`max_length` reduction shrinks both. Measured on M4 (MLX 0.32.3,
step-cache off, BM64 on, 1024x1024):

- token axis: text_kv 55 / 917 / 2,034 -> mean per-step 20.75 / 21.45 /
  22.31 s (marginal 0.83 -> 1.75 ms/token, 2.1x), text_cache 6.13 ->
  20.68 s. So the cost is **real and positive** and **not strictly
  linear** (the steeper long segment is the O(L^2) text-cache term).
- forced-eval locus: attention +1.45 s/step, MLP flat (12.58 s). The
  text-length-sensitive part is attention, not qmm — qmm is already at
  ~92.85% of the measured BF16 GEMM ceiling.
- token-cap 512 recovers text_kv 2,034 -> 498 and the expected
  performance (-5.2% per-step, -64% text_cache, -10.1% generate).

The ANTI mechanism is the **quality side**: for a text-dense
information-graphic prompt (4,278 Chinese chars, 3,178 raw tokens,
already truncated by the stock 2,048 cap), cutting to 512 changes what
the model draws. Same seed, same 10 steps: Vision five-dim rubric fails
all five (PSNR 11.685 dB, SSIM 0.71765, 99.9977% pixels changed,
OCR full and line-level text unequal). The short A007 suite cannot see
this because every A007 prompt is under 512 tokens — it is a
no-regression control, not evidence about the long case.

## When it transfers (and when to re-open)

- **Applies** when the prompt is dense enough that truncation is lossy
  AND a semantic bar can detect it. Skip the lever if the prompt is
  already short (lever = no-op) or if the workload is repeated
  same-prompt requests (mflux caches prompt embeddings and text K/V
  in-process, so text_cache is already ~0).
- **Re-open only** with a *structure-preserving* compression (keep
  section heads + key numbers of an infographic), an intermediate cap
  whose quality-latency curve is pre-registered and reviewed, or a
  long-key image-SDPA optimization that does not change the input at
  all. Round 8 closed same-math SDPA call-site variants at text_kv 55;
  the precondition is now flipped (text_kv 2,034, image 1024x1024
  Tkv=6,130), so that direction is legitimately reopenable with a new
  falsifier.

## Gotchas

1. A/A bit-exact on short prompts is necessary but proves nothing about
   the truncation the lever is for; always pair with at least one
   over-cap long prompt and a real semantic review.
2. "required text still present" is not parity: OCR line inequality and
   layout/subject changes are regressions under reviewed-tolerance-v1.
3. Report the one-time text_cache saving separately from the per-step
   saving; they have different scaling (O(L^2) vs O(L)) and different
   value at 10 vs 40 steps.
