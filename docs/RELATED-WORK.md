# RELATED WORK — pinned citations for every borrowed technique

> **DRAFT for human review.** This is paper-support material (§, "gap 3"): it
> pins every external technique/claim the repo leans on to a real, verifiable
> primary source. Each citation was confirmed to exist via web search (arXiv IDs
> and NVIDIA docs URLs checked 2026-07-12). Each entry gives **one line on how
> this repo uses it**, then the pinned reference. Anything without a solid
> primary source is flagged **UNVERIFIED — needs a source** rather than invented.

## Attention algorithms

**FlashAttention.** This repo's `ops/attention.py` hand-writes `flash_tiled`, the
running-softmax / online-normalization tiling of causal attention (O(seq)
memory instead of the reference's O(seq²) score matrix), as a readable-Python
teaching variant; README notes the algorithm is correct but 0.01× here because
it is a Python loop, not a CUDA kernel ("Algorithm ≠ kernel").
> Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré.
> "FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness."
> NeurIPS 2022. arXiv:2205.14135. https://arxiv.org/abs/2205.14135

**FlashAttention-2** (context for "the speed only arrives when you write the
kernel" — the production successor with better GPU work partitioning that
`flash_tiled` gestures at).
> Tri Dao. "FlashAttention-2: Faster Attention with Better Parallelism and Work
> Partitioning." arXiv:2307.08691, 2023. https://arxiv.org/abs/2307.08691

**FlashAttention-3** (further context; Hopper-generation asynchrony/low-precision
kernel — cited only to complete the lineage, not directly used).
> Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
> "FlashAttention-3: Fast and Accurate Attention with Asynchrony and
> Low-precision." arXiv:2407.08608, 2024. https://arxiv.org/abs/2407.08608

## Serving-systems techniques

**PagedAttention / vLLM.** Cited as the production comparison point (README:
"build a mental model of how a real engine (SGLang, vLLM) is optimized") and as
the direction the roadmap's "paged KV blocks" item points toward.
> Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao
> Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica. "Efficient Memory Management
> for Large Language Model Serving with PagedAttention." SOSP 2023.
> arXiv:2309.06180. https://arxiv.org/abs/2309.06180

**RadixAttention / SGLang.** The repo's `prefix_cache.py` is described as
"RadixAttention-lite": prefix KV sharing in enginetailor, exact reuse of a
shared prefix's KV. The roadmap's "radix *tree* over prefixes" targets the full
version. SGLang is also the entire foil of the paper (the 590k-line engine an
agent stalls on).
> Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao
> Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark
> Barrett, Ying Sheng. "SGLang: Efficient Execution of Structured Language Model
> Programs." NeurIPS 2024. arXiv:2312.07104. https://arxiv.org/abs/2312.07104

**CUDA Graphs.** The core latency win (README: decode is launch-bound; capturing
the decode step as a CUDA graph and replaying it collapses ~4000 per-token
kernel launches into one submission → 17×). `graph_decode.py`'s debugging note
(stream capture *records without executing*) is exactly the capture-vs-launch
model these docs describe.
> NVIDIA. "Getting Started with CUDA Graphs." NVIDIA Technical Blog (Alan Gray).
> https://developer.nvidia.com/blog/cuda-graphs/
> NVIDIA. "CUDA C++ Programming Guide," §CUDA Graphs (definition / instantiation
> / execution, stream capture).
> https://docs.nvidia.com/cuda/cuda-c-programming-guide/index.html#cuda-graphs

## Transformer building blocks (the ops)

**Grouped-Query Attention (GQA).** README calls out Qwen3's GQA (32 query heads
over 8 kv heads) as a specific of the real model in `model.py`.
> Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico
> Lebrón, Sumit Sanghai. "GQA: Training Generalized Multi-Query Transformer
> Models from Multi-Head Checkpoints." EMNLP 2023. arXiv:2305.13245.
> https://arxiv.org/abs/2305.13245

**Multi-Query Attention (MQA)** — GQA's predecessor; the KV-bandwidth motivation
behind the KV cache read being the decode roofline (CALIBRATION §2). Cited for
lineage/context.
> Noam Shazeer. "Fast Transformer Decoding: One Write-Head is All You Need."
> arXiv:1911.02150, 2019. https://arxiv.org/abs/1911.02150

**RMSNorm.** `ops/rmsnorm.py` is the "gentle intro" op (one reduction, one
scale); the merged flashinfer rmsnorm win (CALIBRATION §2, 18.14 → 13.65 ms/tok)
is a fused kernel for exactly this normalization.
> Biao Zhang, Rico Sennrich. "Root Mean Square Layer Normalization." NeurIPS
> 2019. arXiv:1910.07467. https://arxiv.org/abs/1910.07467

**Rotary Position Embedding (RoPE).** `ops/rope.py` implements the rotary
embedding the model applies (README: Qwen3 applies per-head q/k norm *before*
RoPE).
> Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu.
> "RoFormer: Enhanced Transformer with Rotary Position Embedding." Neurocomputing
> 2024. arXiv:2104.09864. https://arxiv.org/abs/2104.09864

**SwiGLU.** `ops/mlp.py` is the SwiGLU MLP (README labels it "mlp (swiglu)"); the
agent-contributed gate/up GEMM fusion (README §"Proof") fuses this MLP's two
projections.
> Noam Shazeer. "GLU Variants Improve Transformer." arXiv:2002.05202, 2020.
> https://arxiv.org/abs/2002.05202

## Evaluation methodology

**Teacher forcing.** The acceptance gate's core method: both the candidate and
the reference are driven by the *same* reference token trajectory and compared
per step (teacher-forced top-1 ≥98%), so a faithful kernel's rare 1-ULP argmax
flip is one isolated step, not a cascade (PHILOSOPHY non-negotiables;
CALIBRATION §1). The repo explicitly contrasts this with *free-running* token
identity, which it retired as the wrong bar. This is precisely the teacher-forced
vs. free-running (open-loop vs. closed-loop) distinction from the RNN literature.
> Ronald J. Williams, David Zipser. "A Learning Algorithm for Continually Running
> Fully Recurrent Neural Networks." *Neural Computation* 1(2):270–280, 1989.
> DOI: 10.1162/neco.1989.1.2.270 — origin of the term "teacher forcing."
> Alex Lamb, Anirudh Goyal, Ying Zhang, Saizheng Zhang, Aaron Courville, Yoshua
> Bengio. "Professor Forcing: A New Algorithm for Training Recurrent Networks."
> NeurIPS 2016. arXiv:1610.09038. https://arxiv.org/abs/1610.09038 — formalizes
> the open-loop (teacher-forced) vs. closed-loop (free-running) divergence the
> repo's gate design turns on.
>
> *Note:* this repo uses teacher forcing as an *evaluation/acceptance* method
> (comparing two inference paths on a fixed trajectory), not as a *training*
> method, which is its original setting. The open-loop/closed-loop framing
> transfers; the citations are to the concept's origin, not to a paper that
> applies it to inference-kernel acceptance. If the paper wants a source for
> teacher-forced *evaluation of LLM decoding specifically*, that is **UNVERIFIED
> — needs a source** (none located; it may be repo-original methodology).

## Numerical determinism

**Batch-invariant ops / nondeterminism in LLM inference.** README §"Throughput"
observes batch-size-dependent numerics (batched rows identical to each other but
diverging from a B=1 decode after ~12 tokens due to ~1-ULP kernel differences)
and explicitly points at "SGLang's `batch_invariant_ops/` module" — which is the
adoption of the Thinking Machines Lab batch-invariant kernels. This is the
specific reference the README alludes to.
> Horace He and the Thinking Machines Lab. "Defeating Nondeterminism in LLM
> Inference." Thinking Machines Lab blog, 2025.
> https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
> Companion library: https://github.com/thinking-machines-lab/batch_invariant_ops
>
> *Note:* the primary source is a lab blog post + open-source library, not a
> peer-reviewed paper. It is real and verifiable (confirmed 2026-07-12) but if
> the venue demands a peer-reviewed citation for this claim, flag it — no arXiv
> paper by these authors on this result was located. The specific author
> attribution ("Horace He") is from secondary coverage; **confirm the author
> line against the blog masthead before publication.**

## The target model

**Qwen3-4B.** The one pinned model the whole experiment runs on (`model.py`,
`loader.py`, `run_qwen3.py`); README calls out its per-head q/k norm and GQA.
> Qwen Team (An Yang et al., 59 authors). "Qwen3 Technical Report."
> arXiv:2505.09388, 2025. https://arxiv.org/abs/2505.09388

---

## Summary of flags (for the reviewer)

- **UNVERIFIED — needs a source:** *teacher-forced evaluation applied
  specifically to LLM-decoding kernel acceptance.* The teacher-forcing concept
  is well-sourced (Williams & Zipser 1989; Professor Forcing 2016), but no paper
  was found that applies it as an *inference-kernel acceptance gate*; this may be
  repo-original and should be presented as such rather than cited to borrowed
  authority.
- **Non-peer-reviewed primary source (verified but flag for venue):**
  batch-invariant / nondeterminism work is a Thinking Machines Lab **blog post +
  GitHub library**, not an arXiv/conference paper. Real and directly the thing
  the README alludes to, but confirm the author line ("Horace He" is from
  secondary coverage) against the blog itself.
- **Everything else** is pinned to a peer-reviewed paper, arXiv preprint, or
  official NVIDIA documentation, each confirmed to exist. arXiv IDs to
  double-check at typesetting: 2205.14135, 2307.08691, 2407.08608, 2309.06180,
  2312.07104, 2305.13245, 1911.02150, 1910.07467, 2104.09864, 2002.05202,
  2505.09388, 1610.09038.
