# Qwen3-0.6B / M4 BF16 realQA delivery guide

## Preparation status

As of **2026-10-07 06:04 UTC**, this guide and its schema-3 spec are preparation
for `target/qwen3-06b-m4-bf16-realqa-v1`. They do not certify a published target.
RealQA calibration failed the lifetime no-swap resource guard before any of its
40 primary arms ran. Both numerical paths passed 220/222 reference steps and
both corrupt controls were convicted, but that result did not pass the complete
gate. Resource recovery, full calibration, source experiments, final source
qualification/promotion and public hardware qualification remain unresolved.
There is no accepted realQA source speedup or scientific-saturation claim.

The release owner must update this preparation status from archived evidence
before publication. After publication, `run.py status` and the trusted receipt
for the **exact target commit** establish qualification status. Missing notes
mean `unverified_here`; CPU tests and these instructions cannot substitute for
hardware qualification. Do not edit an already published target to add a PASS.

## Fixed target and environment

Run from the root of the published target checkout on macOS arm64 with an
**Apple M4 GPU and 16 GiB unified memory**. Use Python **3.14** and every exact
pin in `environments/requirements-mac.lock`, including `mlx==0.31.2`,
`mlx-metal==0.31.2`, `mlx-lm==0.31.3`, `torch==2.12.1` and
`transformers==5.4.0`. The public check verifies the actual environment, device,
snapshot and manifest-bound source. An existing campaign environment must keep
its pinned packages; install the lock only into a separate environment you own.

For a new reproduction environment outside the immutable target source:

```bash
ENV_DIR="$HOME/enginetailor-envs/qwen3-m4-realqa-py314"
python3.14 -m venv "$ENV_DIR"
"$ENV_DIR/bin/python" -m pip install -r environments/requirements-mac.lock
PYTHON="$ENV_DIR/bin/python"
```

On the campaign host, the existing pinned interpreter is
the prepared Python environment; run the commands from the repository root
as `PYTHON` without reinstalling packages into it. Retained `LICENSE` and
`NOTICE` describe source notices. Model weights are supplied separately with
their upstream notices and are not included in this target projection.

Supply a complete, existing **offline** snapshot of `Qwen/Qwen3-0.6B`, revision
`c1899de289a04d12100db370d81485cdf75e47ca`. Keep the Hugging Face cache directory
layout `models--Qwen--Qwen3-0.6B/snapshots/<revision>`. The pinned checkpoint
manifest SHA256 is
`1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f`.
For the campaign host:

```bash
WEIGHTS="/path/to/Qwen3-0.6B-snapshot"
export ENGINETAILOR_MODEL_DIR="$WEIGHTS"
```

The delivered entry selects **fusion** automatically. It has one mode and no
variant override or auxiliary checkpoint. Precision is BF16, batch and
concurrency are one, context is at most 2,048 tokens, and greedy generation uses
the native no-thinking chat template with fresh KV per request. Generation
stops at checkpoint EOS (`151643` or `151645`) or exactly 160 raw new tokens.
The fixed suite is `targets/qwen3-06b-m4-bf16/optimization-qa.json`, SHA256
`502afb1145299cc6d5f263b5615338ff32da633bdb1ae8aefc8a48b11bc6654a`.
It contains sixteen questions, eight Chinese and eight English. Four categories
have equal metric weights; their case counts are 8 closed-book, 4 grounded,
2 false-premise and 2 unanswerable questions.

## Public reproduction commands

Choose a new absolute evidence directory **outside** the target checkout before
running checks. Keep that directory and all failed observations. The benchmark
requires `ENGINETAILOR_TARGET_EVIDENCE_DIR`; ordinary shell stdout alone is not
its raw evidence receipt.

```bash
OUT="$HOME/enginetailor-evidence/qwen3-m4-realqa-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$OUT"
export ENGINETAILOR_TARGET_EVIDENCE_DIR="$OUT/benchmark"

"$PYTHON" run.py verify-source
"$PYTHON" run.py check --snapshot "$WEIGHTS"
"$PYTHON" run.py infer --snapshot "$WEIGHTS" \
  --questions targets/qwen3-06b-m4-bf16/optimization-qa.json \
  --output "$OUT/answers.json"
"$PYTHON" run.py gate --snapshot "$WEIGHTS"
"$PYTHON" run.py control --snapshot "$WEIGHTS"
"$PYTHON" run.py bench --snapshot "$WEIGHTS"
"$PYTHON" run.py status
```

For one arbitrary actual prompt within the same context and generation limits:

```bash
"$PYTHON" run.py infer --snapshot "$WEIGHTS" \
  --prompt 'Explain why the sky looks blue in two sentences.' \
  --output "$OUT/single-answer.json"
```

Only the exact sixteen-case suite defines qualification and benchmark coverage.
Single-prompt inference does not qualify other inputs or establish factual
answer accuracy. The frozen originals are behavioral regression references,
not factual gold answers.

`run.py` owns the common device lease at
`~/.cache/enginetailor/metal-measure.lock`. Invoke these commands directly:
do not wrap them in another `lock_run`, `flock` or independently acquired Metal
lease. Do not set `ENGINETAILOR_ACCELERATOR_LOCK` to a different path. The
adapter's child arms and HTTP servers inherit the existing lease, drain their
selected streams and terminate/wait before release. It leaves no persistent
model service. Standalone child jobs have a finite 1,200-second deadline;
trusted qualification supplies an earlier absolute bound when applicable.
Deadline or idle expiry fails an arm rather than shortening the protocol.

The gate keeps the unchanged PyTorch/MPS teacher-forced reference and Session
scorer, plus predictions from the actual selected generation API on the same
reference trajectory. Each must reach **at least 98% overall, Chinese and
English**. `control` must convict trusted corruption in both paths. An aggregate
`GATE PASS` or `CONTROL PASS` appears only after all required checks pass. The
old P512/O128 measurement remains a diagnostic, separate from realQA timing.
Lifetime allocator peaks must stay within 16 GiB. Under the prospective v2
protocol, system swap counters remain required, valid, nonnegative and
nondecreasing telemetry across reference collection, imports, load, generation
and cleanup; increasing host-wide activity alone does not veto a run.
Allocator peaks are not a whole-system resident-memory measurement. Earlier
v1 evidence retains its original verdict and cannot qualify under v2.

## Complete benchmark evidence

One benchmark performs **ten alternating ABBA/BAAB same-source quartets**:
forty fresh child model arms. Every arm completes the ordered sixteen-question
HTTP warmup, sixteen measured HTTP answers and sixteen native diagnostic
answers. It retains **1,920 complete output occurrences**: 1,280 HTTP and
640 native. No partial suite, trimming, replacement draw or positive-gain test
qualifies this benchmark. Its receipt declares `same_source=true` and
`speed_admission=false`; it makes no source speedup claim.

The primary metric is
`equal_category_geomean_complete_answer_e2e_ms`. HTTP latency runs from client
request start through terminal SSE arrival, `[DONE]` and response closure.
Event arrival is timestamped before JSON parsing. Visible-token TTFT/TPOT
exclude terminal EOS; TPOT is unavailable for one visible token. Native complete
generation is retained as a diagnostic. The metric equally weights the four
categories within each arm, then takes the geometric mean across all forty
arms. Every request starts with fresh KV and uses the same selected generation
API as public inference and supplemental teacher forcing. The current pinned
API is `Session.prefill_top1/decode_top1`; a later reviewed stream requires a
new actual API pin and exact-target qualification.

The external directory contains:

```text
$OUT/answers.json
$OUT/benchmark/public-realqa-bench/inputs.json
$OUT/benchmark/public-realqa-bench/request.json
$OUT/benchmark/public-realqa-bench/summary.json
$OUT/benchmark/public-realqa-bench/arm00.json ... arm39.json
$OUT/benchmark/public-realqa-bench/receipt.json
$OUT/benchmark/public-realqa-logs/
$OUT/benchmark/public-realqa-quality/
```

`receipt.json` hashes the raw bytes of exactly 43 proof artifacts: inputs,
request, summary and forty arms. Arms preserve full prompt/raw output token IDs,
decoded and raw text, finish reasons, selected API, timings, arrival arrays,
environment, source/snapshot hashes, memory and swap observations. Logs remain
in the sibling directory; trusted qualification seals those logs and all raw
artifacts in its collection inventory. Numerical quality writes stage records
before resource guards can fail. An interrupted benchmark preserves partial
arm rows and a failed request; preserve them as failures. The fixed
`public-realqa-bench` folder is created once and cannot be reused or overwritten
to reverse a result. Selecting another output path does not authorize a
qualification redraw after a failed immutable target.

## Trusted public qualification and review

The campaign controller first needs archived independent final source
qualification and promotion, a reviewed schema-3 spec, and publication of its
immutable target. The public adapter requires the version1 opt-in
`enginetailor.public_realqa_review.v1`, with the exact selected API, suite,
canonical inputs and literal benchmark protocol hashes. The input hash is
`7ddc55e3b934393efff4dd96d43af1d17707bb006368de7c008a2ceaa3d3c6f5`;
the protocol hash is
`b5db030d184256a2b26481ca8af6a3800fe5acc37b816f0f22320107ee668b83`.
These canonical JSON hashes are distinct from raw-file hashes. The original
corpus and its receipt stay on main at
`campaigns/qwen3-m4-realqa-12h-20261007/original-output`; they are never
regenerated or replaced by accepted answers.

Only after those prerequisites, the owner runs the following from the **main
repository**, not from the target checkout. It materializes the exact published
commit and executes the public interface; it creates its own external evidence
directory and retains the full collection. This campaign's deadline is fixed:

```bash
"$PYTHON" -m orchestrate.campaign.cli qualify-target \
  --name qwen3-m4-realqa-12h-20261007 --snapshot "$WEIGHTS" \
  --deadline 2026-10-07T16:02:00Z
```

The qualifier validates every receipt, timing summary, source/environment
binding and all forty ordered arms. Every warmup, measured and native occurrence
must join exactly to the sixteen public inference outputs before those outputs
can receive a bound review. The qualifier seals a `review_required` receipt and
`public-realqa-review.json`. Copy its `review_template` outside the sealed
collection; read all complete original/public answer pairs, and fill a named
`reviewer`, `reviewer_kind` (`agent` or `human`), a concrete `method` of at least
sixteen characters, and every ordered case's explicit `unchanged` or
`equivalent` verdict and reason. Identical answers also require recorded review;
changed answers require literal original/candidate excerpts. Uncertain or
regressed meaning blocks qualification. Exact joins bind repeated occurrences
to a reviewed payload; they do not define semantic correctness as token identity.

Resume with the paths supplied by the sealed collection, for example:

```bash
"$PYTHON" -m orchestrate.campaign.cli qualify-target \
  --name qwen3-m4-realqa-12h-20261007 --snapshot "$WEIGHTS" \
  --resume-receipt /absolute/path/to/sealed/receipt.json \
  --semantic-review /absolute/path/outside/sealed/completed-review.json \
  --deadline 2026-10-07T16:02:00Z
```

This version1 opt-in has one combined inference/benchmark review and rejects
`--benchmark-review`. Review-only resume reruns no model commands, rewrites no
raw outputs, and cannot extend the original deadline. Failed collection or a
bound failed meaning review blocks another draw for that exact target. Preserve
prior failures; any authorized infrastructure recovery needs a separately
identified, reviewed publication/qualification. Only a green trusted receipt
for the exact orphan target commit permits `hardware_qualified` and its Git
qualification note. A later runtime, launcher, dependency or spec change needs
new publication and qualification. Fetch qualification notes when cloning, then
use `run.py status`; raw receipts and meaning reviews remain on main.

Search coverage and qualification are separate obligations. The campaign still
has unresolved optimization directions and resource attribution. A qualified
version may eventually be delivered with `stopped_incomplete` search status;
that would certify only its pinned version and workload, not saturation or
an optimization gain.

## 中文说明

这是 Qwen3-0.6B、Apple M4、16 GiB 统一内存、BF16、单请求 realQA 目标的交付说明。
截至 **2026-10-07 06:04 UTC**，文档和目标规格仍处于准备阶段。校准在运行任何
40 臂主测量前触发生命周期换页保护；数值检查通过不能替代完整门禁。资源恢复、
完整校准、源码优化、最终源码验证与提升、导出目标硬件验证仍未完成；不能宣称
加速、交付通过或搜索饱和。发布前由负责人根据归档证据更新状态。

从导出目标根目录运行上方英文命令。必须使用 Python 3.14 和
`environments/requirements-mac.lock` 的全部精确版本；已有共享环境不得重新安装
包。权重须已在本地，版本为 `c1899de289a04d12100db370d81485cdf75e47ca`，保留
上述 Hugging Face 快照目录结构。`run.py` 自动选择 fusion，不接受其他变体。
生成使用无 thinking 的原生模板、greedy、每请求新 KV、最多 2,048 上下文 token、
160 个新 token，按检查点 EOS 正常结束。固定 16 题为中英文各 8 题，四类别等权。

先设置外部绝对路径 `OUT`，并导出
`ENGINETAILOR_TARGET_EVIDENCE_DIR="$OUT/benchmark"`，再依次运行
`run.py check`、固定题集 `infer`、`gate`、`control`、`bench` 和 `status`。
完整可运行参数见上方命令块。证据不得写入不可变目标源码；单条 `--prompt`
推理沿用相同生成限制，但不扩展验证覆盖范围。

公共入口自己持有 `~/.cache/enginetailor/metal-measure.lock`。不要再套
`lock_run`、`flock` 或另一把 Metal 锁，不要改成不同的锁路径。子进程继承同一
租约并在退出前清理、等待；超时导致失败，不得缩短测量协议。两个相同参考轨迹
上的数值路径均需总体、中文、英文至少 98%，两个故意破坏的负对照均需被判错。
生命周期分配器峰值不超过 16 GiB，系统换页计数不得增加；P512/O128 仅为诊断。

一次完整基准包含 10 个交替 ABBA/BAAB 的同源码四联组，即 40 次新进程模型加载。
每臂完成 16 个 HTTP 预热答案、16 个 HTTP 测量答案、16 个 native 诊断答案，
共保留 **1,920 个完整输出**。HTTP 主指标从客户端请求开始计到末尾 SSE、
`[DONE]` 和响应关闭；TTFT/TPOT 排除 EOS，单可见 token 的 TPOT 不可用。
四类别等权几何均值只是该固定工作负载的结果。回执声明 `same_source=true`、
`speed_admission=false`，不要求或声称正向加速。不得裁剪、替换失败样本或重抽。
43 个证明文件及其回执位于 `public-realqa-bench`；日志和数值阶段观察位于外部
同级目录。保留完整答案、token、结束原因、时间、内存、换页、来源和失败证据。

正式硬件验证由 main 上的可信 `qualify-target` 调用导出的公共入口完成。它将
全部 1,920 个基准输出绑定到 16 个推理答案，再封存 `review_required` 回执。
具名 agent/human 审阅者阅读全部原始/公共答案对，即使完全相同也逐题记录明确
结论和理由；变化答案记录原文摘录，未知或退化不得通过。复制封存的模板到外部
填写后，用上方 `--resume-receipt` 和 `--semantic-review` 命令恢复。恢复只审查
封存证据，不重新跑模型、不改原始输出、不延长 **16:02 UTC** 的原始截止时间。
只有精确目标提交的绿色可信回执与 qualification note 才允许
`hardware_qualified`；没有 note 时 `run.py status` 显示 `unverified_here`。
原始答案是回归参照而非事实标准，不得重新生成或用已接受答案逐轮替换。

未解决的优化方向和资源归因必须如实保留。将来即使某个固定版本验证通过，
也可能仍为 `stopped_incomplete`，这不代表搜索饱和或产生源码加速。
