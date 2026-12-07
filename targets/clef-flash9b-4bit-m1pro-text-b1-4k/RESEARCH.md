# Clef evaluation research — 2026-10-10

Primary sources:
- https://huggingface.co/Cloudflare/clef-flash
- https://huggingface.co/mlx-community/clef-flash-4bit
- https://github.com/apolinario/decision-index
- https://huggingface.co/datasets/LocalLLaMA/typed-decisions

## What published evaluations test

Cloudflare reports Decision Index0.2.1 across heterogeneous tasks, using each
task's native metric (accuracy, macro-F1, ranking or probability score). Clef
returns distributions for typed questions in one forward pass; it is not tested
as long free-text generation. Do not claim the LLM teacher-forced token gate is
a complete decision-model metric.

The MLX model card separately reports BF16-versus4bit probability/answer parity,
a stratified public-suite sample, memory and synchronized request latency. Those
are publisher measurements on different hardware. They are not this M1Pro's
results or a guarantee that its4bit probabilities equal BF16.

Decision Index's current main defaults to0.3, with37 public benchmarks and
private leaderboard components. The0.2.1 edition remains selectable. Pin edition
and scoring version; neither a local custom set nor a public subset reproduces
an inaccessible full/private index. Kit revision inspected:
9eb2dbe2a358004c8782c66e40a83ac07b953fec. We do not download the whole multi-dataset
suite for every performance round in this12-hour single-Mac campaign.

Typed Decisions supplies400 test requests/2000typed decisions across four
workflows. Its synthetic soft labels are teacher averages. Preserve soft gold,
report calibration/distribution disagreement alongside top-label agreement,
and do not call teacher agreement factual correctness. The test split is frozen
and used for external evaluation, never temperature fitting or prompt tuning.

## Local study design

Use three independent notions of success:
1. Functional/format correctness and labeled task behavior on the reviewed
   bilingual fixtures; inspect actual mistakes and low-confidence cases.
2. Implementation parity against the PINNED UNCHANGED4bit MLX loader on identical
   requests, plus probability error and deliberate corrupted-output controls.
3. Complete-request performance and memory under equal input/output work, fresh
   state and fixed input lengths. Report cold load separately from warmed runs.

The upstream4bit model, not an unfit18GB BF16 download, is the implementation
oracle for this fixed quantized target. Official BF16 conversion fidelity remains
an externally reported fact unless separately measured. No double-model residency.

Quality reports separate local deterministic labels, known analytic distributions,
public teacher labels and candidate-vs-stock parity. Score's expected scalar and
raw distribution both matter. No arbitrary high accuracy claim is preregistered
without knowing task fit; optimizer must not worsen the stock model's measured
quality or erase failures. Deployability still requires owner-suitable absolute
quality, rather than merely reproducing wrong stock answers.

Operational tests: no-truncate/4096 failure, exact IDs/option sets, finite and
normalized probabilities, choice/score/noul serialization, request order and
state isolation, question/option order sensitivity, corruption of saved output.
Token counts include schema and options; synthetic length records are tagged.
Image/video support is explicitly outside this initial text-only target.
