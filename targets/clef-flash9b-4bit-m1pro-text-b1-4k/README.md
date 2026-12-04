# Clef-Flash 9B 4-bit M1 Pro evaluation v1

Issue: https://github.com/qhy991/EngineTailor/issues/25

This is a text-only local support/performance experiment, not a new official
benchmark or a claimed deployment. Model weights stay outside Git.

| Dataset | Requests | Decisions | Purpose |
|---|---:|---:|---|
| Authored bilingual explicit-rule dev |64|192|Correctness debugging and tuning |
| Authored bilingual held-out test |38|114|Final example-level task-quality check |
| Known urn distributions |16|16|Probability-reasoning diagnostic, not general calibration |
| Inventory length probes |8|16|Natural structured-input length/latency and rejection boundary |
| Question/choice-order variants |16|48|Order sensitivity, evaluated separately |
| LocalLLaMA typed-decisions test |400|2000|External English teacher-distribution agreement |

Total542 requests,2386decisions, plus6interface/negative-control specifications.
Authored examples are synthetic and use explicit realistic business rules.
They are not user production data or an unseen-workflow benchmark. Gold labels
and rationale NEVER enter a model call: send only each row's record.

Gold remains in *.labels.json; requests contain only id and record. Local
families/translations share split. Do not tune probabilities/prompts on public
test or local held-out labels; public test is final-evaluation-only, except its
input/source validation. Collect unchanged stock outputs once for regression,
then independently compare candidates against those frozen originals. Inference
runner must use upstream raw predict probabilities, not rounded HTTP fields.

The local scorer reports rule accuracy or teacher gold-max-set agreement,
squared distribution distance, expected multiclass Brier sum, KL/log loss,
10-bin confidence error and per-case score error. It is NOT the native Decision
Index or Typed Decisions leaderboard scorer. Teacher label agreement differs
from correctness; small ECE can be misleading, so retain accuracy/distribution
metrics together. Known distributions need no invented per-example confidence.
See RESEARCH.md for official testing practice and edition boundaries.

Before first model execution, count REAL total tokens using pinned Clef encoder,
including questions/options/template. Length probes are not guaranteed512/1k/2k/4k;
record actual buckets. Hard max4096, truncate=False. Refusals/overlength/malformed
outputs remain explicit and count in coverage; never silently trim or discard.
Use local dev inputs <=2k for the main low-latency workload and bounded4k probes
for coverage. Freeze the performance input-ID selection before optimizing.

Run `python check_suite.py` for CPU integrity/scorer corruption checks.
`python build_suite.py` reconstructs evaluation files from authored rules and
pinned public rows. Do not regenerate or edit a live frozen experiment's inputs.
`python score.py --requests ... --labels ... --predictions ... --output NEW.json`
expects JSONL {id, probabilities:{question_id:{option_id:float}}}. Gold/source
files are evaluator data. Newly collected outputs must include source/settings
and raw probabilities; this scorer alone supplies no runtime qualification.

Public data: LocalLLaMA/typed-decisions revision
e039ebffcc280174dd354227424fb2b249f191de, Apache-2.0; original217KiB parquet,
dataset card and rows retained. Upstream card says labels are synthetic teacher
averages, not human truth. No train split downloaded. Authored fixtures are
released under this repository's MIT license. Data license is separate from code.
