# Text agent evaluation v1 — development proposal

32 original bilingual cases / 16 task families. Balanced coverage: document processing,
retrieval, writing, conversation memory, and text decisions about tools.
**No model results, frozen reference answers, registered gate, or hardware qualification are claimed.**

See [the evaluation design](https://github.com/infinigence/EvoInf-EnginTailor/blob/main/docs/AGENT-TEXT-EVALUATION.md) for the existing-suite audit,
benchmark research, scoring, performance measurements, and qualification path.

## Files

- [cases.json](cases.json): original prompts, source documents/history, answer keys or semantic rubrics.
- [profiles.json](profiles.json): input token bands, output caps, position variants, and generation settings.
- [sources.json](sources.json): primary-source benchmark references and adaptation limits.
- [suite.py](suite.py): CPU validation, offline token-counted request generation, and provisional scoring.
- [test_suite.py](test_suite.py): scorer negative controls, evidence preservation, history order, neutral document IDs.
- [AUDIT.json](AUDIT.json): CPU materialization counts, hashes and observed input ranges; not inference results.

## Prepare requests without loading a model

From the repository root:

```bash
python3 targets/text-agent-eval-v1/suite.py validate
python3 -m unittest discover -s targets/text-agent-eval-v1 -p test_suite.py -v
python3 targets/text-agent-eval-v1/suite.py materialize \
  --tokenizer /absolute/path/to/local/tokenizer-directory \
  --output /tmp/enginetailor-text-agent-eval-v1
```

Materialization needs `transformers` and `tokenizers` from the environment. It uses local
files only, does not load weights, and does not execute tools. The selected tokenizer
must support the pinned chat template and thinking setting; adaptation to a different
model needs review. Exact library versions and tokenizer/template hashes are in the manifest.

Output:

- `requests.jsonl`: only request IDs, messages and generation settings. This is the model input.
- `answer-key.json`: separate scoring data and source-ID mappings. Never send it to the model.
- `manifest.json`: per-instance actual input tokens, output allowance, hashes and metadata.

Twenty seeds support three longer input bands and three evidence positions: 180 long
variants plus 32 natural short requests = **212 requests**. Two seeds expand as multi-turn
history; eighteen expand as document packets. The same distractor set is reused across
positions within a seed/band. Related and unrelated documents get neutral IDs drawn from
the same format, with matching answer-key updates. No input is silently truncated.

The 32k class uses 30720–31744 **input tokens**, leaving room for at most 1024 output tokens
inside 32768. Other bands also require input plus output allowance to fit the target.
The manifest's required context is a requirement, not proof of engine support.

Generation is deterministic, but a changed tokenizer/template/library or edited source
can change lengths and generated packets. Pin the resulting requests and manifest before
an experiment; do not regenerate during candidate comparison. Keep committed seed data
small; archive generated requests with the actual experiment, not in the minimal `base`.

## Score complete responses

Unmaterialized seed (original D IDs):

```bash
python3 targets/text-agent-eval-v1/suite.py score \
  --case extract-zh --response /absolute/path/to/response.txt
```

Materialized request (neutral document IDs):

```bash
python3 targets/text-agent-eval-v1/suite.py score \
  --instance conflict-en--8k--middle \
  --answer-key /tmp/enginetailor-text-agent-eval-v1/answer-key.json \
  --response /absolute/path/to/response.txt
```

JSON fields/types/values must match; required arrays have fixed order. Object-key order and
surrounding JSON whitespace do not matter. Duplicate keys, extra fields, NaN, wrappers,
and malformed JSON fail. Exact editing ignores at most one final LF; internal text stays exact.
Rubric tasks always return `needs_review`. Review every criterion against the complete
output and sources; save the verdict, rationale, citations and reviewer. A keyword checklist
or numeric fidelity pass cannot replace that review.

These commands print grading data and exit normally even when the response fails; callers
must inspect `status`, not treat process exit code as task success. Runtime errors, truncation,
context support and actual token counts require the future model runner's evidence.

## Boundaries

All cases are visible development data, not a held-out benchmark. Long packets use six
synthetic business-record templates; natural documents and more difficult distractors remain
necessary. Output classes express intent, not observed generated length. Static tool decisions
and supplied conversation histories do not constitute an autonomous agent run.

Report absolute task quality, regression against frozen original answers, and performance
separately. Do not replace historical original answers or the trusted acceptance oracle with
these answer keys. A new workload/context scope needs a separately identified, budgeted
experiment and independently reviewed gate adaptation.
