# Original-versus-optimized answer review on Mac

The bilingual Harry Potter suite checks whether an optimization introduced a semantic
regression relative to the frozen original engine. The original small model can
already answer incorrectly: preserving that answer is not a new optimization
error. Compare both complete answers, including extra claims, refusals,
contradictions, and incomplete or unreadable output. Equivalent wording and
translation are acceptable. Keyword presence alone cannot establish equivalence.

The numerical gate also uses these real questions through `gate_questions`;
the reference arithmetic and 98% agreement threshold remain unchanged. This supplementary
receipt records an agent or human judgment on sixteen fixed questions (eight
Chinese and eight English); it does not
certify general accuracy or independently prove the semantic judgment.

## Collect immutable evidence

The fixed suite is `targets/qwen3-06b-m4-bf16/optimization-qa.json`. The earlier
eight-question `harry-potter-qa.json` remains unchanged for archived runs.
Before source optimization starts, save the original output corpus once:

```sh
PYTHON=/path/to/prepared-mac-env/bin/python
TRUSTED=/path/to/trusted/EngineTailor
WT=/path/to/task/worktree
ORIGINAL=<exact-full-original-commit-sha>
SNAPSHOT=/existing/cache/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca

"$PYTHON" "$TRUSTED/orchestrate/semantic_compare.py" \
  --prepare-reference --candidate-worktree "$WT" --baseline "$ORIGINAL" \
  --snapshot "$SNAPSHOT" --baseline-variant public \
  --output "$TRUSTED/campaigns/<campaign>/original-output"
```

`--prepare-reference` runs only the exact original source and saves its complete
answers in `original.json` and `standard-answers.md`. A completed initial
public/public comparison directory can also be used as the frozen reference.
Both forms bind the same original source, input IDs, suite, generation policy,
checkpoint, trusted worker, and output hashes.

Commit the candidate runtime and any tracked report first. Tracked source must
be clean; untracked task
reports and runs are allowed, while untracked importable runtime files are
rejected. Run the infrastructure's trusted script by absolute path so an earlier
dispatch base need not contain this tool:

```sh
"$PYTHON" "$TRUSTED/orchestrate/semantic_compare.py" \
  --candidate-worktree "$WT" --baseline "$ORIGINAL" --snapshot "$SNAPSHOT" \
  --baseline-variant public --candidate-variant fusion \
  --reference "$TRUSTED/campaigns/<campaign>/original-output" \
  --output "$WT/runs/<slug>/semantic"
```

Every collection needs a new output directory; evidence is never overwritten.
Collection must follow the last commit: even a later report-only commit changes
the pinned candidate SHA and requires a new collection. Final untracked reports
and evidence can instead remain for the supervisor to archive.
The baseline must be a full commit SHA. Without `--baseline`, the tool uses
`ENGINETAILOR_SEMANTIC_BASELINE`, then `.task-base` in the candidate checkout.
A campaign may deliberately pin its original campaign seed so later accepted
steps remain compared with the user's original output, rather than progressively
moving the semantic baseline.

`--reference` or `ENGINETAILOR_SEMANTIC_REFERENCE` pins the saved original corpus.
Each later comparison verifies and copies that exact original output; it runs
only the new candidate and does not regenerate the original answers. If a
frozen corpus is configured, receipt validation also rejects a task whose
original output differs from that campaign anchor. Saved output remains the
baseline even when the original model's answer is factually wrong.

The explicit baseline variant defaults to `public`. The candidate defaults to
`ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT`, or `public` when unset. The campaign
passes `fusion` explicitly for its registered external BF16 candidate. Variants
must exist in their respective source checkouts; known quantized runtime variants
are rejected. The pinned local Qwen3-0.6B checkpoint must contain BF16 weights.
The tool never downloads model files and holds the shared Mac Metal lock while
collecting answers.

When preparing the corpus or collecting without a cached reference, the trusted
collector makes one temporary detached checkout of the exact original SHA.
It runs the original and candidate sequentially in separate bounded
processes whose runtime imports resolve from their respective working trees.
The checkout is removed after execution, including ordinary worker failures. If
unexpected changes prevent safe removal, the checkout is preserved for inspection
instead of force-deleted.

Both engines receive the same pretokenized input IDs, built once from the fixed
suite and explicit Qwen no-think envelope. Generation is greedy, stops on the
checkpoint EOS token, and produces at most 160 new tokens within 2048 context.
There is no padding or continuation after EOS.

## Read and record the judgment

`pairs.md` displays the original and optimized answer together. `pairs.json`
contains full raw text and token IDs; `original.json` and `candidate.json` retain
each process's source and model provenance. The receipt binds those files, the
suite, identical inputs, selected variants, checkpoint file hashes, source SHAs,
and trusted worker script hash. Evidence files are read-only after collection;
`review.json` remains editable.

For each case, `review.json` records one status:

- `identical`: complete token/text/stop output matches exactly. This is filled
  automatically, even when the original answer is factually wrong.
- `equivalent`: changed output has been reviewed and preserves the answer's
  meaning and quality relative to the original. Improvements may be accepted
  under this status if no new error or answer loss was introduced.
- `regression`: the optimization introduced a wrong claim, contradiction,
  lost answer, damaged readability, or damaging truncation.
- `uncertain`: available paired answers do not resolve the judgment.
- `pending`: the changed answer has not yet been reviewed.

For changed answers, identify the agent or human reviewer and describe the
review method. Quote substantive excerpts from both answers and fill
`baseline_assessment`, `candidate_assessment`, `introduced_change`, and `reason`.
Explain any original factual error separately from what changed. Read the
complete answer before choosing excerpts; a matching entity name can coexist
with a contradictory or invented claim elsewhere.

## Validate the review receipt

The trusted verifier invokes this CPU-only check before the numerical gate:

```sh
"$PYTHON" "$TRUSTED/orchestrate/semantic_compare.py" \
  --check-review --candidate-worktree "$WT" --baseline "$ORIGINAL" \
  --snapshot "$SNAPSHOT" --baseline-variant public --candidate-variant fusion \
  --reference "$TRUSTED/campaigns/<campaign>/baseline" \
  --output "$WT/runs/<slug>/semantic"
```

Validation requires full case coverage and statuses `identical` or `equivalent`;
`pending`, `regression`, and `uncertain` block acceptance. It rejects missing
review analysis, keyword-only reasons, unsupported excerpts, changed source,
changed suite or checkpoint contents, mismatched original SHA or variants,
invalid EOS/length records, and differing input IDs. It recomputes the prompt
IDs using the trusted suite and checkpoint tokenizer and decodes every recorded
output from its token IDs. Pass `--snapshot` or the
trusted `ENGINETAILOR_MODEL_DIR` to pin the expected model path; otherwise it
uses the recorded path and still verifies its revision and contents.

Successful validation prints `SEMANTIC REVIEW ACCEPTED`. This means the pinned
evidence and structured accepted review are valid. The agent or human remains
responsible for the semantic judgment; the validator does not infer semantic
equivalence from string length, quoted keywords, or formatting checks. The
independent numerical gate and source guard still decide runtime acceptance.
