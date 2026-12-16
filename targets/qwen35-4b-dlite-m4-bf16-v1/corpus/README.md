# Long-context corpus

`workload.json` builds its 10 long-context cases from a document corpus, so the corpus is
part of this target's evidence. `sources.json` is that corpus as a
`context_sweep.prepare --sources` input, and this file is the same thing in prose.

The corpus is 18 files under `../../../../docs/`, 318,535 bytes, at revision `a3820b4`.
They are this project's own published documentation, nothing else. Every document is
checked against the publication rules before it is added, and again by the release gate on
the commit that ships this target.

## Rebuilding it

A rebuild reads the corpus at `corpus_revision`, not at whatever `main` holds today. In a
scratch checkout, restore the documents to the revision their hashes were taken at, then run
from the repository root so the repository-relative paths resolve:

    git checkout a3820b4 -- docs/

    python -m mlx_baselines.context_sweep prepare \
        --plan <qwen35 sweep plan> --local <snapshot manifest> --workers <workers> \
        --sources targets/qwen35-4b-dlite-m4-bf16-v1/corpus/sources.json \
        --output <prepared dir>

`prepare` verifies each entry's `sha256` and stops on a mismatch, so a document that moves
fails the rebuild instead of quietly changing the corpus. Concatenated the way `prepare`
does it, the corpus is 294,751 characters, and `prepare` records it as
`corpus_sha256 bb0d662b3ad66ebd3ad99f788433ccfa3b6d88f8826ef1f6c327e22900cc15a8`, the
digest of the concatenation's canonical JSON encoding. Over the raw UTF-8 bytes the same
text is `6cefb6185f26666b5231add7fb4a0940cd37766c3eb78375274448be008762c4`.

It reaches every case. Measured against the pinned tokenizer, the largest slice any case
asks for is 133,629 characters for `documents-32768` and 127,220 for `agent-32768`, both
well inside 294,751.

## Why the READMEs are not in it

The corpus is `docs/` only. `README.md` and `README.zh-CN.md` were in the first draft and
were dropped: they are the two files nearly every change touches, so pinning them by
`sha256` would break the rebuild on ordinary documentation work, and the same corpus would
carry different bytes on `main` than on a branch. Trading the READMEs away costs nothing
measurable: they were 50 KB of 369 KB, and every case still reaches its target.

`docs/` is not immune to that either. Documents have moved on `main` since this freeze,
`ARCHITECTURE.md` and `METRIC-CONTRACT.md` among them. That is what `corpus_revision` is
for. The pins stay honest because they name the revision they were taken at, and the frozen
prompts inside `workload.json` do not depend on `main` at all.

## The system document

`sources.json:system` becomes the system message of every agent case. It is
`../../../../docs/MEASUREMENT-QUEUE.md` at 6,522 bytes, and it sets the fixed overhead of an
agent case to 2,034 tokens, measured. The 4,096-token agent case carries 0.15 of the timing
weight, so that overhead is a real budget: the document the corpus replaced was 6,497 bytes,
and this one is within 0.4 % of it, which keeps the budget the agent cases were frozen and
calibrated with. A longer document would work, but only by eating corpus text out of the
smallest weighted case.

## `practical_cases.py`

The agent cases are a multi-turn expense-summary task, and `context_sweep.prepare` reads
its two input files from this module's `CASES["expenses"]["inputs"]`. The file is parsed
with `ast.parse`, so the literal has to stay a module-level `CASES` assignment. The
records are synthetic; they carry no real ledger, no host path and no personal data.

## Revision

`corpus_revision` names a commit on `main`, not a file date. A commit id stays reachable
after `main` moves, and each entry's `sha256` is what a rebuild actually checks.
