# When to hash

Hash only what Git cannot identify. Repository files are identified by the
commit that contains them; `orchestrate/change_policy.py`, the guard and review
decide who may change them. A digest on top of that adds no protection. It
only breaks when the owner legitimately edits, moves or re-serializes a file,
or rewrites history. On 2026-10-14 that pattern had left the MiniCPM and Qwen3
realQA semantic gates and the Qwen3.5 TP2 gate permanently failing closed.

This policy overrides older hashing requirements in other documents until
they are migrated.

## Hash these

| What | How |
|---|---|
| External inputs: checkpoints, tokenizers, datasets, audio, vendor binaries, third-party source snapshots | One manifest per target or model contract: file name, size and SHA-256. No paths. Verify at load. |
| Frozen oracle and reference outputs | The digest covers the semantic content: cases, token IDs, outputs, generation settings. Not paths, hostnames, timestamps or durations. In-repo oracles are already protected by Git and `change_policy`; the digest records which oracle a comparison used. |
| Material handed to an untrusted worker before it is committed | The dispatched TASK and compiled contract (`commit_pin`). |
| Content addressing | Cache keys, artifact names, export and OCI digests. |

## Do not

- **Hash repository source as a gate condition.** That covers a whole module,
  a shared collector, a tool hashing itself, or a function's AST. Record the
  commit instead.
- **Require local bytes to equal a blob on `main`.** If an authority must come
  from `main`, read it with `git show main:<path>`. A command that must run
  trusted tooling runs on a clean `main` checkout.
- **Hard-code a commit SHA as authority in code.** Use a ref or tag (`target/<id>`,
  `campaign/<name>`) recorded in state; a ref can be re-pointed after a rewrite.
- **Chain receipts by hashing other receipts.** A receipt records the commit
  that ran, the external-input digests and its own outputs.
- **Hash content that carries a path, hostname, timestamp or duration.**
- **Define the same pin twice.** Each pin lives once, in the target manifest
  or the model contract, and is imported elsewhere.

## Enforcement

`tests/test_hash_literals.py` holds the number of 40- and 64-hex literals in
each source file under `orchestrate/`, `enginetailor/`, `scripts/` and
`native/`. A file may not gain one. A new external-input pin goes into the
model contract or target manifest; the same reviewed change raises that file's
count and says why. Lower a count whenever a pin is removed.

Existing pins that violate this policy are being removed in stages:
1. Broken pins and tooling self-pins (done).
2. Oracles bind semantic content without paths. This requires re-freezing
   each oracle's binding fields; token trajectories are unchanged.
3. Hash helpers are consolidated, pins move into target manifests, and the
   text-agent receipt chain is removed.
