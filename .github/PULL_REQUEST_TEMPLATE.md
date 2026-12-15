## Summary

What does this change do, and why?

## Release decision

- Change type: infrastructure, source reuse, or target optimization.
- Maintained entry point, selection condition and fallback (if applicable):
- Verification scope, result and limits. For speed claims, include workload,
  baseline, paired end-to-end result and independent correctness verdict.
- [ ] This public diff and description contain only approved material.
      No experiment ancestry, raw evidence, private links or attachments.
- [ ] Existing model capabilities remain available. New fixtures have a reader
      and a test. Superseded trials stay in the private archive.

## Scope & acceptance checks

- [ ] No changes to frozen oracles or acceptance gates (or explicitly justified in the description)
- [ ] `python -m enginetailor.smoke` and `python -m enginetailor.substrate` pass
- [ ] `python -m pytest -q` passes (including `tests/test_release_is_scrubbed.py` and `tests/test_hash_literals.py`)
- [ ] `bash scripts/sync-skills.sh --check` passes (if `skills/` changed)
- [ ] `bash scripts/make_base.sh --check --source-ref HEAD` passes (if tracked paths changed)
- [ ] `bash scripts/make_base.sh --profile metal --check --source-ref HEAD` passes for Metal changes
- [ ] No machine-specific paths, credentials, or third-party assets without attribution
