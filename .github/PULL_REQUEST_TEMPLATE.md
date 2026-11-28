## Summary

What does this change do, and why?

## Scope & acceptance checks

- [ ] No changes to frozen oracles or acceptance gates (or explicitly justified in the description)
- [ ] `python -m enginetailor.smoke` and `python -m enginetailor.substrate` pass
- [ ] `python -m pytest -q` passes (including `tests/test_release_is_scrubbed.py` and `tests/test_hash_literals.py`)
- [ ] `bash scripts/sync-skills.sh --check` passes (if `skills/` changed)
- [ ] `bash scripts/make_base.sh --check --source-ref HEAD` passes (if tracked paths changed)
- [ ] No machine-specific paths, credentials, or third-party assets without attribution
