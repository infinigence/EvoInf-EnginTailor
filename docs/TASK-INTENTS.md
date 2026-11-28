# Task intent

Version 2 and newer TASK front matter can declare an exploration or evaluation intent:

- `task_intent: exploration`: use `integration_policy: archive_only`. A worker can try bounded alternatives and record local measurements. On completion the supervisor archives evidence without running the acceptance gate. Even a reported WIN cannot merge source. Submit a separate evaluation task for a promising candidate.
- `task_intent: evaluation`: request independent verification of a candidate. Existing guard, correctness, performance and integration requirements apply.
`task_intent: final_qualification` is reserved and rejected by this compiler. Use the existing target-delivery qualification workflow; no new qualification authority is introduced.

Omitting intent preserves legacy verification behavior. Explicit intent requires contract version 2 or newer.

Prepare representative inputs and freeze original outputs during onboarding. Reuse those outputs during exploration. Keep each exploration bounded by its registered request budget; request limits include any warmup and repeated measurements specified by that campaign. Full final qualification remains separate from this exploration budget.

Local screening is evidence, not acceptance. Reports must distinguish correctness observations, performance measurements, and independent acceptance. Stop without a model run when a local candidate is unpromising; do not manufacture acceptance artifacts for an exploration.

An archive failure does not consume a STOP outcome. A successful archive consumes it once; archive retries must not trigger another model measurement or count the same result twice.
