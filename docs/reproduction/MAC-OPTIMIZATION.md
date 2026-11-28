# Mac continuous source optimization

Start with the [README preparation checklist](../../README.md#reproduce-a-paper-target).
`bash scripts/optimize_mac.sh --help` shows options without preparing an
environment. Add `--check` to validate the selected environment, hardware and
local checkpoint without creating a campaign, generating answers or starting
tmux. The check may prepare the pinned environment; it does not validate
agent service access or run the full model correctness gate.

```bash
bash scripts/optimize_mac.sh --agent codex --model gpt-6.1-sol --effort xhigh \
  --max-hours 8 --max-tasks 12
```

This launches the existing governed campaign loop in tmux. The manager and
every dispatched worker use the requested Codex model and reasoning effort.
It returns after an active tracked manager goal records model activity. The goal, manager,
supervisor and bounded workers continue independently of the launching chat.
The pinned environment is prepared by the same wrapper as Mac measurements;
only existing local weights are used. Defaults are Qwen3-0.6B BF16 on M4/16 GiB,
512 prompt tokens, 128 generated tokens, batch one, one active worker.

`--name <new-name>` starts an independent experiment/ablation. `--snapshot`
selects an existing exact pinned checkpoint. `--model`, `--effort`, `--max-hours`
and `--max-tasks` are explicit script arguments. Requested settings are saved in
`campaigns/<name>/launch.json`; resuming with changed launch settings is refused.
Select a distinct name for a different budget/model/configuration. Unsupported
Codex models/efforts fail during CLI launch; there is no silent model fallback.
The launcher prefers the desktop application's bundled Codex CLI when present.
`--codex-bin /absolute/path/to/codex` explicitly selects another executable;
its path and version are recorded in `agent-runtime.jsonl` for each launch.

```bash
tmux attach -t enginetailor-mgr-qwen3-m4-bf16-opt
python -m enginetailor campaign status --name qwen3-m4-bf16-opt --manager-json
```

The manager profiles the fixed workload, consults recipes, registers bounded
directions and dispatches source edits in isolated `task/*` worktrees. Each
round compares against its exact dispatch base using same-session paired
measurements. Verified gains accumulate on `campaign/*`; the main checkout's
runtime stays unchanged until exact final qualification permits promotion.
The initial public output anchor remains the exact original trusted-main
commit, even after several accepted rounds.

Before the loop starts, the launcher freezes complete original answers to
16 real questions (eight Chinese and eight English) in
`campaigns/<name>/original-output/standard-answers.md` and `original.json`.
Each round reuses those exact files. Both semantic review and teacher-forced
numerical checks use these questions; the synthetic 512/128 workload only
measures performance.

Every candidate also runs the [semantic comparison](MAC-SEMANTIC-COMPARE.md).
The worker reads complete original/candidate answers and explains whether a
change preserves meaning. The model's existing factual errors are not counted
as optimization regressions. Pending, uncertain or regressed pairs block
acceptance. Supervisor validation binds that review to exact source, model,
question and generation inputs, then independently runs the numerical gate
and corrupt-logit control. It cannot mechanically prove an agent's semantic
judgment; keeping the independent numerical gate limits that blind spot.

This is separate from `scripts/experiment_mac.sh` (fixed measurements) and
`scripts/experiment_mac.sh --qa` (factual question inspection). The sixteen Harry
Potter questions form a small behavioral regression suite, not a training goal
or broad language-quality benchmark. The current source search uses the
registered BF16 `fusion` candidate slot; kernels and compilation can change
inside its declared source boundary without editing the oracle or judges.

The lifecycle starts from an exact existing trusted target commit, because
the generated minimal `base` contains one Llama example and intentionally
excludes MLX. The Mac target does not broaden that substrate. Broad ecosystem
intake and installed dependency pins are recorded before dispatch. Source
acceptance requires an independent gate, reviewed answer differences and the
TASK's prospective paired-gain rule; progress is not guaranteed every round.
Three STOPs trigger a replan; a closed measured frontier or the configured
budget ends the campaign. Budget exhaustion is not proof of optimization
completion. No remote push or publication is performed by this launcher.
