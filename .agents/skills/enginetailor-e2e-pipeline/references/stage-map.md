# e2e-opt-agent stage → EngineTailor manager primitive

The source controller ran a fixed DAG. EngineTailor keeps planning with the
manager and acceptance with the supervisor, so each stage becomes a direction
plus one or more bounded TASKs. This table is a planning aid. It is not a new
schema or dispatch gate.

| e2e-opt-agent stage | What it produced | EngineTailor equivalent | `purpose` | Dependency |
|---|---|---|---|---|
| (pre-dispatch) | — | broad ecosystem snapshot + `register-intake`; dispatch fails closed without it | — | none |
| discover | block plan, capabilities, deployment contract, speculation mode | Floor Phase 0/1 diagnostic task; source-cited module map in campaign evidence | `diagnostic` | intake |
| baseline | per-case samples, `block_shares` + share evidence | Floor Phase 0 baseline + profile; shares cited as headroom | `diagnostic` | discover |
| (acceptance A/A + negative control) | proof the e2e rule admits the baseline and rejects damage | calibration task on the registered gate / serving protocol | `calibration` | baseline |
| (no equivalent) | — | focused intake on measured hotspots; `OPTIMIZATION-COVERAGE.md` rows and applicable recipes, before any block task | `diagnostic` / `optimization` | baseline |
| capture + task build | per-case module rows; frozen `task_contracts` with recipe evidence | one calibration task per tuned unit producing TASK §1d/§1e evidence | `calibration` | baseline |
| block.`<id>` | best submission per selected module | direction per block (`set-direction --origin ... --headroom-citation <share>`), worker TASK | `optimization` | its capture task |
| layer | whole-layer candidate seeded by block bests | direction with `--depends-on` every block direction (terminal disposition, not WIN) | `optimization` | blocks (soft) |
| route.`<id>` | draft/extra-head candidate | direction with `--depends-on layer`; only if discover proved the route is deployed | `optimization` | layer |
| integrate | candidate commit, route conditions, fallback, launch/rollback argv | campaign-lane integration by the supervisor; identity-candidate A/A first | `qualification` | tuned units |
| round | per-case KV/state commit timings | correctness/state check inside the integrated candidate's verification | `qualification` | integrate |
| e2e (fast) | paired A/B decision, `final: false` | supervisor verification per round | `optimization` | integrate |
| e2e (full) | paired A/B decision, `final: true` | final qualification / `qualify-target` reserve | `qualification` | chosen candidate |
| migrate (Stage 8) | native port in target serving engine (e.g. APXinf) with parity receipt | `enginetailor2apxinf` handoff task (parity baseline frozen in target repo) | `qualification` | e2e (full) |
| serving-audit (Stage 8) | 5-axis serving audit report (prefix state, long-ctx RAM/BW, sampling, batching, cold-start) | `diagnostic` + `calibration` task against frozen serving bench (`references/post-migration-serving-stage.md`) | `diagnostic` / `calibration` | migrate |
| serving-opt.* (Stage 8) | bounded serving-only wins (Default Lossless vs Opt-In lanes) | registered direction per serving axis (`--headroom-citation <audit metric>`), worker TASK in target engine | `optimization` | serving-audit |
| serving-qualify (Stage 8) | full 5-axis serving parity + paired A/B acceptance + feedback to `recipes/` | final serving qualification in target engine before PR/release | `qualification` | serving-opt.* |

## Controller mechanisms and their EngineTailor owners

| e2e-opt-agent mechanism | Owner in EngineTailor |
|---|---|
| `task_contract` admission (TASK sections, noise, thresholds, baseline table, engine entry) | dispatch preflight + manager review of §1d/§1e |
| frozen paths rejected before scoring | guard + supervisor verify |
| controller re-scores HEAD with the frozen bench | supervisor independent verification |
| cell driver (restart, idle detection, deadline, `finish_on=result`) | `worker_executor: hmz` flow + `hmz_max_cost`, worker timeout |
| GPU pool, wide tasks first | GPU broker / accelerator lock; `dispatch-many` all-or-nothing; single device: queue mode (`docs/MEASUREMENT-QUEUE.md`) |
| `selection.min_e2e_share`, `max_blocks` | no knob: the manager declares threshold and cap in `PLAN.md` and cites them per plan |
| capture `lengths` matrix | workload coverage policy-1 (`docs/WORKLOAD-COVERAGE.md`), `--require-workload-coverage` |
| soft vs hard dependency | `--depends-on` + terminal tested/justified-skip disposition |
| skill freezing + receipts | committed skill trees + worker RESULT listing skills used |
| journal + seeds | events, RESULT.md, verified candidate commits on the campaign lane |
| `winner.json` pending until full | final qualification reserve; fast result is not delivery |
