# Field lessons from the first full real-hardware run (2026-11)

Source: the e2e-opt-agent change log, `docs/CHANGES-2026-11.md`. The run used
an 8-device TP8·EP2 MoE deployment. These numbers are evidence from that
deployment. Do not use them as thresholds for another target.

## 1. The bench measured the wrong thing six times

The layer bench was rebuilt seven times. A person reading source and traces
found each defect; no automatic rule caught one.

| defect | effect | rule for task admission |
|---|---|---|
| bench skipped the engine scheduler's init | different kernel set, 2–3× slower than serving | bench kernel set must equal the serving segment's |
| bench not in graph-capture mode | baseline 12–19 % slow; "bench +8 %, serving −16 %" | prove the bench takes the branch serving executes |
| host blocking counted as kernel time | +0.8–2.7 ms per timing | order dependencies before the timing start |
| `prepare()` silently copied weights | invisible on 3 layers, +5.8 GiB on the full model | bound `prepare` memory growth |
| slowest device had downclocked | every number ~29 % high | check clocks before timing; never relax keep threshold |
| tolerance widened to pass a wrong kernel | bar admitted any error | tolerance only from baseline-vs-oracle drift |

## 2. Local wins that never reached the server

- Offline-replay mode: one cell made 995 commits in 12 h and reached 1.134× in
  replay, with zero effect after integration. The replay environment did not
  match serving, and the integrated piece was a placeholder.
- One candidate self-reported 1.44×. The controller's re-measurement was 1.134×.
- When an agent was invoked once per stage, it handed in near-empty diffs
  after about ten minutes. This motivated long supervised cells.
- The first end-to-end run took 4 days. It needed 17 manual protocol fixes and
  3 engine patches, and the final result was 0.9949×.

## 3. Acceptance that rejected the baseline

- Byte-identity quality: batched multi-device decode turned 32 identical
  requests in one wave into 32 different texts, so the rule rejected 100 %.
  Earlier "perfect" scores had compared empty answer fields: the model wrote
  everything into the reasoning field.
- Filler prompts (zlib ratio 0.006–0.025) measured how the model reacts to junk.
- Pairwise p99 tail rule: in A/A, 8–16 of 30 pairs failed.
- Old TPOT definition (per-request gap p99, then the max over 8 requests)
  jumped between 46–51 ms and 78 ms within one arm, so A/A failed at 1.29×.

## 4. Open problems the source controller did not solve

| problem | suggested direction |
|---|---|
| layer keep rule (every width ≥1 % faster) never admitted any candidate | geomean bar + no width regression, floor from noise |
| restart drift (0.2–1.0 % median, 3.3 % max) ≥ target gain (~1 %) | restart as the repeat unit, sequential test with cap, lock clocks |
| bench → server realization 35–45 %, gains not additive | whole-step replay level; measure every combination |
| 1-device tasks waited 3.1–4.7 h of 10 h behind 8-device tasks on one lock | time-window the lock domain |
| idle cell churn (28 sessions, last 20 with unchanged HEAD) | stop or switch flow after N unchanged-HEAD sessions |
| no positive control | inject a known delay; bench and server must both see it (now SKILL §0 step 3) |

## 5. Real-hardware A/A and negative control (fast suite)

- A/A after fixes: throughput geomean 0.9989; worst TPOT case 1.0015; TPOT/TTFT
  geomean 0.996/1.012; `r_aa`/`r_ab` 0.938/0.922; choice accuracy 0.875–0.917;
  truncation 0.016. Only the throughput bar (≥1.01) failed, as expected for A/A.
- Negative control `h + α·roll(h,1)` before the LM head:
  - α = 0.25: correctly passed, since the meaning was unchanged;
  - α = 1.0: rejected by choice accuracy (0.958 → 0.625), truncation and
    degeneration. The judge's `r_ab` drop of 0.094 stayed within the 0.10
    tolerance.
- Within-arm wave spread was under 2 %; between restarts it reached 2.4 %.
