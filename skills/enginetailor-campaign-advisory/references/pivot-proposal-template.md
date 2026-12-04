# Owner Decision Brief: Continue / Constraint Pivot / Stop-Early

> Fill this one-page brief from `python -m enginetailor campaign advise --name <campaign> --headroom <ledger.json>` and the latest verified tip.

## 1. Current Verified Position
- **Campaign / Stage**: `<campaign>` (`stage <N>`, tip commit `<sha>`)
- **Primary Metric**: `<baseline>` → **`<current_tip>`** (`<delta%>`, `<speedup>×`)
- **vs Peer Anchor**: `<peer name & version>` = `<peer_metric>`
- **Correctness Status**: `<GATE PASS / token-identical / bit-exact / semantic PASS>`
- **Budget Used**: `<elapsed_h> / <total_h> h` | Tasks `<dispatched> / <max>` | Recent 5-task hit rate: `<x/5>`

## 2. Attainable Hardware Headroom (Conserved Ledger)
| Reference | Physical Floor | Attainable % | Kernel Excess | Idle Overhead | Unattributed | Constraint Tax |
|---:|---:|---:|---:|---:|---:|---:|
| `<ref> ms` | `<floor> ms` | `<att>%` | `<kex> ms` | `<idle> ms` | `<unattr> ms` | `<ctax>%` |

- **Advisory Verdict**: **`<CONTINUE | PIVOT | DIAGNOSE | STOP>`** (`confidence: <high|medium>`)
- **Why**: `<1–2 sentences citing exact numbers from advise + headroom ledger>`

## 3. Options for Owner Decision

### Option A — Stop & Deliver Current Tip (Recommended if `STOP`)
- **Action**: Run exact-tip final qualification → `cli stop-early` (or `cli close-frontier`) → `deliver-target`.
- **Additional cost**: `~<X> h` (qualification only).
- **Expected further gain**: `< 2–3%` under current constraints (diminishing returns).

### Option B — Authorize Constraint Pivot / Stage `<N+1>` (Recommended if `PIVOT` or high-ROI `CONTINUE`)
- **Proposed change**: `<e.g. Keep default 100% bit-exact; add opt-in --use-bf16-vae / --sparse-attention with coarse automated guardrails + review-pack human sign-off>`
- **Expected speedup range**: `<e.g. 1.4× – 2.2× on production workload>`
- **Requested budget**: `<wall hours>`, `<max tasks>`, `<worker profile>`
- **Risk & rollback**: `<default path unchanged / explicit rollback flag / quality guardrail>`

## 4. Owner Sign-Off
- [ ] Approve **Option A** (Stop & Deliver)
- [ ] Approve **Option B** (Pivot / Continuation with above contract)
- [ ] Request **Diagnostic First** (`DIAGNOSE` — specify missing measurement)
