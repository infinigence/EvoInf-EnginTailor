# From exported data to a diagnosis

Inspect the raw export and tool documentation first. The parser accepts explicit
JSON or exported xctrace XML mappings; it does not reverse-engineer `.trace` or
`.gputrace` bundles and does not guess version-specific field names.

## Mapping example (synthetic schema)

For raw JSON such as `{"dispatches":[{"kernel":"gemm","begin":0,"finish":20}]}`:

```json
{
  "format": "json",
  "rows": "/dispatches",
  "kind": "gpu_dispatch",
  "unit": "ns",
  "unit_evidence": "Synthetic fixture schema; replace with the real export's documented units",
  "scope_evidence": "Synthetic dispatch rows; replace with proof of actual GPU dispatch scope",
  "timestamps_share_clock": true,
  "fields": {"name": "/kernel", "start": "/begin", "end": "/finish"},
  "counters": {"occupancy": {"path": "/occupancy", "unit": "percent"}},
  "roles": {}
}
```

JSON fields use JSON Pointer, including escaped `/` or `~` in keys. Concatenated
JSON documents / JSONL are supported when each document has the mapped array.
Tool banners mixed into JSON fail parsing instead of being silently discarded.
Missing counters are `null`, never zero. A role can map a known kernel name to an
operation only with a `source_evidence` citation; names alone may be ambiguous.

For `format: "xctrace-xml"`, `rows` is an ElementTree XPath such as `.//row`.
Fields point to zero-based row cells (`/0`, `/1`, etc.). Interned `id`/`ref` cells
are resolved, including references to cells outside the selected rows. Unresolved
or cyclic references fail. Numeric cell bodies are used before display `fmt`;
neither cell position nor `fmt` proves units. XML entities/DTDs are rejected.

Choose one row kind per export:

- `gpu_dispatch`: actual dispatch intervals/durations, with documented GPU clock.
- `host_span`: CPU/API spans. These are not shader execution time.
- `gpu_profile_cost`: profiler/replay cost estimates without a comparable timeline.

Supported duration units are `ns`, `us`, `µs`, `ms`, `s`. Raw ticks require a
documented conversion before import. Non-finite, nonpositive or inconsistent
durations are invalid and remain in the report's invalid-row denominator.
Do not mix nested command-buffer and dispatch durations into one dispatch table.

```bash
python3 scripts/metal_profile.py normalize --raw /absolute/export.json \
  --mapping /absolute/mapping.json --out /absolute/new/events.json \
  --source-commit EXACT_COMMIT --case EXACT_CASE
python3 scripts/metal_profile.py report --events /absolute/new/events.json \
  --out /absolute/new/report
```

Raw and mapping hashes establish provenance, not the truth of units, role mapping
or caller-supplied source labels. Verify source/case against the trusted job receipt.
The report verifies the referenced raw file still has its recorded hash.

## Interpret the report

Rankings show count and **summed work within the same event kind**. With comparable
GPU timestamps, complete intervals and no invalid rows, the tool also reports
their union and uncovered time inside the observed span. Overlapping 20 ns and
20 ns dispatches can consume 30 ns of elapsed time. Their summed 40 ns is not a
40 ns opportunity. Uncovered intervals alone do not prove device idleness: there
may be other queues, omitted work or collection gaps.

For each bottleneck record:

| Field | Required evidence |
|---|---|
| Measured cost | Exact rows, window, scope, unit, relevant counters and denominator |
| Source attribution | Commit/hash, kernel entry, shape, dtype, layout and dispatch path |
| Mechanism | Evidence distinguishing compute, bandwidth, dependencies, launch gaps or copies |
| Alternative | A competing explanation and the observation that would rule it out |
| MSL proposal | Work removed, added resources/synchronization, numerical assumptions |
| Reachable benefit | Critical-path estimate, overlap assumptions and unknowns |
| Validation | A bounded falsifier followed by the original unprofiled workload |

Examples of hypotheses, not automatic verdicts: high bandwidth with large repeated
weight traffic suggests reducing reads; a long shader with low occupancy might be
register/threadgroup constrained; many tiny dispatches with GPU gaps might justify
fusion. Counter definitions and other evidence must support each inference.
Low occupancy alone does not prove a bottleneck. A dominant denoise phase alone
does not identify which operator deserves custom MSL.

GPU-counter collection may replay and serialize passes, changing overlap and cache
state. Mark all such timings diagnostic. Keep normal cold-process-to-image-and-exit
latency separate. Instrumentation inside a shader changes instruction count and
resources: compare instrumented and uninstrumented behavior only under a separately
authorized diagnostic, never hide extra runs in an acceptance measurement.
