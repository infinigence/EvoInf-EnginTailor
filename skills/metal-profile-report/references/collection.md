# Controlled collection

All examples use a new output directory; existing evidence is never overwritten.
Run `metal_profile.py --help` and the relevant subcommand's help for arguments.
The helper is standard-library Python on macOS. It does not load a model.

## Owner and deadline

`collect` writes a plan unless `--execute` is present. Execution requires
`--authority` (the existing authorization / registered job identifier), `--lock`
(the task's shared Metal lock) and `--deadline` (timezone-qualified ISO timestamp).
The timeout plus five cleanup seconds must fit the remaining original window.
A new directory or a retry does not reset a campaign clock or attempt counter.

The owner must account for a diagnostic in its existing ledger before execution,
verify the PID/source, enforce its resource and trace-size bounds, and collect
the model's output. The helper does not enforce model RSS/swap/trace-size caps,
verify a Git commit, launch an inference worker, or modify the trusted gate.

The helper acquires the shared lock without waiting. A busy lock blocks execution.
An existing trusted executor can pass an **inherited** descriptor with `--lock-fd`;
the helper verifies the descriptor and path identify the same inode, and does not
release that parent's lease. A descriptor number without actual inheritance is
invalid. Attach capture must run inside that owner lease, not against an unrelated
model that already holds an inaccessible lock.

Timeout cleanup terminates only the launched command's process group. A tool may
spawn a detached replayer; after a failed replay, explicitly inspect and clean up
only that job's session before allowing another measurement. Do not use a global
"terminate all" operation. A killed client does not prove the device is idle.

## Metal System Trace

First inspect `doctor`'s `xctrace_templates` output. An installed Xcode binary does
not guarantee that Instruments can run on this macOS version.

Plan an attach to the authorized worker PID:

```bash
python3 scripts/metal_profile.py collect --backend xctrace \
  --pid 12345 --window 5 --timeout 30 \
  --source /absolute/engine.py --source-commit EXACT_COMMIT --case EXACT_CASE \
  --developer-dir /Applications/Xcode.app/Contents/Developer \
  --out /absolute/new/capture-plan
```

Review the saved argv; for actual execution choose a separate output directory and
add the execution/owner/lock/deadline arguments. `--template` must name an installed
template. This runs `xcrun xctrace record --attach`, not a model launcher.

Export the actual table of contents first using `collect --backend xctrace-export
--trace /absolute/capture.trace` plus the common source/case/output arguments.
Then select a table with `--xpath` copied from that TOC and export it to a new
directory. Do not assume a fixed Apple table name or that its rows are dispatches.
Export also needs explicit execution authorization; planning produces no export.

## MLX GPU capture and gpudebug

MLX documents `mx.metal.start_capture(path)` / `stop_capture()` and
`MTL_CAPTURE_ENABLED=1`. Set the environment only for the authorized process.
A reviewed observer can bracket the selected step and stop capture in `finally`.
An eager per-operation replay is a different diagnostic from a compiled graph.
Debug-symbol/source availability depends on the installed build; do not silently
rebuild or replace a frozen runtime. This package does not install such an observer
into a model or provide an automatic model capture hook.

For an existing `.gputrace`, the helper's `gpudebug` backend uses local documented
commands: `--oneshot --json -t TRACE`, `profile load`, then lists the performance
command, shader and shader-timeline trees. `profile load` loads performance data
already embedded in a trace; it does not promise to collect missing counters.
Opening the trace can itself launch a GPU replayer, so acquire the Metal lock
even for apparently read-only navigation. One-shot mode requests session teardown
on completion; verify cleanup when a command fails or times out.

Read stdout and stderr even when the CLI exits zero. A missing performance tree,
failed command or missing shader source is not a usable report. The helper receipt
says `command_succeeded`, never `bottleneck_attributed`. Interactive Xcode capture
and command-line capture may expose different data; record the actual path used.

## metalperftrace

The `metalperftrace-overview` backend runs documented overview JSON/timeline
export on an existing trace. Collection/setup options vary by system; inspect
installed help rather than enabling HUD or changing app configuration automatically.
Frame/layer counters need an applicable producer. An empty overview for headless
MLX does not mean the GPU performed no work.

## EngineTailor integration

Use a campaign's existing trusted service. If its accepted actions are only
`checkpoint`, `screen` and `final`, **there is no implicit `profile` action**.
Submit a concrete diagnostic request to root; root must review an adapter and
register its budget/source/lock/resource obligations before running it. Do not
hot-patch a frozen collector, run `gpudebug` beside a timed image, or submit a
diagnostic as an ordinary screen and count its instrumented time as speed.
