# MiniCPM5 BF16 DSpark usage

The public target fixes MiniCPM5-2B revision
f97400052a43d642bbc6e9975e2397e3ae6a6b52, Apple M4 with 16 GiB unified memory,
BF16, batch one, fresh request state, native chat template and greedy nonthinking
generation. Context is limited to 4096 tokens and output to 256 tokens or checkpoint
EOS. Generated tool calls are returned as text.

`dspark-off` is the default and uses the accepted no-draft implementation.
`dspark-on` selects the official BF16 trained DSpark drafter. It offers three
proposals per round by default, so the target verifies four rows. The drafter's
trained block is unchanged at seven rows; how many of them become proposals is a
separate selection, and 1, 3 and 7 stay available through `--proposals` for
measurement. Three is the default because of the width it implies: a round
verifies the proposals plus the pending token, and three keeps that at four
rows, a width measured bit-identical to one-row greedy decoding. Seven verifies
eight rows, the one width measured to diverge, on four of the sixteen suite
cases. The two counts run within noise of each other. Lookup proposals are
disabled.
Manual ON is a qualified capability only when the exact target commit has a
green hardware receipt; source gains do not change the default or establish a
default-ON admission.

Use Python 3.14 in an isolated environment with the shipped exact dependency lock.
The pinned MLX runtime and macOS Metal toolchain compile selected runtime code;
retain the MacOSX15.4 SDK/toolchain requirement. Weights and generated diagnostic
captures are external to the source package. The diagnostic Metal observer used
during research is not an inference dependency.

Supply a complete local target snapshot at the pinned revision. Manual ON and
validation also require the official openbmb/MiniCPM5-2B-DSpark snapshot:

| Pin | Required value |
|---|---|
| Revision | 114a20fdbf53220712c7fbdd7dccddbf1dedebb4 |
| Precision | BF16, 62 tensors, 323776001 parameters |
| Weights | 647558522 bytes; SHA256 ae9ff4a8c944e2f88f266cc9452f6b8908a6d2bfce57cd4cf12cfb5cb979bc97 |
| Config | SHA256 bfbcab77ce2b466928deeb23109e7ff7738639c499d45f2c15941743b475d14b |
| Architecture | 5 layers; target taps 1, 10, 20, 30, 39; block 7 |

From the published target directory, replace the local snapshot paths below:

```bash
.venv/bin/python run.py infer --snapshot /local/target-snapshot \
  --prompt '请用三句话解释缓存的作用。'
.venv/bin/python run.py infer --snapshot /local/target-snapshot \
  --mode dspark-on --draft-snapshot /local/official-draft \
  --prompt '请用三句话解释缓存的作用。'
.venv/bin/python run.py verify-source
.venv/bin/python run.py status
```

For the declared sixteen-question workload, use `--questions` with the shipped
`targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json` and `--output` pointing
outside this immutable target tree.
Answers retain token IDs, native XML/EOS and finish reasons; ON also records
actual proposal/acceptance/verification/fallback counters and official identity.
Ambient semantic or draft selectors cannot change the public mode.

Numerical validation requires this experiment's separately retained frozen oracle
through ENGINETAILOR_MINICPM_REFERENCE_CORPUS, SHA256
173a02d294dc5317acd5001b08e04aa1c8426cedf1c2fd68052f00d989f8ecfe.
The oracle and frozen original answers are validation evidence, not model weights
or deployment source. Supply both local snapshots for `gate`, `control` and
`bench`. OFF validates actual untapped execution; ON also checks the genuine
drafter's tapped single-token and multirow paths with unchanged overall/English/
Chinese thresholds and state edges. The corrupt control is a separate command.

```bash
.venv/bin/python run.py gate --snapshot /local/target-snapshot \
  --draft-snapshot /local/official-draft
.venv/bin/python run.py control --snapshot /local/target-snapshot \
  --draft-snapshot /local/official-draft
.venv/bin/python run.py gate --snapshot /local/target-snapshot \
  --mode dspark-on --draft-snapshot /local/official-draft
.venv/bin/python run.py control --snapshot /local/target-snapshot \
  --mode dspark-on --draft-snapshot /local/official-draft
.venv/bin/python run.py bench --snapshot /local/target-snapshot \
  --draft-snapshot /local/official-draft
```

The benchmark is one joint OFF/ON normal-EOS and fixed64 study. It retains all 640
warmup/measured outputs, including post-EOS fixed64 diagnostics, and claims no
default-ON admission. Every hardware command acquires the common Metal lock;
do not wrap it in a second lock. MLX allocator memory statistics describe their
process scope rather than whole-system memory.

The exact manifest records runtime/tooling provenance. `status` reports the
qualification note for that immutable commit; `unverified_here` means the note
is absent locally. Fetching source or passing verify-source alone does not
qualify another machine. Retained license/provenance assets accompany the
source. Local publication and remote distribution are separate operations.
