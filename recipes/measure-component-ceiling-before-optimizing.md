---
id: measure-component-ceiling-before-optimizing
op: campaign.method
technique: search-planning
bottleneck: attribution-accounting
hardware: any (instance measured on Apple M4 Mac16,10 / 16 GiB, Clef-Flash m4a012)
regime: any campaign holding a lever whose theoretical maximum is known or boundable, measured across a regime axis (context length, batch, resolution) — here b1 SystemOne prefill at T = 479..1856
verdict: CONDITIONAL
effect: Inverting a measured end-to-end gain by the lever's own theoretical maximum orders a regime axis by component share for free, and on this instance it DISPOSED THE DIRECTION CORRECTLY WHILE GETTING THE NUMBER WRONG BY 4.3x. Clef 78.125% ANE share (GPU MLP columns 5408 -> 2688), lever potential -28.6% of the MLP critical path: measured +3.31 / +3.17 / +4.80 / +7.43 (3/5 blocks partial) / +13.06% at tiles 4/7/8/11/15 back out to an MLP wall-clock share of ~12 / ~11 / ~17 / ~26 / ~46%. The additive decomposition (#316) then measured the short end directly: MLP is 52.1% of the production wall at T~480, not ~12%. The ORDERING and the stop/continue disposition held; the share did not. Use for direction only; never quote the output as a share.
evidence: NOT a gate result and not an acceptance claim. Gains are engine-native ABBA medians (4 A/A calibration arms + 5 interleaved AB BA AB BA AB blocks, fresh child process per arm) against each point's own A/A floor (0.77 / 0.37 / 1.28 / 0.40 / 0.48%); registered gate NOT RUN (protocol_contract.DATA_ROOT(m4) absent). tiles=11 is 3 complete blocks, not 5, and has no report.json. The refutation is an in-arm additive decomposition under the same locks and swapout guard, hook cost +0.08% of wall. runs/clef-length-domain-abba-20261112/RESULT.md, runs/clef-tile-probe-20261112/RESULT.md, runs/clef-decompose-20261112/RESULT.md
source: runs/clef-tile-probe-20261112; runs/clef-length-domain-abba-20261112; runs/clef-decompose-20261112 (refutation); issue #309, issue #316, PR #301 Round 43
date: 2026-11-12
model-scope: any
preconditions: the lever's theoretical maximum is independently known or boundable (component removed entirely, or a counted work reduction such as columns/launches/bytes); the measured gain is end-to-end on the same workload the share is claimed for; gains come from a protocol with its own noise floor, so a plateau can be told from a small real change; AND the lever must actually be able to realize its maximum — if it moves work onto the critical path instead of removing it, the back-out collapses (this is what failed here)
failure-modes: quoting the back-out as a measured share — on its own first instance the error was 4.3x, NOT the 2x of denominator slack one would budget for (-28.6% of the MLP critical path gives ~12% at T~480; the measured share is 52.1%; the cruder GPU-column-halving denominator, -50.3%, gives ~6.6%, i.e. 7.9x off). The 4.3x is NOT denominator choice: both denominators are too small by more than their spread, because the lever adds 2720 columns to the BLOCKING ANE leg while removing 2720 from the GPU leg that was already hidden inside async_eval, so its realizable potential is far below either figure. Other modes: reading a plateau as saturation when the step is inside the noise floor for a different reason (too few blocks, one point partial); inverting a gain whose lever also ADDS work elsewhere without saying so; treating a large gain at one regime point as evidence the optimization is good rather than that the component is large there
transfer: m4a012/Clef-Flash T~480 2026-11-12 FAILED-TO-HOLD (back-out ~12%, measured 52.1%, 4.3x; disposition "stop tuning the share at short T" independently CONFIRMED by the measured mechanism). composes with ceiling-estimates-expire-when-the-tip-moves — that recipe says a ceiling expires when the tip moves; this one says how to get a ceiling cheaply in the first place, and both agree the output is a disposition, not a fact. The replacement for the number is the additive in-arm decomposition of issue #316, which is what produced the refutation.
supersedes:
---

Before spending another round on a lever, ask what fraction of the wall clock
the component it touches can possibly own. You usually already have the number,
because you already measured the lever:

```
component share of wall clock  ~=  measured end-to-end gain  /  the lever's theoretical maximum
```

This is Amdahl read backwards. The usual direction asks "given the share, how
much can I win?"; this one asks "given what I won, how big was the share?" —
and that version needs no profiler, only a lever whose maximum you can bound.

**Read the rest of this recipe as a failure report.** The first instance below
was written up as a win, then measured directly, and the back-out was wrong by
**4.3x**. What survived is the *ordering* of the regime axis and the stop/continue
call it produced; what did not survive is the number. The recipe is kept because
the failure is the instructive part, and because the direction it closed stayed
closed for a different, better reason.

## The instance

Clef-Flash m4a012 moves MLP intermediate columns from the GPU to the ANE:
shipped `5632` int8 + `1248` FP16 (ANE 6880 / GPU 5408), candidate `8352` + `1248`
(ANE 9600 / GPU 2688). The lever's potential was priced at **-28.6% of the MLP
critical path**. Five tile-aligned ABBA points then gave:

| mean T | tiles | measured gain | back-out: MLP share | disposition |
|---:|---:|---:|---:|---|
| 479 | 4 | +3.31% | ~12% | stop — you are picking at 12% |
| 837 | 7 | +3.17% | ~11% | stop — and it is a plateau |
| 1000 | 8 | +4.80% | ~17% | |
| 1388 | 11 | +7.43% (3/5 partial) | ~26% | marginal |
| 1856 | 15 | +13.06% | ~46% | keep |

Two consequences, both of which change what you do next:

1. **A plateau in the gain-versus-regime curve means the lever is saturated in
   that regime** — not that it needs more tuning. tiles 4 -> 7 moves -0.14 pp
   against that point's own 0.77% A/A floor: the share is not growing, so a
   bigger share of the same component buys nothing more there.
2. **A large gain is not evidence that the optimization is good.** +13.06% at
   tiles 15 says the MLP is ~46% of the wall clock at that length. The same
   lever at the same quality is worth +3.31% at tiles 4 because the component
   is small there. Gain measures the component at least as much as it measures
   the work.

The short end looked like the actionable half: **~88% of a short request's wall
clock is outside the thing being optimized.** That retired "tune the share
further" and promoted "find out what the other 88% is" — the successor task,
issue #316.

## What the successor measured: the back-out was wrong by 4.3x

#316 decomposed the same engine additively in-arm (four modes in one process,
hooks priced at +0.08% of wall, swapout-guarded windows). At T~480:

| T~480 | back-out | measured | ratio |
|---|---:|---:|---:|
| MLP share of production wall | ~12% (denominator -28.6%)<br>~6.6% (denominator -50.3%) | **52.1%** | 4.3x / 7.9x |

**The miss is bigger than the denominator spread**, so it is not a denominator
choice. The mechanism is in the decomposition: inside `mlp.total` (797.0 ms),
the ANE leg is **534.7 ms (67%)** and *blocking*, while the GPU leg is 262.3 ms
and already hidden inside `async_eval`. The 78.125% lever **shortens the hidden
leg and lengthens the blocking one** (ANE 6880 -> 9600 columns). It cannot
realize -28.6%, or anything close, so inverting by -28.6% divides by a number
the lever was never going to reach, and the share comes out small.

That is the precondition this recipe did not state and now does: **the lever has
to be able to realize its maximum.** A lever that *moves* work across a
synchronization point is not a lever that *removes* work, and only the second
kind can be inverted.

Both conclusions the back-out was actually used for survived, on better grounds:

- "stop tuning the share at short T" — **confirmed**, because the lever adds work
  at the synchronization point, not because MLP is small;
- "tiles 4 -> 7 is a plateau = saturation" — **confirmed**, same reason.

So the disposition was right and the number was wrong, which is the most
dangerous shape a method can have: it earns trust it has not demonstrated.

## The denominator is the whole recipe

The arithmetic is trivial; the honesty is in the denominator, and it is where
this rule goes wrong. On this same instance:

- lever potential **-28.6%** of the MLP critical path -> **~12% / ~46%**
- a cruder one-factor assumption, "the gain is exactly the GPU MLP columns
  halving", `5408 -> 2688` = **-50.3%** -> **~6.6% / ~26.0%**

Same measurements, two defensible denominators, answers a factor of two apart.
So:

- **State the denominator and where it came from, every time.** A back-out
  without its assumption written next to it will be quoted later as a measured
  share by someone who was not there.
- **Say what the lever also adds.** This one removes 2720 GPU columns and adds
  2720 ANE columns; the ANE side is not free, and any overlap change lands in
  the residual. A lever that only removes work gives a tighter bound than one
  that moves work.
- **Use it to pick a direction, not to publish a number.** The spread above is
  2x; **the measured error was 4.3x**, larger than the spread, so the slack you
  budget for denominator choice does not bound the method. A back-out is enough
  to tell "small here, large there" apart. It is not enough to report "MLP is
  12% of short requests" — the one time that sentence was written down it was
  wrong by a factor of four.
- **Check that the lever can realize its maximum before you divide by it.**
  Ask where the removed work was: on the critical path, or hidden behind a
  concurrent leg? And where does the lever put the work it adds? This instance
  took work off a leg hidden inside `async_eval` and put it on the blocking ANE
  leg; dividing by -28.6% assumed it did neither.
- **A plateau is only a plateau against a floor.** Both plateau points here
  carry their own A/A calibration (0.77% and 0.37%), 5/5 blocks each. A flat
  pair of points from an uncalibrated or partial run is not a saturation
  finding; the tiles=11 point in the table above is 3 blocks of 5 and is
  labelled partial for exactly that reason.

## Why it is still worth doing before the profiler

The profiler is better and slower. This costs one division on numbers you
already paid for, and it frequently closes the direction outright — which is
the cheapest possible outcome of a measurement round. Run it the moment a lever
has been measured at two or more regime points, before planning the next round
against the same lever.

But run it knowing what it bought on the one instance where both halves exist:

- the **disposition** (stop at short context, continue at long) — held;
- the **ordering** of the regime axis — held;
- the **share** — wrong by 4.3x.

So treat the output as a sort key with a stop/continue flag attached, write the
denominator next to it, and schedule the measured decomposition as the thing
that replaces it rather than the thing that would have confirmed it. On this
instance the decomposition cost ~22 minutes per point and ended the argument.
