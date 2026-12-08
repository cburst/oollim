## Amendment 5, 12 November 2026

Recorded after the A0, A1 and A3 measurements and declared as such. It changes
the order in which the remaining arms are taken. No target changes, no arm is
dropped or added, no measure changes, and nothing here touches eligibility or
the choice of a default profile.

### What changed

PROTOCOL.md line 22 fixes the order as A2, A4, A1, then A3 and A5, and gives
the rule it follows: expected return for the effort. A5 moves to the front of
the arms that remain. The rule is unchanged and this is the rule being applied,
because the expected returns moved when the measurements came in.

### Why

Two measurements of this branch say the peak of a scoring call is set in the
XEUS phase and not by attention.

`results/PHASE-NOTE.md`, the phase table. With E1 installed the xeus phase sets
the A0 peak at 15, 60 and 120 s. The E1 card predicted the phonetic stage would
take over above about 54 s and it does not at any duration measured.

`results/ATTENTION-NOTE.md`, the synthetic attention test. With the mask shape
the vendored forward passes, the scaled dot product path grows 0.038 GiB where
the mathematical path grows 2.459 GiB in the same shapes, so the kernel does
not fall back to building the table. The per-phase counts in the same note show
A1 patched all 19 eligible blocks of the xeus phase and the peak of that phase
did not move, 5.150 against 5.142 GiB at 15 s.

So the arms that work on how attention is computed cannot reach the quantity
the target is about. A5 is the only remaining arm that limits what enters the
whole encoder, by fixing the window at 5, 10 or 20 s, and therefore the only
one with a path to that peak. A1 and A3 keep their measured figures and stay in
scope, as do A2 and A4.

### What A5 has to report

The cost measurement of A5 carries, in addition to the measures of PROTOCOL.md,
the phase that sets the peak at 120 s under each of the three windows. The phase
table exists for exactly this and the figure is not a derivation from the total.

### One measurement this amendment rests on and does not yet have

The reading above locates the peak in the xeus phase. It does not say which part
of that phase, and the answer bears on how much A5 can win: a convolutional
frontend that grows with the input and a stack of 19 blocks that grows with the
frame count are limited by a fixed window in different proportions. One
measurement per submodule settles it, on the model already built, with no new
model and no new pass. Until it exists, the claim here is that A5 is the only
arm that can reach the phase, not a figure for how much it will take off.
