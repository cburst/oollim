# Declared at 19:56 on 6 December 2026, before the run: the family at 20,000 draws

The confirmatory family of amendment 2 is adjusted over 13 cells per construct
with Holm at alpha 0.10, and its p values are two sided MONTE CARLO p values
from a speaker bootstrap of B = 2,000 draws. The dated correction in `NOTE.md`
reports four rejections and states that the granularity of those p values
matters at these thresholds. This declares the check of that statement. It is
written and committed before the run, so that what follows is a prediction and
not a description.

## What runs

`equivalence.py` with `--resamples 20000`, the same program and the same code
path as the primary reading, over the 13 records that feed the 39 family
cells: `equivalence-A2.json` and `equivalence-A4.json` of
`reference-fixed-2026-12-06/test-reading/`, `S2-A3` of
`reference-fixed-2026-12-06/a1a3-test-equivalence/`, and the ten
window-by-rule records of `reference-fixed-2026-12-06/a5-test-equivalence/`.
Nothing else is rerun: the census of 126 cells stays at B = 2,000, and so does
every equivalence verdict.

**B = 2,000 remains the primary reading.** This is a sensitivity. If the two
disagree, the reported result is still the one at B = 2,000, and the
disagreement is reported as the finding. Choosing whichever B gives the
cleaner answer after seeing both is the thing this declaration exists to
prevent.

The seed is unchanged, so the 20,000 draws are not a superset of the 2,000:
`default_rng(seed).integers` with a different shape draws a different
sequence. The two readings are therefore independent samples of the same
quantity and not a refinement of one estimate.

## The decision rule, fixed now

A cell REJECTS if its p value is at or below its Holm threshold in the step
down over its own family of 13, exactly as the primary reading computes it. A
cell HOLDS if it rejects at both B. A cell ENTERS if it rejects at 20,000 and
did not at 2,000. A cell LEAVES if the reverse.

## What is predicted

At B = 2,000 a two sided p value is min(1, 2(a + 1) / 2001) with a the draws
on the far side of zero, so the floor is 0.000999 and the step between
attainable values is about 0.001. At B = 20,000 the floor is 0.0000999 and the
step is about 0.0001. The counts a below are what the primary reading holds.

| cell | a of 2,000 | p | threshold | predicted at 20,000 |
|---|---|---|---|---|
| A4 fluency | 1 | 0.001999 | 0.00769231 | holds |
| A5 w5 banded_3ratio_accuracy_mae prosody | 3 | 0.003998 | 0.00769231 | holds |
| A5 w5 banded_3ratio_spearman prosody | 4 | 0.004998 | 0.00833333 | holds |
| A5 w5 historical_grid_damae prosody | 6 | 0.006997 | 0.00909091 | holds, least securely |
| A5 w5 damae fluency | 8 | 0.008996 | 0.00833333 | the one most likely to enter |
| A5 w5 damae prosody | 13 | 0.013993 | 0.01000000 | does not enter |
| A5 w5 spearman prosody | 15 | 0.015992 | 0.01111111 | does not enter |

**1. The four rejections hold.** All four.

**2. A5 w5 damae on fluency is the cell to watch.** Its p of 0.008996 missed
a threshold of 0.008333 by one attainable step: with a = 7 instead of 8 it
would have rejected. If the tail probability it estimates is near 0.004, then
at 20,000 draws the expected count is about 80 and p about 0.0081, which is
below 0.008333. So this cell is predicted to be the closest call of the run,
and entering is the single most likely change. It is NOT predicted to enter:
the point estimate of its own p sits above the threshold.

**3. The total is predicted to be 4 or 5, and not 3 and not 6 or more.**

**4. No cell of the accuracy family enters.** The smallest p there is 0.031984
against a first threshold of 0.00769231, which is four attainable steps of the
20,000 scale away from rejecting and would need the tail probability to be
roughly a fifth of what 2,000 draws estimate.

A prediction that fails is reported as a prediction that failed, in the words
above, beside what happened.

## What this cannot settle

A Monte Carlo p value estimates a tail probability of the speaker bootstrap,
and the bootstrap is itself an approximation of the sampling distribution over
125 speakers. Ten times the draws narrows the first and says nothing about the
second. A cell whose decision moves between B = 2,000 and B = 20,000 is a cell
whose evidence does not separate from its threshold, whichever reading is
called primary, and that is how any movement here will be reported.
