# The Holm step down of amendment 13 does not resolve at the B it was read at

**Read 6 December 2026** on the same 13 cells per construct that amendment 13 fixes as
the confirmatory family, at **B = 20,000 resamples** against the 2,000 the
amendment's figures were read at. The 13 cell records are in `cells/` on the
evidence branch, one directory per cell, and

```
python3 contrib/X2/results/csd-resolution-2026-12-06/check_figures.py
python3 contrib/X2/results/csd-resolution-2026-12-06/csd_resolution.py --self-check
```

derives every figure of this note from the reading beside it and states
eighteen properties of the assembly, each shown able to fail. Rebuilding the reading
needs the cell records, so it needs the evidence branch, and `csd_resolution.py`
run over them refuses a batch read at more than one B, since Holm over p values
of different resolutions compares statistics that are not the same statistic,
and refuses two cells of the same name.

## What a Monte Carlo p can and cannot say

A two sided Monte Carlo p with the usual plus one on both sides takes only the
values 2(a+1)/(B+1), where a is how many resamples fell on the far side of
zero. **It moves in steps.** At B = 2,000 the step is 0.001000, and the
gap between the first two Holm thresholds, 0.10/13 and 0.10/12, is
0.00064103.

**One step of the statistic was wider than the gap between the thresholds it
had to be compared against.** The smallest gap was worth 0.64 of a step, and
each of the first three gaps held exactly 1 attainable value, 0.007996 in the
first of them. So where the step down stopped turned on a single point of the
lattice: one draw more or less on the far side of zero carried the p across a
whole threshold. At B = 20,000 the step is 0.000100, that same gap is worth
6.41 steps, and the three gaps hold 7, 7, 10 attainable values.

A step wider than a gap does not mean the gap holds no attainable value:
0.007996 is such a value. The count of attainable values in a gap is what the
resolution means, and one is the smallest count that still lets the stopping
point be decided at all.

## The three families at B = 20,000

| construct | cell | exact p | far side count | Holm threshold | verdict | deviations at the threshold | at the p instead |
|---|---|---|---|---|---|---|---|
| accuracy | `A5w5-S2-damae` | 0.038098 | 380 | 0.00769231 | **stops here** | -34.90 | -15.60 |
| fluency | `A4` | 0.000800 | 7 | 0.00769231 | rejects | +7.91 | +26.05 |
| fluency | `A5w5-S2-historical_grid_damae` | 0.013899 | 138 | 0.00833333 | **stops here** | -6.13 | -4.74 |
| prosody | `A5w5-S2-banded_3ratio_spearman` | 0.006300 | 62 | 0.00769231 | rejects | +1.60 | +1.77 |
| prosody | `A5w5-S2-banded_3ratio_accuracy_mae` | 0.007000 | 69 | 0.00833333 | rejects | +1.47 | +1.61 |
| prosody | `A5w5-S2-historical_grid_damae` | 0.009200 | 91 | 0.00909091 | **stops here** | -0.11 | -0.11 |

The construct is in every row because one cell stops two families: with
`A5w5-S2-historical_grid_damae` at p = 0.013899 on fluency and p = 0.009200 on
prosody, a table keyed by the cell name alone holds two different numbers under
one label, which is why every table here carries the construct.

The last two columns are what amendment 13 could not state, and they differ
because they divide by different spreads. A p built on a far side count of a
has a standard deviation of about 2*sqrt(a)/(B+1), which is the uncertainty of
the p ESTIMATE and not of the effect. The question a threshold asks is whether
a count this small could have come from a tail probability as large as the
threshold, so the spread of a count AT THE THRESHOLD is the one to divide by,
and that is the seventh column. The eighth divides by the spread at the
observed p, which is smaller whenever the p is small: it reads `A4` as +26.05
where the threshold spread reads +7.91.

Neither column is the decision. **`../csd-family-2026-12-06/SENSITIVITY-PROTOCOL.md`
fixes the Holm step down at B = 2,000 as the primary reading** and this batch as the sensitivity,
so a reading in deviations is a description and not a verdict, and the three
deviations this note uses as a round number were chosen after the run.

## The four predictions of the sensitivity protocol, 3 of them failed

`../csd-family-2026-12-06/SENSITIVITY-PROTOCOL.md` requires that a prediction
that fails is reported as
a prediction that failed, beside what happened. `csd_resolution.py` derives
these from the two records, and `check_figures.py` requires each line here to
be the record's own text.

- FAILED: **1. The four rejections hold. All four.**
  3 of the 4 held and 1 left: A5w5-S2-historical_grid_damae prosody
- FAILED: **2. A5 w5 damae on fluency is the cell to watch, the closest call of the run and the single most likely change, and it is NOT predicted to enter.**
  it did not enter, which the prediction got right, and its p moved AWAY from its threshold, from 0.008996 to 0.014099, so it was not the closest call: the change of the run was a cell LEAVING, A5w5-S2-historical_grid_damae prosody
- FAILED: **3. The total is predicted to be 4 or 5, and not 3 and not 6 or more.**
  the total is 3, which the prediction names as one of the two values it excludes
- HELD: **4. No cell of the accuracy family enters.**
  0 accuracy cells entered

**The primary reading is the one the protocol fixed, at B = 2,000, which is 4
rejections, and the finding is the disagreement:** against that primary reading
this batch leaves 3 HOLDS, 0 ENTERS and 1 LEAVES. The three deviations this
note uses as a round number are a description of how far each p sits from its
threshold, chosen after the run, and they decide nothing. The primary count of
4 at B = 2,000 stands, and what this batch shows is that it is not resolved.

**And the 20,000 draws contain the 2,000.** `metrics.py` builds one generator
from the seed and draws one resample of fixed shape per iteration, so the first
2,000 draws of a 20,000 run are the same 2,000 draws: the second reading is a
refinement of the first and not an independent sample of it, and the far side
count can only grow, which it does in all 39 cells that have a count on both
sides. The two readings cannot be compared as two samples of one quantity.

## What this changes

**Amendment 13 reports 4 rejections and this reading gives
3.** The fourth, `A5w5-S2-historical_grid_damae` on prosody, has p = 0.009200 against a
threshold of 0.00909091: it misses by 1.09 of a step and sits
-0.11 deviations from the threshold, measured against the spread of a count
at it. That cell is **not
resolved in either direction** and the honest reading is that the step down
stops there without a verdict on it.

**And the two that do reject on prosody are not certified either.** They sit
+1.77 and +1.61 deviations of their own p from their thresholds, so
each one's Monte Carlo uncertainty spans the threshold. On fluency, `A4` sits
+7.91 deviations away, which is the one rejection this reading can
state without reservation. On accuracy nothing rejects and nothing is close:
the smallest p is 0.038098.

So the module can state, at this B: **one rejection it can certify, two it
cannot, and one unresolved.**

## What would resolve it

Three deviations between the p and its threshold would need **B = 71,133** for
`A5w5-S2-banded_3ratio_spearman` and **B = 84,090** for
`A5w5-S2-banded_3ratio_accuracy_mae`. These are bisected, and they are
measured against the spread of a count AT the threshold. Two other
conventions are recorded beside them: a walk up in ten per cent steps, which
returns the first step that resolves rather than the least B that does, and a
division by the spread at the observed p rather than at the threshold. They
give 62,783 and 75,969, and bisecting in the looser convention gives 58,149 and
70,547, so the step alone LOWERS the figure and the convention raises it past
where it started. The record holds all three numbers for every cell, under
`resamples_for_three_deviations`,
`resamples_if_the_spread_is_taken_at_the_p` and
`resamples_the_ten_per_cent_walk_returns`, because a B quoted without saying
which spread it divided by is not a figure anyone can check. Each is a B the
statistic can actually take rather than solving a formula that would give a B whose p is
not attainable, and the record holds one per cell. The whole family at
**B = 84,090**, the largest of them, is what this reading asks for. **The B has to be raised for
the whole family and not for the cells that are close.** Choosing B per cell
after reading the p is a selection on the result: the borderline cells are
exactly the ones a larger B could move across the line, so giving only them
more resamples buys the answer rather than measuring it.

## The family will not be re-run at that B, and this is the reason

**Decided when this note was written, not after seeing a later reading.** The
84,090 resamples the closest cell would need are tens of hours of processor
time, over three families, to settle whether two cells of one option cross a
threshold. The option is `A5` at the five second window, which nothing in the
release uses, and the sentence the module can already write does not depend on
the answer: one rejection certified, two not certified, one unresolved.

What this costs is stated rather than hidden. **This module will never be able
to say whether those two prosody cells reject**, and a later reader who wants
that answer has to run the family again at the B named above. The two cells are
`A5w5-S2-banded_3ratio_spearman` and `A5w5-S2-banded_3ratio_accuracy_mae`. Nothing else in the module turns on them.

What it buys is that the three families are not re-read at a B chosen after
their p values are known, which is the failure this note is about in its other
form.

## What this does not touch

The point estimates and the intervals of every cell are what they were. The
corrected readings of 2,000 and this reading of 20,000 agree on the sign and
the magnitude of every ΔCSD. What changed is only the resolution of the
comparison against a threshold.
