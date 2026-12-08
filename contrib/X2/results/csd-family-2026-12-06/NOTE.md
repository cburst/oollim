# The confirmatory family of amendment 2, as corrected on 6 December 2026

This reading replaced one computed at 03:44 the same day, which chose the
reference age group inside each bootstrap draw and so put zero inside every
interval. What that reading said and why it was wrong is on the evidence
branch, at the same path this file has there.

## Computed at 19:49 on 6 December 2026: one clear rejection, and three in prosody at the limit of the resampling precision

The three prosody cells are at the limit of what 2,000 resamples resolve, which
`../csd-resolution-2026-12-06/NOTE.md` measures. Recomputed by `csd_family.py
--readings corrected` in this directory, over the
records in `results/reference-fixed-2026-12-06/`, which fix the reference
group on the whole sample before drawing. Nothing ran here either: no model
was loaded, no corpus was read, and this directory holds no figure of time or
of memory.

**What is withdrawn.** Every interval of the reading of 03:44 and the census
line that went with it. The evidence branch carries that reading and the list
of what it said.

**Why those readings were wrong.** Each chose the reference group inside every
bootstrap draw, as the group with more rows in that draw. The two age groups
are of similar size, so the reference moved between draws, and the coefficient
reported is the one for the OTHER group, so its sign flipped with the
reference. An interval built from draws of both signs holds zero whatever the
quantity is, which is why the first step could not reject.

| cell | ΔCSD against A0 | 90 per cent interval | exact p | Holm threshold |
|---|---|---|---|---|
| A4 fluency | +0.0842 | +0.0447 to +0.1252 | 0.001999 | 0.00769231 |
| A5 w5 banded_3ratio_accuracy_mae prosody | +0.0255 | +0.0104 to +0.0420 | 0.003998 | 0.00769231 |
| A5 w5 banded_3ratio_spearman prosody | +0.0254 | +0.0101 to +0.0418 | 0.004998 | 0.00833333 |
| A5 w5 historical_grid_damae prosody | +0.0261 | +0.0097 to +0.0439 | 0.006997 | 0.00909091 |

Accuracy rejects nothing. Of the 126 age cells read on this partition, 38
exclude zero before any correction for multiplicity. By option the census
is 30 for A1, 3 for A2, 30 for A3, 3 for A4 and 60 for A5, unchanged, since
the correction moved the intervals and not which cells exist.

**Seventeen of the 39 family cells exclude zero and four of them survive the
adjustment.** 4 of the 13 accuracy cells exclude zero, 7 of the 13 fluency
cells exclude zero and 6 of the 13 prosody cells exclude zero, while accuracy
rejects nothing, fluency rejects 1 of the 13 and prosody rejects 3 of the 13,
so the family rejects four cells of the 39. The gap between seventeen and four
is Holm doing what it is for: an unadjusted
interval that excludes zero is one test of thirteen, and the threshold that
places a cell is 0.10 / 13 rather than 0.10.

**The three families.** The table above gives the cells that reject. These
are the three families as a whole, with every interval recomputed:

| construct | tests | first threshold | rejected | largest movement in the family |
|---|---|---|---|---|
| accuracy | 13 | 0.0076923 | **0** | A5 w5 damae, +0.0240 [+0.0056, +0.0452] |
| fluency | 13 | 0.0076923 | **1** | A4, +0.0842 [+0.0447, +0.1252] |
| prosody | 13 | 0.0076923 | **3** | A4, +0.0387 [+0.0011, +0.0774] |

**A2, A3 and A4 across the three constructs:**

| construct | A2 | A3 | A4 |
|---|---|---|---|
| accuracy | -0.0134 [-0.0405, +0.0110] | -0.0076 [-0.0174, +0.0024] | -0.0196 [-0.0420, +0.0033] |
| fluency | +0.0557 [+0.0131, +0.1003] | -0.0043 [-0.0185, +0.0104] | +0.0842 [+0.0447, +0.1252] |
| prosody | +0.0270 [-0.0166, +0.0717] | -0.0021 [-0.0168, +0.0131] | +0.0387 [+0.0011, +0.0774] |

A3 still holds zero in all three and is still smaller in absolute value than
A2 or A4 in the same construct, so **the member that completed the family is
still not the member that moves it**. What changed is that A2 on fluency and
A4 on fluency and prosody no longer hold zero, and A4 on fluency is now the
largest movement of all 126 cells.

Of the 39 cells, 21 are equivalent under amendment 3's margin of 0.04, 1 is
shown NOT equivalent, and 17 are not shown either way. The four numbers of the
next sentence are the ones a reader has to add: of those 17 not shown, 14
nonetheless exclude zero and 3 do not, 2 in accuracy, 0 in fluency and 1 in
prosody. So 15 cells are not equivalent and exclude zero, of the 39, and 3 are
uninformative on both questions.

**The p values are needed and the intervals are not enough.** Every interval
here is at level 0.90, read from `metrics.py` rather than written into the
program, so the two sided test of whether one excludes zero is at alpha = 0.10
and Holm's first threshold is 0.10 / 13. A 90 per cent
interval bounds a p value only at 0.10, and the smallest threshold in a family
of 13 at alpha 0.10 is 0.00769231, so an interval that excludes zero does not
place a cell in the step down. These are two sided Monte Carlo p values from
the same 2,000 speaker draws, min(1, 2(a + 1) / 2001) with a the number of
draws on the far side of zero, so the floor is 0.000999 and none is exact in
the sense of a closed form. At these thresholds the granularity matters: A4 on
fluency has 1 draw on the opposite side against a rank limit of 6, and the
three prosody cells have 3, 4 and 6 against limits of 6, 7 and 8. A different
seed would move the total. The program now REFUSES a record that carries no
usable p value when it is run on the corrected readings, because such a cell
could only be entered as not rejected whatever it measures.

**All four widen the gap.** The baseline's own coefficient is positive in each
and the option's is larger, so neither crosses zero nor moves towards it: A4
on fluency goes from +0.0943 to +0.1784, and the three prosody cells from
+0.0961, +0.0904 and +0.1051 to +0.1216, +0.1158 and +0.1312. The coefficient
is for speakers 18 and over with speakers under 18 as the reference, from a
regression of the signed error, prediction minus human score, on the human
score categories and the group.

**The three prosody cells are one finding.** They are the same option in the
same window under three rules that are near copies, so they are three readings
of one comparison. The same option under the same rules at w10 does not
reject. Whether the window causes that is NOT tested: no interval of the
difference between windows was computed.

**The family of 13 stands.** Holm's thresholds shrink as a family grows, so
counting both A5 windows as separate members makes the procedure stricter and
not looser, and 13 is the strictest of the sizes amendment 13 considered. The
total is the same with each of the five rules of A3 in its place.

## Added at 21:36 on 6 December 2026: the R squared beside every coefficient, which amendment 2 asked for and no record held

Amendment 2 asks for the group coefficient AND the adjusted R squared beside
it, for CSD "the adjusted R squared of the full model over the one with the
score categories alone". Every record carries the coefficient. **None carries
the R squared.** `metrics.fairness` computes it under `adjusted_r2_gain` and
`equivalence.py` never writes it out, so the figure the amendment asks for
beside each coefficient did not exist anywhere in the module.

`csd_r2.py` in this directory fills it in without rerunning anything. The gain
is a property of one fit on the whole sample and not of the resampling, so it
costs two least-squares solves per cell and no draws at all. It reads the same
prediction stores the equivalence run read, from the path in each record's own
`baseline` field, and **refuses a cell whose coefficient it does not reproduce
to within 1e-9**, because reading the recorded path is the whole reason the fit
is the same fit.

Over all **39 cells** of the family, with age as the grouping and the
10 human score values as categories:

| | smallest | largest |
|---|---|---|
| baseline, adjusted R squared the group adds | 0.0001 | 0.0048 |
| option, adjusted R squared the group adds | 0.0002 | 0.0083 |

**The group explains under one per cent of the error variance anywhere in the
family, once the human score is accounted for.** The largest figure of all
78 halves is 0.0083.

That is the context the coefficients were missing, and it cuts both ways. The
largest coefficient change in the family, +0.0842 score points, belongs to
the cell whose R squared also moves most, from 0.0023 to 0.0083, so
the two agree about which cell is the strongest. But a coefficient of
+0.0842 score points sits in a model where the group accounts for
0.83 per cent of the error variance, so the conclusion the family already
reports for THIS cell, that it is shown not equivalent and survives the Holm
correction, is not a story about a large group effect being hard to detect.
Its p is 0.001999, against the first Holm threshold of 0.00769. Of the 39 cells, 21 are shown equivalent and 4 survive the correction
at B = 2,000. It is a small effect measured in a place where the group barely
enters.

The gain and the coefficient are different quantities and the program's
self-check shows it rather than asserting it: two planted cells whose
coefficients differ by 0.1112 carry gains of 0.0153 and 0.2981.

## The artefact, measured: both readings of A2 and A4 side by side

Every interval of this note is the corrected reading, including the two in the
table of the three options above. What the uncorrected reading gave for the
same two options is here, so the artefact can be read rather than described.
The point estimates are the same under both readings, because choosing the
reference group inside a draw does not move the estimate on the whole sample,
and it is the intervals that differ. From `csd_family.json` and from
`csd_family_original_readings.json` beside it:

| construct | A2, corrected | A2, uncorrected | A4, corrected | A4, uncorrected |
|---|---|---|---|---|
| accuracy | -0.0134 [-0.0405, +0.0110] | [-0.0352, +0.0321] | -0.0196 [-0.0420, +0.0033] | [-0.0389, +0.0347] |
| fluency | +0.0557 [+0.0131, +0.1003] | [-0.0901, +0.0911] | +0.0842 [+0.0447, +0.1252] | [-0.1131, +0.1195] |
| prosody | +0.0270 [-0.0166, +0.0717] | [-0.0592, +0.0626] | +0.0387 [+0.0011, +0.0774] | [-0.0643, +0.0733] |

All 6 of the six uncorrected intervals hold zero. That is what the
artefact does: with the reference chosen inside each draw the sign of the
change can flip with the draw, so the spread straddles zero by construction
and no cell can ever be shown to exclude it. **3 of the six corrected
intervals exclude zero**, and all 3 are among the 15 cells the family already
reports as not equivalent while excluding zero.

So the uncorrected column is not a second reading of the same quantity. It is
the artefact, and these are the figures that say so.

## The A5 row of the protocol's table of members names a path with a star in it

`PROTOCOL.md` gives the A5 member as
`a5-test-equivalence/w{5,10}-S2-*/equivalence.json`, which no checker and no
reader can resolve: expanded, neither `a5-test-equivalence/w5-S2-*/` nor
`a5-test-equivalence/w10-S2-*/` is a path, because the star is not one. **The
ten records are the ten S2 directories of `results/a5-test-equivalence/`**, two
windows by the five selection rules, and one of them, to name a real file, is
`results/a5-test-equivalence/w5-S2-spearman/equivalence.json`. Those ten are
on the evidence branch, at the same path they have here. No member changes and
no figure moves.
