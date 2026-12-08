# Whose judgments the heads learn, on the official test partition

The public part of this module: seven heads per construct, the reserved
partition on which no choice was made, the group measure, and the speaker
bootstrap intervals. Four places where this reading departs from or adds to
`PROTOCOL.md` are listed in the last section of this note.

Fitted on the 2,000 training utterances and scored on the 2,500 utterances of
the official test partition. Intervals are 2,000 draws over the 125 test
speakers, seed 42. Everything is descriptive, as the protocol says.

## The question asked twice, because the first way is confounded

**The confounded way.** Every head, including each of the five fitted on a
single
rater column, correlates better with the mean of the five columns than with any
individual column. That is 0 of 15 heads preferring the rater they were trained
on, and it looks like a finding.

**It is not one.** The mean of five columns is a less noisy target than one
column, and a prediction correlates better with a less noisy target almost
mechanically. The comparison does not isolate what it appears to.

**The controlled way.** Among the five individual columns only, which are
comparably noisy, each head is scored against all five and the winner is taken.
A head that learned its own rater should win on its own column.

**7 of 15 heads score highest on the rater they were trained on.** That count
has no clean baseline, because the five columns are not equally easy to
predict.

The failures are not random, and that is the reason: in prosody every head
that misses prefers column 2, in fluency the two that miss prefer columns 2
and 4, and in accuracy the three that miss prefer columns 0 and 3. Those
columns are among the easiest to predict, so a head landing on them is not
evidence about the head. Which column the audio favours is not measured here.

**The statistic without that problem: remove the row effect and the column
effect from each construct's five by five Spearman matrix and read the
diagonal.** The row effect is that some heads are simply better, the column
effect that some raters are simply easier to predict, and what is left on the
diagonal is the own-column preference with both taken out. It is **positive in
15 of 15 cells, mean +0.0374**, highest +0.0728 and lowest +0.0145. That is the
finding the count was reaching for, and `results/own_column.py` computes it
with a self-check that a matrix built as a row effect plus a column effect
leaves a diagonal of exactly zero.

| construct | heads preferring their own column |
|---|---|
| accuracy | 2 of 5, columns 0 and 3 |
| fluency | 3 of 5, columns 2, 3 and 4 |
| prosody | 2 of 5, columns 2 and 3 |

## The age difference, what it is and what it is not

The group measure is the mean signed error for speakers under 18 minus the same
for speakers 18 and over, prediction minus score, on the diagonal where each
head is scored against the target it was fitted on.

| construct | heads whose gap excludes zero |
|---|---|
| accuracy | 5 of 7: columns 0, 1 and 2, the mean and the median |
| fluency | 1 of 7: column 0 |
| prosody | 0 of 7 |

5 of the seven accuracy heads have an interval excluding zero, and that count
is a description and not seven tests: the seven share features, speakers and
draws, and the mean and median heads are functions of the other five. The
released head is the median one and its interval is the figure to read.

For accuracy the mean head gives -0.2982 with an interval of -0.4996 to
-0.0855, the median head -0.2905 from -0.4978 to -0.0641, and the three
single-rater heads that exclude zero are column 0 at -0.5306, column 1 at
-0.4010 and column 2 at -0.5144, each beside its own column, since the three
in descending magnitude read as column order and column 1 is the smallest of
the three rather than the middle one. This is a description of the signed
error and not a finding about fairness. The signed error is unconditional: it
is not adjusted for the human score, so a group whose scores sit away from the
pooled mean will show a gap from regression towards that mean alone. The
quantity that controls for this is a conditional standardised difference and it
is not computed anywhere in this module.

The released head is the one on the median of the five columns, and its gap
on accuracy is -0.2905, interval [-0.4978, -0.0641]. The head on the mean of
the five gives -0.2982 [-0.4996, -0.0855], which is a different head and not
the released target.

**Column 3 is the only head with a positive gap in all three constructs**, at
+0.0651 on accuracy, +0.1584 on fluency and +0.0253 on prosody. In fluency
column 4 is also positive, +0.0150 [-0.2279, +0.2636], so column 3 is not the
only head with a positive gap anywhere. The two accuracy heads whose gaps
include zero are column 3 at +0.0651 and column 4 at -0.1099, so even within
the construct whose released
head excludes zero it is not excluded for every head. Among the single columns
fluency column 0 excludes zero as well, at -0.3241 [-0.5853, -0.0360].

**The exposure is one construct, not three.** The blocks `raters.json` stores
per fit say where PhoneticXeus enters: **only the accuracy heads use
PhoneticXeus**, on `xeus+phoneticxeus+ipa`, and the fluency and prosody heads
use none of it, on `xeus+xlsr`. So the headline above carries the exposure the
protocol asks to be marked, and the other two constructs do not.

For fluency and prosody the descriptive gaps are negative too, but the intervals
include zero for the mean head in both, so they are not reported as findings.
All 2,000 draws were usable for the gap, because both age groups appear in every
resample of the 125 speakers.

## The size and the sign of the gap depend on whose judgments the head learned

On accuracy the heads fitted on columns 0, 1 and 2 carry the large negative
gaps, and column 3, the one stated above as positive in all three constructs,
is the exception.

**The raters' own age differences, which `raters.json` does not carry.** With
no model in it: the mean score each column gives speakers under 18 minus the
mean it gives the rest, on the
reserved partition, with the same speaker bootstrap scheme, which is 2,000
draws of speakers at seed 42 and not the same draws as the head side, since
the two are drawn by different generators. On accuracy, columns 0, 1 and 2
give the younger speakers higher scores than the rest by +0.7122, +0.7241 and
+0.6822, each excluding zero, while column 3 scores them lower by -0.2110
[-0.6714, +0.2242], which includes zero, and column 4 is +0.2512 [-0.1229,
+0.6379], which also includes zero. So the three columns whose intervals
exclude zero on the young are the three whose heads carry the large negative
gaps, and the one column that scores the young lower, though not
distinguishably from zero, has the head with the positive gap.

**The statistic to read is each head's own age difference, not the gap.** The
signed error is prediction minus score, so the gap is the head's own age
difference minus the rater's: G equals H minus P. Each head's own difference H
has the same sign as its rater in 15 of 15 cells, Pearson +0.9452, slope
+0.4430, reproducing from 0.13 to 0.89 of it with a median 0.45. So the heads
follow their raters partially, by about 44 per cent, with the rest regressed
towards the pooled mean.

On the released head, the one on the median of the five columns: on accuracy
the humans score the younger speakers +0.4525 higher [+0.0020, +0.8833] and
the released head +0.1620 higher, so the head leans the same way as the humans
and by less, and the gap of -0.2905 is that shortfall. The gap being negative
does not mean the head scores younger speakers below older ones, and it does
not do so here. On fluency the humans give +0.1942 [-0.2332, +0.6147] and the
head +0.1051. On prosody the humans give +0.2577 [-0.1766, +0.6921] and the
head +0.0993. Only accuracy's human interval excludes zero, and each head
figure is a point estimate.

**Pairing the rater's difference against the head's gap gives Pearson
-0.9643, with opposite signs in 15 of 15 cells and a slope of -0.5570, and
that figure is largely built by the definition.** Because G equals H minus P,
correlating P against G correlates a quantity against something minus itself.
**A head with no age difference of its own would give exactly -1.0000 here**,
with opposite signs in every cell. So the -0.9643 cannot tell a head that
follows its rater from one that ignores age altogether, and its closeness to
-1 is not evidence of following, and it is reported here only to say that.
What is measured about the heads is the +0.4430: they follow the rater in part.

The rater measurement is not a control. It measures a second quantity on the
same rows, and the quantity that would control for the human score is a
conditional standardised difference, which is not computed anywhere in this
module. These figures do not establish that
any head treats younger speakers unfairly.

No interval is given for the -0.9643, nor for the +0.9452. The fifteen cells
are not independent: all three constructs are the same speakers and the same
utterances, and the five columns are five judgments of each one. An interval
would also need the heads' per-utterance predictions resampled with the
raters', and `raters.json` does not carry them, so what the figures rest on is
the sign agreeing in every cell and the size of the slope, not a p.

## Two checks that the figures rest on

**No leakage.** Two of the runs are recorded here, one without the reserved
partition and one with it. The 21 fits are identical in every field, including
the chosen penalty and the inner cross-validation value, and the training
feature digest matches. The test partition took no part in fitting.
`raters-train-only.json` holds the run without it.

**The correlation function refuses a shape it cannot read.** `pearson` ravels
both sides and refuses a length mismatch, because a column passed where a
vector is expected reads 0.0 without raising anything. Both call sites here
pass one-dimensional arrays and rankdata flattens, so the guard covers a shape
this file does not produce. `--self-check` runs ten cases, one of them that
shape, which reads 0.000000000000 without the ravel and 0.992277876714 with
it.

## What this note does not claim

**That a column is one rater.** The module card states it as an inference and
this module does not test it. If the columns are not stable individuals, the
count of 7 of 15 and the own-column residual are about columns and not about
people, and so is the relation between a head's age difference and its
column's.

**Anything about the data owner's corpus.** The J-AESOP part of the protocol
belongs to the data owner and is not implemented here.

**Any selection.** The protocol has no selection step and nothing here chooses
anything. The penalty comes from inner cross-validation on training utterances.

## Four places where this reading departs from or adds to the protocol

**The exposure mark.** The protocol asks for test rows of heads that use
PhoneticXeus to be marked as potentially optimistic. `raters.json` does not
carry that mark per row. Every head uses the same feature blocks as the
released head of its construct, so the exposure is the released one, and the
blocks stored per fit say where it is: only the accuracy heads use
PhoneticXeus, and the section above reads them.

**The rater side of the age difference.** The protocol asks for the difference
for every column as rater, and `raters.json` holds each head's gap only. The
rater side is measured by `results/rater_age.py` into
`results/rater-age.json`, which the two sections above read.

**The dependencies.** The protocol names X3f and X6 only in its J-AESOP
part, which is not implemented here, and names no source for the saved
features of the public part. What this module reads is X4's saved features and
the two speaker-disjoint partitions, which is what the card states.

**A chance baseline for the own-column count.** The protocol declares none,
and one in five would assume the five columns are equally easy to predict,
which they are not. The count of 7 of 15 is read with the own-column residual
of `results/own_column.py` beside it, which removes the row effect and the
column effect before reading the diagonal.
