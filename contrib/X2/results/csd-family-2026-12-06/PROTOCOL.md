# The confirmatory family of amendment 2, computed once

Written at 03:38 on 6 December 2026, before the family was computed and
before any figure of the computation existed. Amendment 13 fixes the family and
says it "is computed once, after the last member that will be run has been read,
which is A3". A3 was read at 15:57 on 5 December 2026 and its paired test
followed the same evening, so the condition is met and this is that computation.

## What is computed

For each construct, the Holm adjustment of amendment 2 over the family amendment
13 fixes: the age CSD change against A0 on the official test partition,
`ΔCSD = CSD(option) - CSD(A0)`, with the paired speaker bootstrap of 2,000 draws
at seed 42 that produced every interval in the records.

The family holds **13 tests per construct**, which amendment 13 fixes as every
cell for which a primary ΔCSD was computed:

| member | cells per construct | record |
|---|---|---|
| A2 | 1 | `test-reading-2026-12-04/equivalence-A2.json` |
| A4 | 1 | `test-reading-2026-12-04/equivalence-A4.json` |
| A5 | 10 | `a5-test-equivalence/w{5,10}-S2-*/equivalence.json` |
| A3 | 1 | `test-equivalence-a1-a3-2026-12-05/equivalence-S2-A3.json` |

Three families, one per construct, because amendment 13 fixes the adjustment as
within a construct. The released-heads arm of any option is excluded, which is
amendment 7's sensitivity clause and amendment 13's exclusion: for A5 that drops
its ten S1 cells, and for A3 it drops the S1 arm of the paired test.

**A1 is not in the family.** Amendment 2 line 31 puts it outside and reports it
descriptively, and the same line does that for A6.

**The gender grouping is not in the family.** Amendment 2 names age for the
confirmatory test. Gender is part of amendment 3's equivalence intersection and
is tested there.

## Which cell of A3, and why the choice cannot carry the result

Amendment 13 was written when A3 was unread and gives it one cell, as it gives
A2 and A4 one each. The reading produced five, because the evaluator reports the
five selection rules of the module and the paired test was run over all of them.
The cell taken here is the one under the rule the module reports as its headline,
`spearman`, which is the rule A2's and A4's single cells are also under.

That choice is named before the computation rather than after it. It is also
shown not to matter: the program reports the same adjustment with each of the
five rules in A3's place, and refuses if the five disagree. A choice among five
cells made after the figures exist would be a selection on the test partition,
which is the thing amendment 13 forbids, so the robustness is reported and the
headline rule stays the headline.

## How a Holm adjustment is applied to an interval

Amendment 2 fixes the statistic and the interval and says "a Holm adjustment over
the options that were run". Holm is a procedure over p values and the records
hold intervals, so the bridge is stated here before it is used.

The interval of every cell is the 90 per cent percentile interval of the paired
bootstrap, which is `metrics.EQUIVALENCE_LEVEL` and two one sided tests at
alpha = .05. The test amendment 2 reports on is whether that interval excludes
zero, which is a two sided test at **alpha = 0.10**.

**The lemma this computation rests on.** If the 90 per cent percentile interval
`[q05, q95]` of a cell contains zero, then at least 5 per cent of the draws fall
at or below zero and at least 5 per cent fall at or above it, so the two sided
percentile bootstrap p value of that cell is at least 0.10.

Holm's first step compares the smallest p value of the family against
`alpha / m`, which is `0.10 / 13`, about 0.0077. A p value of at least 0.10
cannot be below that, so if every member's unadjusted interval contains zero the
first step rejects nothing and the procedure stops with every cell
inconclusive. No draw has to be stored for that conclusion and none is: the
records hold intervals, and the lemma is what lets an interval answer.

**Where the lemma does not reach, the program refuses.** A cell whose unadjusted
interval excludes zero has a p value below 0.10 and the records do not say how
far below, so its rank in the step down cannot be derived from an interval. The
program does not guess and does not fall back on the point difference. It
refuses, names the cell, and says what is owed: a rerun of that cell's bootstrap
that stores its draws, which is `equivalence.py` with the draws kept rather than
summarised. That path is not taken here because no member needs it.

## No prediction is formed, and why that is not a lapse

The standing rule of this module is that a protocol carries its predictions
before any figure exists. Here the figures the conclusion depends on already
exist and are committed: the unadjusted interval of every one of the 13 members
is in a record of 4 or 5 December 2026. By the lemma above, the outcome of the
adjustment follows from those intervals arithmetically.

So a prediction written now would be a restatement of a committed record rather
than a prediction, and writing one would make this protocol look like it risked
something it did not. **What this protocol fixes instead is the method**: the
family, the alpha, the bridge from interval to p value, the cell taken for A3,
and the refusal. Those were all fixable before the computation and are fixed
here.

## What this does not do

- It does not read anything, run anything or measure anything. It reads committed
  records of readings already taken, and no figure of time or of memory is
  produced or quoted.
- It does not reopen A3's rejection, which rests on the score half of the
  acceptance rule on the development utterances, and amendment 3 says a test
  result does not change the choice.
- It does not change A1's eligibility or the default profile.
- It does not touch the 81 cell equivalence tests of amendment 3. Those are a
  different family with a different rule and amendment 2's adjustment is not
  applied to them.

## Figures derived here

None. This protocol fixes a method and carries no figure of its own. The figures
are in `NOTE.md` beside it, derived by `csd_family.py` from the records named
above and checked by `check_figures.py`.
