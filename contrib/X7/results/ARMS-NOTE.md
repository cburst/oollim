# The seven arms, read on development, and the pause block does not help

**Nothing here is a selection.** The protocol selects under the project
promotion rule, which the release decides per corpus, and this reading covers
one of the project's three corpora. The report carries `selects_nothing: true`
and the reason.

Rows, fixed by amendment 2 before any fit: every arm fitted on the 1,979 covered
training utterances and read on the 499 covered development utterances, with 21
training rows and 1 development row left out. The penalty is chosen per
construct by speaker-grouped folds inside the fitting rows, which the protocol
does not fix, and the alpha of every cell is in the result file. Intervals are speaker bootstrap intervals
with 2,000 draws and seed 42, as line 109 asks.

## The primary run: no arm gains, and every arm with the block loses

P_ref with the release per-block gain. Spearman on the 499, with the change
against F0, which is the release block set for fluency.

| arm | blocks | fluency | against F0 | prosody | against F0 |
|---|---|---|---|---|---|
| **F0** | xeus+xlsr | **0.8831** | base | **0.8879** | base |
| F1 | F0+P | 0.8769 | -0.0062 | 0.8812 | -0.0066 |
| F2 | F0+ipa | 0.8781 | -0.0049 | 0.8818 | -0.0061 |
| F3 | F0+ipa+P | 0.8748 | -0.0082 | 0.8780 | -0.0099 |
| F4 | xeus+P | 0.8745 | -0.0086 | 0.8722 | -0.0157 |
| F5 | P alone | 0.7303 | -0.1528 | 0.7187 | -0.1692 |
| F6 | ipa+P | 0.7620 | -0.1211 | 0.7462 | -0.1417 |

**The base is the best arm in both constructs.** The best non-base arm is F2 at
-0.0049, and F2 does not use the pause block at all. Every arm that uses it is
below the base.

## What that does to the question this module was blocked on

The promotion rule has two thresholds, a gain of at least 0.01 and no corpus
losing more than 0.02. Only the first is evaluable here, which is why the
selection was held.

**The first threshold alone settles it.** No arm reaches a gain of 0.01 in
either construct. The best is -0.0049 and the direction is negative throughout,
so there is no candidate for the second threshold to be applied to. The two
corpora that are missing would decide between candidates and there are none.

That is reported here as a reading and **not as a selection**, which is a
distinction with content: a selection is an act of the protocol and this is an
arithmetic observation about a threshold. If the missing corpora arrive and the
rule is applied there, this table is what it will be applied to, and the outcome
it points at is that no arm is promoted.

## The harm comes from the gain, not from the features

Line 49 of the protocol asks for a sensitivity run with the per-block gain set
to 1, and that run is what explains the table above.

The release gain is the square root of 2048 divided by the block width, which
equalizes blocks of different widths. For the two encoders it is 1.000. For the
17 phone diagnostics it is 10.976. **For the 7 columns of the pause block it is
17.105.**

Each figure below is the arm minus F0 **on the same resampled speakers in
every draw**, with the 95 per cent interval of that difference. Two arms differ
only by which blocks enter the design, so every draw is shared and the
difference costs a subtraction, where the marginal interval of each arm says
nothing about a difference measured on the same speakers.

| arm | release gain | gain 1 | the gain costs |
|---|---|---|---|
| F1, P_ref | -0.0062 [-0.0158, -0.0005] | -0.0002 [-0.0008, +0.0005] | 0.0060 |
| F2, no P | -0.0049 [-0.0214, +0.0068] | +0.0001 [-0.0025, +0.0026] | 0.0050 |
| F3, P_ref | -0.0082 [-0.0268, +0.0038] | -0.0001 [-0.0029, +0.0025] | 0.0081 |
| F1, P_px | -0.0019 [-0.0074, +0.0037] | +0.0002 [-0.0007, +0.0011] | 0.0020 |
| F3, P_px | -0.0064 [-0.0235, +0.0060] | +0.0003 [-0.0026, +0.0030] | 0.0066 |

**With the gain set to 1 the null is measured rather than inferred.** Over F1,
F2 and F3 in both constructs and both versions of the block, that is twelve
cells, **none excludes zero**, the largest difference from the base is 0.0005,
and the widest of the twelve intervals spans 0.0056. An interval that narrow
holding zero is what it looks like for a block to neither help nor harm, and
it is a stronger statement than the point differences alone could make.

**With the release gain, two of those twelve exclude zero**, both F1 with
P_ref: -0.0062 [-0.0158, -0.0005] in fluency and -0.0066 [-0.0156, -0.0012] in prosody. So the cost of the gain is not merely
a point difference either. The five cells above cost between 0.0019 and 0.0082.

So the arms that add a narrow block to the two encoders are not harmed by the
block's information. They are harmed by multiplying seven columns by 17.1, or
seventeen columns by 11.0, beside two blocks of 2048 columns multiplied by 1.
The ridge then spends coefficient budget on columns whose share of the
information does not match their scale.

That reading does not extend to the arms where the narrow block is most of the
design. F5 is the block alone and F4 is the block with one encoder, and those
stay far below the base at either gain, F5 at -0.1528 and -0.1544. There the
figure is about the information in seven columns and not about their scale.

## The two versions of the block

P_px, from detector D2, hurts less than P_ref with the release gain: F1 is
-0.0019 against -0.0062, and F3 is -0.0064 against -0.0082. None of the four
intervals of those two P_px cells, in either construct, excludes zero, and both
P_ref cells of F1 do, so the comparison of the two versions rests on one side
of it being measurable and the other not.

**The blocks differ in how often they find anything.** D2 confirmed finds a
pause in 12.4 per cent of recordings where D1 finds one in 40.2 per cent, so
the D2 block is closer to a constant. That cannot be the explanation, and the
reason is in the fit rather than in the blocks. `fit_arms.py` standardizes
every column before the ridge sees it, dividing by that column's own scale, so
the raw spread of a column is divided out before the gain is applied, and a
block being flatter in some column changes nothing about what an inflated gain
does to it.

So the difference between -0.0019 and -0.0062 is not explained here, and **it
is reported as unexplained.**

Amendment 1 makes P_ref the primary version for the exposure reason, and nothing
here changes that. P_px is the declared secondary and this comparison is a
sensitivity.

## What this does not say

No figure here is from the official test partition, and the module has not used
it. No arm is selected. The marginal intervals are wide, as 25 development
speakers give: F0 fluency is 0.8831 with a 95 per cent interval of 0.7633 to
0.9203, and F1 is 0.8769 with 0.7516 to 0.9162, so each contains the other's
point estimate. That is not the test of the difference, and the test of the
difference says otherwise: the paired interval, which resamples the same
speakers in both arms, is [-0.0158, -0.0005] and excludes zero. Two overlapping
marginal intervals do not make a difference insignificant, and this pair is the
example. The differences in this note are point estimates on 499 utterances and
the promotion rule is a rule about point estimates, which is why the reading
above is about the rule rather than about significance.

**What the figure quoted from the other module is, exactly.** Amendment 3
declines a test reading of F0 and gives, as the reason, that the module which
fixed the evaluation already reads that block set on that partition at 0.7948
Pearson for fluency with an interval of 0.7222 to 0.8482. Those three figures
are one row of that module's table, and not the row of the released head: it
is the row that refits the same blocks and penalties on all 2,500 train rows.
In the same table the released head of that block set reads 0.7882 with an
interval of 0.7221 to 0.8397 on this partition, and the ten rows this block
set has for fluency on it, five of the released heads and five of the refit,
run from 0.7870 to 0.7948 under the five selection rules. The row quoted is
the largest of the ten by test Pearson, and that table's own pairing labels it
descriptive for that reason. So the quotation stands as what that
reading reports under one rule chosen after the fact, and not as the figure of
the block set. The amendment is registered text and is not rewritten. This is
where the figure is qualified, and the full figure checker, on the branch
`evidence/X7`, names it as coming from another module's records rather than
from any record here.

## The arms at 300 ms, which the protocol asked for

The protocol repeats everything at 300 ms and reports both. The D1 detector
carried both from the start in its six settings. The arms were fitted on the
D2 block at 250 ms alone, so the sensitivity the protocol asks for over the
ARMS did not exist. `arms_d2_300ms.json` beside this note is the whole set of
arms refitted on the 300 ms block, same features, same seed, same 2000
draws, same base.

THE INVARIANT HELD AGAIN, and it is the reason this reading can be trusted.
Of the 48 cells, 15 moved at the fourth decimal of the difference, which is
the precision this table prints, and 20 moved at full precision. **All of them
are in the two P_px runs**, because P_px is the arm that reads the D2 block and
300 ms is a D2 threshold. At full precision the 20 are every cell of the five
arms that read a pause block in those two runs, 10 of 10 in each, and 0 of the
other 24 cells moved: 0 in a P_ref run and 0 in F0 or F2, the two arms that
use no pause block. A reading where any of those had moved would be a
reading of something other than the threshold.

| run | arm | construct | 250 ms | 300 ms, paired against F0 |
|---|---|---|---|---|
| P_px, gain 1 | F4 | fluency | -0.0051 | -0.0050 [-0.0186, +0.0063] |
| P_px, gain 1 | F5 | fluency | -0.1044 | -0.1047 [-0.1786, -0.0571] |
| P_px, gain 1 | F6 | fluency | -0.0775 | -0.0776 [-0.1611, -0.0290] |
| P_px, gain 1 | F6 | prosody | -0.1013 | -0.1014 [-0.2036, -0.0376] |
| P_px, release gain | F1 | fluency | -0.0019 | -0.0017 [-0.0073, +0.0039] |
| P_px, release gain | F3 | fluency | -0.0064 | -0.0062 [-0.0235, +0.0061] |
| P_px, release gain | F3 | prosody | -0.0078 | -0.0077 [-0.0279, +0.0044] |
| P_px, release gain | F4 | fluency | -0.0093 | -0.0090 [-0.0265, +0.0023] |
| P_px, release gain | F4 | prosody | -0.0121 | -0.0121 [-0.0332, +0.0010] |
| P_px, release gain | F5 | fluency | -0.1076 | -0.1077 [-0.1845, -0.0603] |
| P_px, release gain | F5 | prosody | -0.1269 | -0.1268 [-0.2264, -0.0653] |
| P_px, release gain | F6 | fluency | -0.0753 | -0.0754 [-0.1559, -0.0277] |
| P_px, release gain | F6 | prosody | -0.0988 | -0.0991 [-0.1987, -0.0364] |

**Nothing promotes at 300 ms either.** The largest paired difference of any
arm in any run is +0.0003, against the protocol's promotion criterion
of +0.0100. Over F1, F2 and F3 in both constructs, in all four runs, 2 of the
24 paired intervals exclude zero and the widest of them spans 0.0329, which is
the interval of F3 in prosody with the release gain on P_ref.

Every move is in the fourth decimal, and that is the finding rather than a
disappointment. Raising the threshold drops 966 of the 4,200 gaps the detector
finds, 23.0 per cent, and only 2 of the 508 it confirms, so the block the arms
actually read barely changes. The columns that do change are the two rate
columns, through the phonation time, and they move the fit by less than a
thousandth of a point.

The block alone and the block with one encoder stay far below the base at
either threshold and either gain, F5 at -0.1702 in prosody with P_ref at gain
1. The pause block is not a feature set on its own at 250 ms and it is not one
at 300 ms.

The rows: 21 of the 2,000 training rows (1.05 per cent) and 1 development row
are left out, as `arms.json` records.
