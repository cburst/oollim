# The pause block restricted to the aligned speech, and the arms at 300 ms

7 December 2026. Both runs are the two sensitivity analyses amendment 4 fixed,
with their predictions, before either existed. Neither changes the arm of this
module, which is still F0, and neither spends the single use of the official
test partition.

**Of the seven statements registered, three failed.** P1, P5 and P6 hold at the
release gain, which is the primary reading, and fail at a per-block gain of 1.
P2, P3 and P7 hold in both. P4 is true by construction and is not a prediction.
Each failure is reported below with its figure and the sentence that failed is
quoted.

## What the order of the commits proves, and what it does not

`AMENDMENT-4.md` was first committed at 10:11 on 7 December 2026 and the records
of both readings at 10:34, so the amendment is registered in a commit that
precedes the commit of either result. That is all the history proves. It does
not prove that neither program had been run before the amendment was written,
because a run leaves no mark in the history until its record is committed. The
claim made here is the one the commits support and no more.

## Why the first run was asked for

D1 calls a silence internal when it neither begins at 0 nor ends at the end of
the recording. That is a property of the file. The D2 forced alignment reports a
leading and a trailing silence per recording, so between them is where the
aligner placed tokens, and a silence outside that interval is not a pause in the
speech by any reading of the word.

`pauses-in-speech.json` in the directory beside this one counts how the two
definitions differ, over the 2,478 recordings both detectors could measure. At
the primary setting of 35 dB below the peak with a minimum of 250 ms:

| D1 internal pauses | entirely outside the aligned speech | straddling an edge | wholly inside |
|---|---|---|---|
| 1,715 | 829 | 84 | 802 |

So 829 of the 1,715, 48.3 per cent, are wholly in the region the aligner calls
non-speech. 2,077 of the 2,478 recordings have no pause inside the speech at
all, where D1 reports 1,483 of the same recordings as having no internal pause.
At a minimum of 300 ms the same four counts are 1,301, 596, 64 and 641.

`restrict_to_speech.py` then rebuilds the block from the 802 alone, excluding a
silence that straddles an edge, which amendment 4 fixed as the conservative
choice before this ran. It reaches the same 802 by a different route from the
census, and the two programs agreeing is the only reason to believe either.

Everything else is the protocol's. The phonation time is still the total minus
every detected silence, leading and trailing included, so exactly one definition
moved. The self-check of the program shows that a restriction which moved the
phonation-time ratio would be caught, because that would have made every
published figure of this module incomparable with these.

## What the restriction does to the arms

The 1,979 covered training rows and the 499 covered development rows of
amendment 2, the same rows as the published reading, 2,000 speaker draws at seed
42. None of the 22 recordings the alignment never reached is one of those rows,
so the restriction applies to every row of the fit and no value is invented.

Both runs are tabled whole, every arm and both constructs. Choosing which cells
to show after seeing which ones embarrass a prediction is the error this
module's protocol was written against, so the cells are not selected here.

**At the release gain, which is the primary reading.**

| arm | fluency published | restricted | change | prosody published | restricted | change |
|---|---|---|---|---|---|---|
| **F0** | **0.8831** | **0.8831** | **none** | **0.8879** | **0.8879** | **none** |
| F1 | 0.8769 | 0.8795 | +0.0026 | 0.8812 | 0.8826 | +0.0013 |
| F2 | 0.8781 | 0.8781 | none | 0.8818 | 0.8818 | none |
| F3 | 0.8748 | 0.8773 | +0.0025 | 0.8780 | 0.8784 | +0.0004 |
| F4 | 0.8745 | 0.8688 | -0.0056 | 0.8722 | 0.8719 | -0.0003 |
| F5 | 0.7303 | 0.7609 | +0.0306 | 0.7187 | 0.7395 | +0.0209 |
| F6 | 0.7620 | 0.7863 | +0.0243 | 0.7462 | 0.7630 | +0.0168 |

**At the per-block gain of 1, the sensitivity the protocol declared at line 49.**

| arm | fluency published | restricted | change | prosody published | restricted | change |
|---|---|---|---|---|---|---|
| **F0** | **0.8831** | **0.8831** | **none** | **0.8879** | **0.8879** | **none** |
| F1 | 0.8829 | 0.8834 | +0.0005 | 0.8878 | 0.8881 | +0.0003 |
| F2 | 0.8832 | 0.8832 | none | 0.8875 | 0.8875 | none |
| F3 | 0.8830 | 0.8838 | +0.0008 | 0.8873 | 0.8878 | +0.0005 |
| F4 | 0.8777 | 0.8780 | +0.0003 | 0.8819 | 0.8822 | +0.0003 |
| F5 | 0.7287 | 0.7586 | +0.0299 | 0.7176 | 0.7375 | +0.0199 |
| F6 | 0.7657 | 0.7845 | +0.0189 | 0.7508 | 0.7672 | +0.0164 |

F0 and F2 do not move at all in either run, and they are the two arms that use
no pause block. A reading where either had moved would be a reading of something
other than the restriction.

F2 fluency reads 0.8832 against F0's 0.8831 at gain 1 in the published reading
as well. That is not a consequence of the restriction and F2 uses no pause
block, so it is outside what prediction P1 was about.

**The direction is not uniform, and F4 is the exception.** 5 arms use the
block, so 10 cells of the reading can move. 8 improve, F5 most of all at
+0.0306 in fluency, and the two that fall are both F4: 0.0056 in fluency and
0.0003 in prosody. Its paired interval against F0 moves from [-0.0232,
+0.0020], which contains zero, to [-0.0297, -0.0044], which does not. So the
restriction makes F4's loss against the base significant where it was not, and
F4 is the arm that pairs the pause block with XEUS alone. Nothing in amendment
4 predicted that and nothing here explains it. It is reported because they are
the 2 cells of the 10 that moved against the direction of the other 8.

**And the restriction costs F1 its significance.** F1 is the arm the first
prediction named. In the published reading its paired interval against F0
excludes zero in both constructs, [-0.0158, -0.0005] in fluency and [-0.0156,
-0.0012] in prosody. Restricted, neither does: [-0.0124, +0.0027] and
[-0.0146, +0.0003]. At the 300 ms minimum of D1, read in the next section, the
fluency interval also stops excluding zero, at [-0.0164, +0.0000]. So the one
arm whose shortfall against F0 the published reading could call significant
stops being so under either change, which is the same finding as F5's gain
read from the other side: the block as published counts silence the speech
does not contain, and what it costs F0 is smaller than it looked.

## The four predictions of the first run

**P1 FAILED, in one of the two runs.** The prediction was: *"Restricting the
block to pauses inside the speech will not turn any arm that uses it into a gain
over F0. Specifically, F1 fluency will stay below F0's 0.8831."*

At the release gain the prediction holds in both of its parts: F1 fluency is
0.8795, below 0.8831, and no arm that uses the block is above F0.

At the per-block gain of 1 it fails in both of its parts. Three cells of the
restricted fit read above F0: F1 fluency by 0.0003, F1 prosody by 0.0002 and F3
fluency by 0.0007. F1 fluency reads 0.8834 against F0's 0.8831, which is above
the figure the prediction named.

**Which of those cells the registration covers.** Amendment 4 registered four
arms, F1, F4 and F5 against F0 as the base. The run refitted all seven, because
`fit_arms.py` fits the set it is given and the set is the protocol's, so F2,
F3 and F6 are read here without having been registered for this reading. Of the
three cells above F0, two are F1 and one is F3. So the failure of P1 stands on
F1 alone, which is a registered arm, and it would stand on F1 alone even if the
unregistered arms were set aside: the prediction named F1 fluency by its figure
and F1 fluency is the cell that broke it. The F3 cell is reported for
completeness and carries no part of the verdict.

The prediction did not say which of the two runs it was about. That omission is
in the amendment and it is why the result is recorded as a failure rather than
argued out of: a prediction that does not say where it applies cannot be rescued
after the fact by choosing the run where it held.

What the failure does not do is move any conclusion. The three gains are
+0.0002 to +0.0007, every one of their paired intervals contains zero
(F1 fluency [-0.0006, +0.0014], F1 prosody [-0.0008, +0.0012], F3 fluency
[-0.0020, +0.0038]), and the promotion rule asks for at least +0.01. The gain-1
run is also not a reading that can promote anything: it sets the per-block gain
to a value the release does not use, and it exists to separate what the block
measures from how wide it is.

**P2 holds.** *"The absolute difference between F1 fluency restricted and F1
fluency as published, 0.8769, will be under 0.01."* It is 0.0026.

**P3 holds.** *"F5, the block alone, will improve by more than F1 does."* F5
fluency improves by 0.0306 against F1's 0.0026, and F5 prosody by 0.0209 against
F1's 0.0013.

**P4 is true by construction and is not counted as a prediction.** *"The
number of recordings whose block becomes the no-pause case will rise from the
1,483 of D1 towards the 2,077 the count above gives."* It is 2,077 exactly, and
it could not have been anything else: the no-pause indicator is 1 for a
recording with no pause inside the speech, which is the quantity the census
counted, and the census and this prediction were committed together. What it
checks is that the two programs agree, which is worth checking and is not a
prediction about the world.

## The arms at the 300 ms minimum, and its three registered statements

`arms-300ms-d1-2026-12-07/arms-d1-300ms.json`. The 300 ms minimum is one of the
two the protocol fixes and the arms had been read at one of them only, so the
detector table reported a sensitivity of the detector with no sensitivity of the
reading that uses it. This is the D1 side of it, and the D2 side is in
ARMS-NOTE.md
from 6 December.

| arm | fluency 250 ms | 300 ms | prosody 250 ms | 300 ms |
|---|---|---|---|---|
| **F0** | **0.8831** | **0.8831** | **0.8879** | **0.8879** |
| F1 | 0.8769 | 0.8770 | 0.8812 | 0.8818 |
| F2 | 0.8781 | 0.8781 | 0.8818 | 0.8818 |
| F3 | 0.8748 | 0.8743 | 0.8780 | 0.8786 |
| F4 | 0.8745 | 0.8733 | 0.8722 | 0.8722 |
| F5 | 0.7303 | 0.7361 | 0.7187 | 0.7247 |
| F6 | 0.7620 | 0.7636 | 0.7462 | 0.7490 |

10 of the 14 cells moved and the 4 that did not are F0 and F2, the arms with no
pause block, which is the same invariant as above. F4 prosody is one of the 10
and shows 0.8722 in both columns: at full precision it reads 0.8721977739 at
250 ms and 0.8721892974 at 300 ms, so the move is in the seventh decimal and
the table rounds it away.

**P5 holds at the release gain and FAILS at gain 1.** At the release gain F0
is the best arm in both constructs at 300 ms: 0.8831 against the next best
0.8781 in fluency, and 0.8879 against 0.8818 in prosody. At the per-block gain
of 1 it is not: F2 fluency reads 0.000079 above F0 and F3 fluency 0.000061, in
the P_ref run of the same record, and in the P_px run F1 fluency reads 0.000130
and F3 fluency 0.000316 above it.

**P6 holds at the release gain and FAILS at gain 1.** At the release gain every
arm that uses the pause block is below F0 in both constructs, from F1 at -0.0061
in fluency to F5 at -0.1470. At gain 1 three of them are above it, F3 in the
P_ref run and F1 and F3 in the P_px run, by the margins just given. F2 is not
one of them, because it uses no pause block, which is why P5 fails on a cell P6
says nothing about.

**P7 holds.** The ordering of the arms that use the block is unchanged:
F1 0.8770, F4 0.8733, F6 0.7636, F5 0.7361 in fluency.

## What these two runs change, and what they do not

They do not change the arm of this module. No arm reaches the +0.01 the
promotion rule asks for in any reading on record, and at the release gain every
arm that uses the pause block is below F0 in both constructs.

**F0 does not lead everywhere.** Of the 16 readings the arms records of this
module hold, 8 have some arm above F0 and all 8 are at a per-block gain of 1.
The largest margin in any of them is 0.000732, F3 fluency in the restricted
run, which the tables here print as 0.0007.

They change what a reader should understand the published pause block to be
measuring. Fewer than half of the pauses P_ref counts at the primary setting are
inside the speech the aligner found, and restricting it to those improves every
arm that uses it except one. The block is therefore a worse measurement of
pausing than its name suggests, and amendment 3's conclusion that it does not
help survives the better measurement rather than depending on the worse one.

The single use of the official test partition is not spent, and no figure of the
primary reading is withdrawn.

## What is in this directory

- `pauses-restricted.json.gz`: the restricted pause block, one row per
  recording, committed compressed because the table is 7.7 MiB of JSON and
  399 KiB gzipped. `fit_arms.py` reads either form.
- `arms.json`: the seven arms refitted on that block, in both runs of the
  per-block gain, with the paired intervals.
- `arms-restricted.log`: the console output of the fit.
