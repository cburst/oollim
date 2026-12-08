## Amendment 4, 7 December 2026

Recorded before either run it describes and before any figure of either exists.
It changes no arm, no detector, no threshold and no statistic of the primary
reading, which stands as amendment 3 left it: F0 is the arm of this module and
nothing is promoted. It adds two sensitivity analyses, fixes what each one
computes, and writes down what each is expected to show, so that a result that
contradicts the expectation is reported as such.

The reason both are recorded now rather than taken as read is that one count,
made today from records this module already holds, says the pause block counts
something other than what its name says.

### 1. What the count says, which is why these two runs are asked for

`results/pauses-in-speech-2026-12-07/pauses-in-speech.json`, produced by
`pauses_in_speech.py` from `pauses_d1_intervals.json.gz`, `pauses_d1.json.gz`
and `pauses_d2.json.gz`, fits nothing and counts.

D1 calls a silence internal when it neither begins at 0 nor ends at the end of
the recording. The forced alignment of D2 reports a leading and a trailing
silence per recording, so between them is where the aligner placed tokens. Over
the 2,478 recordings both detectors could measure, at the primary setting of 35
dB below the peak with a minimum of 250 ms:

| D1 internal pauses | entirely outside the aligned speech | straddling an edge | wholly inside |
|---|---|---|---|
| 1,715 | 829 | 84 | 802 |

So 829 of the 1,715, which is 48.3 per cent, lie wholly in the region the
aligner calls non-speech, and 2,077 of the 2,478 recordings have no pause inside
the speech at all, against the 1,483 that D1 reports as having no internal pause.
At a minimum of 300 ms the same count reads 1,301, 596, 64 and 641.

This is a statement about the definition and not about the detector. D1 is
measuring the file faithfully. What it calls internal is not what a reader of
the word pause in a fluency feature would take it to mean, and the block P_ref
is built from exactly that count.

### 2. The sensitivity restricted to pauses inside the aligned speech

**What is computed.** The block P_ref is rebuilt with one change: a silence
counts only if it lies wholly inside the speech interval the D2 alignment gives,
from the leading silence to the duration minus the trailing silence. A silence
that straddles an edge is excluded, which is the conservative choice of the two
available and is fixed here rather than after seeing the figure. Every other
definition is the one the protocol fixes: the same levels, the same minimum
durations, the same six columns, the same phonation-time definition, and the
rates p5 and p6 from reference phones.

**What it is fitted on and read on.** The 1,979 covered training utterances and
the 499 covered development utterances of amendment 2, the same rows as every
arm of the primary reading, with speaker bootstrap intervals at 2,000 draws and
seed 42. The arms are F1, F4 and F5, the three that use the pause block without
the IPA block, plus F0 as the base.

**Why this is a sensitivity and not a new primary.** The single use of the
official test partition is not spent on it, and nothing here can promote an arm.
Amendment 3 declined that use and this does not reopen it. If this run were to
find a gain the promotion rule would not be satisfied by a sensitivity analysis
chosen after the primary reading, and this amendment says so now so that the
question cannot be raised later.

**What is expected, written before the run.**

- P1. Restricting the block to pauses inside the speech will not turn any arm
  that uses it into a gain over F0. Specifically, F1 fluency will stay below
  F0's 0.8831.
- P2. The restricted block will change F1 by less than the 0.01 the promotion
  rule asks for: the absolute difference between F1 fluency restricted and F1
  fluency as published, 0.8769, will be under 0.01.
- P3. F5, the block alone, will improve by more than F1 does, because it is the
  arm with nothing else to carry the signal and so the arm most exposed to what
  the block counts.
- P4. The number of recordings whose block becomes the no-pause case will rise
  from the 1,483 of D1 towards the 2,077 the count above gives.

P1 and P2 are predictions that the primary conclusion does not move. P3 and P4
are predictions about the direction of the change. A failure of any of the four
is reported as a failure in the note and in the README, with the figure.

### 3. The arms refitted at the 300 ms minimum

**What is computed.** The seven arms of the primary reading, refitted with D1 at
35 dB below the peak and a minimum pause of 300 ms rather than 250 ms, paired
with the D2 block at the same minimum, which this module already holds as
`results/pause_block_d2_300ms.npz`. Nothing else changes.

**Why.** The 300 ms minimum is one of the two the protocol fixes, and the arms
were read at one of them only. A reader comparing the two rows of the detector
table has no arm figures at the second, so the table reports a sensitivity of
the detector with no sensitivity of the reading that uses it.

**What is expected, written before the run.**

- P5. F0 will stay the best arm in both constructs, since it does not use the
  pause block and nothing about it changes.
- P6. Every arm that uses the pause block will stay below F0 in both constructs.
- P7. The ordering of the arms that use the block will not change: F1 above F4
  above F6 above F5 in fluency.

A failure of any of the three is reported as a failure.

### 4. What this amendment does not do

It does not change the arm of this module, which is F0. It does not spend the
single use of the test partition. It does not change the primary setting of D1,
which stays 35 dB with a minimum of 250 ms. It does not withdraw any figure of
the primary reading, and the published table of seven arms stands as it is.
