## Amendment 3, 1 December 2026

Recorded after the development figures of the seven arms and before any reading
of the official test partition by this module. It changes no arm, no detector,
no threshold and no statistic. It records the result of the selection, declines
the single use of the partition with the reason, and retires one step that is no
longer needed.

### 1. The selection result is F0, and no arm is promoted

The arms were fitted on the 1,979 covered training utterances and read on the
499 covered development utterances, which amendment 2 fixed before any fit.
`results/ARMS-NOTE.md` and `results/arms.json` hold the figures.

In the primary run, F0 is the best arm in both constructs: 0.8831 on fluency and
0.8879 on prosody. Every arm that adds the pause block is below it, from -0.0062
for F1 to -0.1528 for the block alone, and the best arm that is not the base is
F2 at -0.0049, which uses no pause block.

The promotion rule asks for a gain of at least 0.01. **No arm reaches it in
either construct and every change is negative.** So nothing is promoted and the
arm of this module is F0.

That conclusion does not depend on which reading of the promotion rule is taken.
The rule has two parts, a required gain and an allowed loss, and only the first
decides anything here. Line 104 puts the selection on the 500 development
utterances of SpeechOcean762, so that is where the gain is measured, and nothing
in lines 104 or 105 measures a gain in another corpus. The clause about a corpus
losing more than 0.02 is a constraint on losses, which applies to a candidate,
and there is no candidate. So the two corpora that are not on the measuring host
would decide between arms that do not exist, and the result stands without them.

The reading that explains the result is in the note and comes from a sensitivity
the protocol declared in advance, at line 49: with the per-block gain set to 1,
adding either narrow block to the two encoders moves the figure by at most
0.0003, where the release gain of 17.105 for seven columns costs between 0.0018
and 0.0082. The arms are not harmed by what the pause block measures. They are
harmed by its width beside two blocks of 2048 columns.

### 2. The single use of the partition is not spent, and the reason is a precedent

F0 is the release block set for fluency and prosody. Reading it on the test
partition would not answer a question that is open: module X4 reads that block
set on that partition and reports it, with both coverage versions, and
`contrib/X4/results/tables.md` gives it at 0.7948 Pearson for fluency with an
interval of 0.7222 to 0.8482.

Amendment 7 of the lower-cost module set the precedent for declining a reading:
it declined one window because the option reproduced the release everywhere but
one recording, so the reading would have returned the release figures and spent
the partition's single use on a question already answered.

**This case is weaker than that one and the difference is stated rather than
glossed.** That precedent rested on a bitwise identity measured through the
loader. This one does not. A reading of F0 here would use the release block set
fitted on 1,979 rows where X4 fits on 2,000, which is 1.05 per cent fewer, and
with the penalty chosen by the inner folds of this module rather than by the
rule X4 used. So the figures would differ, by an amount no one has measured.

What makes declining right anyway is the size of the question against the size
of the instrument. The interval X4 reports on that design is 0.126 wide. A
difference produced by removing 21 of 2,000 training rows and changing a penalty
rule is not something a 0.126 interval can resolve, and buying it would cost the
only reading this module has.

So the single use is not spent. This module cites X4 for the test-partition
behaviour of its arm, and `results/TEST-READINGS-NOTE.md` is updated to record
the decline and this reason. If the two missing corpora ever arrive and the
promotion rule produces a candidate that is not the base, the use is still
unspent and available for it.

### 3. The pause block over the test store is no longer needed

The account of readings listed, as step one of four, the block over the test
store, features only. That step existed to prepare a reading of an arm that uses
the pause block. No such arm is promoted, so the step is retired and not merely
postponed.

What this does not retire: the block over the training store, which is measured
and filed, and the two detectors, which are measured and filed. Those are the
figures the result above rests on, and they stand whether or not anything was
promoted.

### What this amendment does not do

It does not say the pause block is useless. It says no arm using it gains 0.01
on the development utterances of this corpus at the gain the protocol fixes, and
the note says the gain is what produced that. A different width rule, or another
corpus, is a different question and this amendment settles neither.

It does not touch amendment 1, which makes P_ref primary over P_px, or amendment
2, which fixes the rows. Both stand and both were applied here.
