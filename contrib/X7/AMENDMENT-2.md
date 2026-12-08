## Amendment 2, 1 December 2026

Recorded before any head of this module has been fitted and before any of the
seven arms has a figure. It changes no threshold, no detector, no arm and no
statistic, and it adds no measure. It records one place where a rule this
protocol borrows does not reach, and fixes the row set the selection uses, which
that gap leaves undetermined.

### The rule this protocol borrows, and the premise inside it

The evaluation section of this protocol defers to another module by name: the
test partition is used once "through the pipeline and the coverage rule of
module X4". That rule, `contrib/X4/PROTOCOL.md` lines 52 to 63, keeps every row
as the primary analysis and the covered subset as the secondary, and reports
both. Its last sentence extends the same treatment to the 2,000 training
utterances.

It works by a premise stated in its own words: the references whose words fall
outside the pinned dictionary "receive the incomplete-reference phone features
that `phone_evidence` already produces". The rule keeps every row because every
row still has a feature.

**That premise does not hold for detector D2 of this module.** D2 takes the gaps
of a forced alignment of the reference tokens, so a row whose reference is
incomplete has nothing to align against, and the store of X4 marks exactly those
rows `ctc_alignable: false`. D2 reads the marker and emits nothing for them. It
is not a failure of the aligner and no alignment is attempted.

Detector D1 is not affected in the same way. It reads the waveform and emits a
block for every row. Its rate columns for an incomplete row rest on a phone
count that is short of what the speaker said, because the unknown word
contributes no phones, which is the incomplete-reference treatment the borrowed
rule describes rather than an exception to it.

### How many rows, by split

Counted by the survey of X9 on 10 November 2026, before this module measured
anything, and confirmed by the marker of the store and by the coverage field
each detector of this module writes.

| split | references | incomplete | covered |
|---|---|---|---|
| training | 2,000 | 21 | 1,979 |
| development | 500 | 1 | 499 |
| official test | 2,500 | 17 | 2,483 |

The 22 of the training store are the 21 of the training split and the 1 of the
development split.

### The row set of the selection, fixed here

The protocol selects among the seven arms on the 500 development utterances. A
selection compares arms, and two arms compared on different rows differ by their
rows as well as by their features, so the row set has to be the same for all
seven. The covered subset is the only row set on which all seven exist, because
five of them use the pause block and the block has a version that does not exist
on an incomplete row.

So, fixed before any fit:

- Every one of the seven arms is fitted on the **1,979 covered training
  utterances** and selected on the **499 covered development utterances**. That
  is 21 training rows and 1 development row left out, and the counts are
  reported with the selection rather than left to be inferred.
- The same row set applies to the arms that use no pause block, F0 and F2, even
  though they exist on every row. They are in the comparison, so they are on its
  rows.
- The promotion rule is unchanged: a gain of at least 0.01 and no corpus losing
  more than 0.02.

This narrows the borrowed rule rather than contradicting it. That rule governs
what is reported, and both coverage versions are reported. The selection is a
choice and not a report, and a choice among arms needs one row set.

### The reporting of the single use of the test partition

Unchanged in substance, and spelled out because the premise above makes it
ambiguous for one case.

- An arm that uses no pause block, or that uses the D1 version of it, exists on
  every row of the partition. It is reported in T-all as primary and T-cov as
  secondary, as the borrowed rule says, with the 17 incomplete rows carrying the
  incomplete-reference treatment in T-all.
- An arm that uses the D2 version of the block **exists only in T-cov**, because
  the 17 incomplete rows have no D2 feature. Its T-all is not missing by choice
  and is not to be filled by any substitute. The reading says so in those words
  and reports T-cov alone for it.
- A comparison between an arm over D1 and an arm over D2 is made in T-cov, where
  both exist. The T-all figure of the D1 arm is its own primary and is not
  compared against a D2 figure that does not exist.

### What this amendment does not do

It does not drop the incomplete rows from the reporting, which is what the
borrowed rule forbids and what an earlier proposal in this work would have done.
Keeping them as the primary analysis is that rule, fixed before any evaluation,
and this amendment leaves it standing everywhere a feature exists for them.

It states no preference between the two versions of the block. Amendment 1
already makes P_ref primary on the test partition, for the exposure reason, and
nothing here adds to or subtracts from that.
