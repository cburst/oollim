# A1, scaled dot product attention at inference: the one option of three that is equivalent

Date of the reading: 4 December 2026. Option A1 of the protocol, refitted on the
official training split and tested by the rule of amendment 3 against A0,
the research scoring path with E1, which runs eager attention.

**A1 is equivalent to A0 in every one of the 81 cells.** It is the only
one of the three options read this week that is, and the margin it leaves is not
a narrow one: the largest absolute difference over the 81 cells is 1.680e-06
against a smallest margin of 0.01, and no cell uses more than 0.07 per cent of
the margin it is tested against. A2 and A4 fail 56 and 47 of the same 81, 18
and 10 of those failures also excluding zero, as `equivalence-A2.json` and
`equivalence-A4.json` record. Of A2's 56, 8 are overall cells and 48 are group
cells, and of A4's 47, 7 and 40: both arms fail most of what they are asked
about, and they fail it in the group cells. Both arms were read from the same stores with the
bootstrap of amendment 13 as corrected, and the earlier readings are on the
evidence branch.

## What A1 is, and why every earlier A1 figure was discarded

A1 sets the scaled dot product attention path at inference instead of the
eager path of A0, which materializes the attention maps. A run-time patch sets the
flag on the vendored PhoneticXeus class and binds a replacement forward on the
pinned ESPnet class. No checksummed file is edited.

The earlier products of this option are not products of this option, and
`A1-A3-SUPERSEDED.md`, at the same path on the evidence branch, records why. `Module._call_impl` binds `forward_call` before it runs
the pre-hooks, so an instance whose forward is replaced from inside its own
pre-hook still runs the forward it was called with. The release path builds each
encoder, runs one forward and frees it, so the replacement never ran at all for
the xeus attention, which is the one of the two blocks that has no flag for its
forward to read. Every A1 figure before the fix measured the eager xeus
attention of A0, with its maps materialized, and the sdpa path applied to the
phonetic encoder alone.

That is the reason this note leads with a block-by-block comparison rather than
with the result. The result is only a result if the change reached the encoder.

## The proof that the change reached the encoder this time

Against the release feature store, matched by recording identifier and compared
row by row over the 2,500 utterances of the official training split:

| block | rows that move, of 2,500 | largest absolute move |
| --- | --- | --- |
| xeus | 2,500 | 7.629e-06 |
| phoneticxeus | 2,500 | 3.517e-06 |
| ipa | 2,486 | 2.628e-05 |
| xlsr | 0 | 0 |

**xlsr is the control, and xeus is the one that was missing.** A1 patches the
pinned ESPnet class and the vendored PhoneticXeus class, and the xlsr encoder
goes through neither, so its columns have to come out bitwise identical to the
release and they do, to the last bit, in all 2,500 rows. The extractor checked
thirteen of them against the reference store on its own as the pass ran and read
a largest difference of exactly zero. The three blocks above xlsr had to move,
and in the superseded products xeus did not move at all. `ipa` is the phone
diagnostics, which are read off the phonetic encoder, so it moves downstream of
phoneticxeus and in 14 recordings the move is below the precision it is written
at.

## The pass

2,500 utterances, no failures, 2,350 extracted in this run and 150 read from the
cache of a first attempt that was killed. 38 attention instances patched and
89,300 reached in all, with none refused, over four models walked. The E1
attention hook was active, counted 89,300 attention forwards, and retained
nothing after itself.

No timing from this pass is a cost measurement, and the extraction report says
so in its own `not_a_measurement_reason` field: the machine was not reserved
for this pass, and the product, not the timing, is what was wanted. The words
of that field name the condition and nothing else about the machine.

## Agreement

| | accuracy | fluency | prosody |
| --- | --- | --- | --- |
| A0, the research path with E1 | 0.6821 | 0.7728 | 0.7658 |
| A1 | 0.6821 | 0.7728 | 0.7658 |

The cross-validated Spearman correlation over the 2,000 training utterances is
the same to four decimals in all three constructs. The predictions themselves
are not identical: all three columns move, by at most 9.537e-07, which is the
arithmetic of a different attention path and not an alignment error. The two
stores are matched by recording identifier and the driver refuses them if their
identifier sets differ.

## Equivalence, over the 81 cells of amendment 3

The rule has 81 cells per option: fifteen over everybody, five measures by three
constructs, and 66 by group, which is three constructs by two groupings by two
groups by five measures plus one csd change per grouping. **A1 passes all 81.**

The five cells that use most of their margin, which is the honest way to show
that a verdict of equivalent is not a verdict that barely held:

| cell | difference | 90 per cent interval | margin | share of the margin used |
| --- | --- | --- | --- | --- |
| fluency, everybody, spearman | +0.000002 | [+0.000000, +0.000007] | 0.01 | 0.07% |
| fluency, under 18, pearson | -0.000000 | [-0.000000, -0.000000] | 0.01 | 0.00% |
| accuracy, under 18, pearson | +0.000000 | [-0.000000, +0.000000] | 0.01 | 0.00% |
| prosody, 18 and over, spearman | -0.000000 | [-0.000000, +0.000000] | 0.01 | 0.00% |
| fluency, men, spearman | +0.000000 | [+0.000000, +0.000000] | 0.01 | 0.00% |

A2 fails 56 cells, among them the age difference in the signed error, which
it widens by 0.1013 in accuracy, 0.0751 in fluency and 0.1106 in prosody, while
its overall signed error in accuracy was certified equivalent at -0.0066. Under A1 that gap moves by 1.9e-09 in accuracy, -1.7e-08 in fluency and
+1.5e-08 in prosody, and the csd change is of the same order in all six
construct-by-grouping cells. There is nothing here that cancels in a mean,
because there is nothing here.

## What this closes and what it does not

The agreement half of A1 is closed on the training partition. A1 is the one
option of the three a reader could adopt without changing what the system scores.

It does not close the cost half. Whether the sdpa path is worth adopting is a
question about time and peak memory, which this pass deliberately did not
measure, and the figures for that live in the cost sections of the module. It
does not touch the official test partition, which this reading is the
confirmation step for. That partition was read after the choice, on 5 December
2026, and read again on 6 December after the bootstrap of amendment 13 was
corrected. A1 is equivalent in all 81 cells in each of the ten readings, two
head arms by five selection rules, with no failure in either reading, and the
records of the second are in
`../reference-fixed-2026-12-06/a1a3-test-equivalence/`.

## How far the arithmetic moves, and what this reading does not carry

The stored predictions of A0 reproduce bitwise across the refactor of
`refit.py`, which is a statement about a float32 store whose representable step
just below 0.68 is 5.96e-08. The measures derived from them in double precision
move in a minority of leaves: of the 120 numeric leaves of the report the
refactor moves 70, by at most 2.144e-15, and two runs of the same commit move
71, by up to 2.220e-15. The same-commit move is the larger, so the refactor is
not distinguishable from run-to-run arithmetic, and the smallest margin of
amendment 3 is 4.5e12 times the larger move.

The two defects this reading found, the three records the paragraph above
compares and the record of a figure of it that was wrong are on the evidence
branch, at the same path this file has there.

**Which program wrote what.** `equivalence.py` wrote every `equivalence-*.json`
of this directory and every `equivalence.json` under
`../reference-fixed-2026-12-06/a1a3-test-equivalence/`, one per cell grid.
`refit.py` wrote the `refit-*.json` here and in
`../equivalence-a2a4-2026-12-04/`. `block-rows.json` is written by
`check_figures.py` beside this note, from the two feature stores, and is the
only record here that a checker rather than a run produced.

## Files beside this note

 - `refit-A0.json`, `refit-A1.json`: the two refits, with the measures by group.
 - `equivalence-A1.json`: the 81 cells, each with its interval and verdict.
 - `equivalence-A2.json` and `equivalence-A4.json`: the two arms through the
   fixed driver, both with the corrected bootstrap.
 - `extract-A1.json`: the extraction report of the pass, with the patch counts,
   the reference checks against the release store and the cache key.
 - `a1-close.log`: the run that compared the two prediction stores and the two
   reports of the same commit, which is where the two moves above are from.
 - `a1-train.log`, `a1-equiv.log`, `a1-eq81.log`: the other runs, on the
   evidence branch at the same path.
 - In all four logs the lines around each run, which say when it started, when
   it ended, what status the program left, what the machine's load was, which
   part of the run follows and, in `a1-equiv.log`, what the equivalence of A1
   rests on, were typed in the language this work was discussed in and are
   given here in English. Nothing a program printed is touched.
 - `check_figures.py`: recomputes every figure above from the JSONs and requires
   each one verbatim in the documents it is given.
