# Detector D1 and the block P_ref, and how much of the corpus has a pause at all

**Which files to read.** `pauses_d1.json.gz` is the block and the aggregates,
committed compressed because the table is 8.1 MiB of JSON and 523 KiB gzipped,
and the raw intervals and the primary mapping come from a second run of the
same corpus, `pauses_d1_intervals.json.gz` and
`pauses_d1_silences_primary.json`, whose aggregates are identical to it,
**207,548 of 207,548 values with no tolerance**.

The raw output was then checked against the aggregates it is supposed to
describe, over the 15,000 cells of 2,500 recordings by six settings: the count
of internal pauses, the total silence time and the internal pause time agree in
every cell, and the primary mapping is the exact slice of the archive it claims
to be. So every value of the block can now be checked against the audio, which
is what line 111 asks for, and the step from silences to internal pauses is
checkable too and not only its result.

Measured on 1 December 2026 over the 2,500 recordings of the X4 training store,
which is 2,000 marked train and 500 marked validation. The official test
partition is a separate store and this pass does not touch it.

D1 is the FFmpeg energy criterion after peak normalization, at the levels the
protocol fixes: 35 dB below the peak as primary, 30 and 40 dB as sensitivities,
each with a minimum pause of 250 and 300 ms. P_ref is the variant the protocol
makes primary on the test partition, which uses D1 alone and takes its rates
from the canonical phones the corpus gives the reference text in
`resource/text-phone`, rather than from recognizer tokens, so the block carries
no exposure.

Nothing is fitted here. This produces the block and the figure below is what the
fits will rest on.

## Three fifths of the corpus has no internal pause at all

At the primary setting, **1,499 of the 2,500 recordings have no internal pause**,
which is 60.0 per cent. The mean count over the whole store is 0.6888 pauses per
recording.

| internal pauses | recordings | share |
|---|---|---|
| 0 | 1,499 | 60.0 % |
| 1 | 660 | 26.4 % |
| 2 | 193 | 7.7 % |
| 3 | 55 | 2.2 % |
| 4 | 39 | 1.6 % |
| 5 | 22 | 0.9 % |
| 6 | 13 | 0.5 % |
| 7 | 5 | 0.2 % |
| more than 7 | 14 | 0.6 % |

That is not a surprise and it is not a defect. The median recording of this
corpus is 3.55 s of read speech, and a sentence that short has nowhere to put a
250 ms internal silence. What matters is that it bounds the block before any fit
sees it.

## For those three fifths, four of the seven columns are constant

The block has seven columns, and the designer of it anticipated this case: there
is an explicit `p3_no_pause_indicator` beside the mean log pause duration,
because that mean is undefined with no pauses. What the measurement adds is how
often the indicator fires.

Across the 1,499 recordings with no internal pause:

| column | distinct values among the 1,499 |
|---|---|
| p1, pauses per total second | 1, constant |
| p2, pauses per phonation second | 1, constant |
| p3, mean log pause duration | 1, constant |
| p3 no-pause indicator | 1, constant |
| p4, phonation time ratio | 962 |
| p5, articulation rate | 1,451 |
| p6, mean length of run | 37 |

So for three fifths of this store the block is not six features of pausing, it
is three features of rate and duration, and one of those three takes 37 distinct
values because with no pause the run is the whole recording and its length is
driven by the phone count. A head fitted on this block is fitted on a feature
set whose effective width depends on the row.

Nothing here says the block cannot help. It says where its information is: in
the two fifths that have a pause, and in p4 and p5 everywhere.

## The level moves that share by 23 points

The share with no internal pause, at the 250 ms minimum:

| level | recordings with no internal pause | share |
|---|---|---|
| 30 dB below peak | 1,302 | 52.1 % |
| 35 dB below peak, primary | 1,499 | 60.0 % |
| 40 dB below peak | 1,891 | 75.6 % |

A quieter bar for what counts as silence finds fewer silences, so it leaves more
recordings with nothing to measure. The spread between the primary and the two
sensitivities is 8 points on one side and 16 on the other, which is a larger
range than most differences this project treats as results. The level was fixed
in the protocol before any measurement, so this is a sensitivity and not a
choice, but any reading of the block should carry it.

## The non-monotone count, which the runner explains rather than hides

The output reports that a looser level finds fewer pauses in 297 recordings and
a stricter one in 655, and it carries its own explanation in
`non_monotone_note`: "a looser level can lengthen a silence until it reaches an
edge of the recording, where it stops being internal and leaves the block, so
the pause count is not monotone in the level".

That is a consequence of the rule the protocol fixes, that only internal pauses
count, and not an artefact of the detector. A silence that grows until it
touches the start or the end of the recording stops being internal and leaves
the count.

## Deviation from the protocol, declared 7 December 2026

`PROTOCOL.md` lines 85 and 86 name the pinned CMUdict as the source of the
phone counts of p5 and p6. The runner counts the canonical phones of
`resource/text-phone`. Neither carries PhoneticXeus exposure, and no other
figure changes. The `rates_from` field of `pauses_d1.json.gz` named the pinned
dictionary and now names what the run read, which is the only field of that
record this correction touched.

## Detector D2 at the second minimum pause

The protocol fixes 250 ms as the primary minimum pause and says the analysis
repeats everything at 300 ms, with both reported. The D1 table above carries
both from the start, in its six settings. D2 did not: it was read at 250 ms
alone, and `pauses_d2_300ms.json.gz` and `pause_block_d2_300ms.npz` beside it
are the reading the protocol asked for.

| minimum pause | rows | with a confirmed pause | gaps found | gaps confirmed |
|---|---|---|---|---|
| 250 ms | 2,478 | 308 | 4,200 | 508 |
| 300 ms | 2,478 | 307 | 3,234 | 506 |

**The threshold moves what the detector finds and hardly moves what survives
confirmation against D1.** Raising it from 250 to 300 ms drops 966 of the 4,200
gaps found, which is 23.0 per cent of them, and 2 of the 508 confirmed ones.
One recording of the 2,478 loses its only confirmed pause.

That the confirmed count barely moves is a property of the confirmation rule
rather than of the threshold: a gap has to be at least half covered by a D1
silence to count, and a gap D1 also calls silence tends to be well over
300 ms. The gaps the threshold removes are the short ones D1 was not calling
silence anyway.
