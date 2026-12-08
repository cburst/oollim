# Detector D2, and the confirmation discards 87.9 per cent of what it finds

Measured on 6 December 2026 over the same 2,500 recordings of the X4 training
store, from the PhoneticXeus logits that pass saved. No audio and no new
extraction: D2 takes the gaps between reference tokens in a CTC forced
alignment, with the frame grid of the extraction itself, 0.02 s per frame from
the stride and the sample rate the store records.

The card defines D2 as those gaps "confirmed by the D1 energy criterion", so the
confirmation is part of the detector and not an option on it. It ran with the
primary mapping of D1, and the output records `confirmed_against_d1: true`.

Nothing is fitted here.

## What the confirmation does, which is most of the work

| quantity | value |
|---|---|
| gaps the alignment found | 4,200 |
| of those, confirmed silent by the energy criterion | 508, which is 12.1 per cent |
| discarded as not silent | 3,692, which is 87.9 per cent |

**Seven eighths of what the alignment calls a gap is not silence.** A gap
between two reference tokens in a forced alignment is slack in the alignment
more often than it is a pause, and without the confirmation this detector
would report 4,200 pauses where 508 are acoustically silent.

That is the strongest thing this measurement says, and it is a statement about
why the protocol asks for the confirmation rather than about which detector is
better. A reading of D2 without it would be a reading of the aligner's
uncertainty.

## The two detectors disagree, and not by a little

On the 2,478 recordings both could measure, at the primary setting:

| quantity | D1, energy | D2, confirmed |
|---|---|---|
| internal pauses found | 1,715 | 508 |
| total pause time | 777.3 s | 478.7 s |
| recordings with no pause | 1,483, 59.8 per cent | 2,170, 87.6 per cent |

So after confirmation D2 finds 0.30 times what D1 finds, and before
confirmation it would have found 2.45 times. The two bracket D1 from both sides
depending on whether the confirmation is applied, which is another way of saying
the confirmation is the detector.

They agree on whether a recording has any pause at all in 72.3 per cent of
the 2,478, and on the exact count in 65.3 per cent. A block built from D1 and a
block built from D2 are therefore different features of the same recordings, not
two estimates of one feature, and any arm that uses P should say which detector
produced it.

**The counts behind those shares, and the setting they belong to.** Over the
2,478 rows the D2 report holds, joined to the D1 report on `recording_id`, D1
finds a pause in 995 recordings and D2, which confirms each gap against it,
finds one in 308. The two agree on whether there is any pause in 1,791 and on
the exact count in 1,619. As shares to two decimals those four counts are
40.15, 12.43, 72.28 and 65.33 per cent, and the counts are the figures: a
share rounded to a tenth of a per cent over 2,478 rows does not give the count
back. All four are at the primary setting of 35 dB below the peak with a
minimum of 250 ms. At 35 dB and 300 ms the same join gives 31.4, 79.2 and
73.7, nine points away in the first, so a reader given the shares without the
setting cannot reproduce them.

## Twenty-two recordings have no D2 block

**No alignment was attempted on those 22.** They are the 22 rows X4 marked
`ctc_alignable: false` in the manifest of the store, because their reference
text holds a word outside the pinned dictionary, and the runner reads that
marker and skips. The manifest carries the reason per row, as
`reference_complete: false` with the unknown word named, for instance `balt`,
`liya` and `dora's`.

Three artefacts agree on the same 22 rows, which is why this is a fact about
coverage and not about an aligner: the manifest of the store marked them when
the store was built, and both detectors of this module flag them in their own
output, D1 in `without_coverage` and D2 in `not_alignable`.

**What each detector does with them, which is the part that matters.** D2 emits
nothing. D1 emits a block, and it also records the 22 in `without_coverage`, but
its rate columns for those rows rest on an incomplete phone count: the unknown
word contributes no phones, so the reference lengths are 16, 15, 14 and 9 phones
for the four rows above, which is short of what the speaker said. So p5 and p6
are computed there against a denominator known to be too small.

That still leaves a second reason to prefer P_ref on the test partition,
beyond the exposure reason the protocol gives, and it is a narrow one. D1
produces a block for every row where D2
produces none, and D1's block for those 22 is the incomplete-reference treatment
rather than a clean figure. The coverage rule of X4, which the evaluation
section of this protocol defers to by name, is what governs how they are
reported, and `TEST-READINGS-NOTE.md`, on the branch `evidence/X7`, holds
that reading.

## What this does not say

No figure here is from the development utterances or from the official test
partition, and nothing is fitted. Which detector serves an arm better is a
question for the fits, and the selection among F0 to F6 happens on the
development utterances under the promotion rule, not here.

The 87.9 per cent discarded is not a defect of the aligner. A forced alignment
places tokens and the time between two placements is not claimed to be silence
by anything in the alignment. The confirmation exists because of that, and the
figure measures how large the difference is on this corpus rather than revealing
a surprise.

**Read no cost into the two detectors.** D2 is the cheaper detector, and the
reason is in what the two do and not in a figure: this one reads saved logits
where D1 spawns a decoder per recording over the waveform. This note gives no
ratio between them, and no duration of either run is a cost of its detector.

The runner takes `--self-check`, which states seven properties of its pure
functions and shows each one able to fail, with no corpus and no logits: that
gaps are between spans and never at the edges, the overlap rule of the
confirmation, and the two phonation definitions among them.
