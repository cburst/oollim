# X15 on the 499 development utterances read, 4 December 2026

The scores of the official training split were computed first, 2,500 utterances
and 46,694 canonical phones, and then P1 was fitted on the phones of the 1979
training utterances the scoring pass could score, of the 2000 the fit
split holds, and both methods were read on the 499 development utterances it
could score, of the 500 that split holds. The scoring pass could not
score 22 recordings of the file, 21 of them in a speaker of the fit and
1 in a speaker of the development split, and every count in this note is
of what was read. The test partition is not read here and is read once, which the
protocol fixes.

## The reading

The check set holds 9,925 labelled phones of which 9,261 carry a score, 25
speakers and 3,220 labelled words. The 664 that carry a label and no score are
the diphthongs: a phone that occupies two token positions is not scored by
freeing one position, and they are counted rather than dropped quietly. Intervals
are 95 per cent over 2,000 speaker resamples at seed 42, speakers drawn with all
of their phones.

| method | phone level | interval | mean squared error | word level | interval |
|---|---|---|---|---|---|
| P0, the goodness value as it comes | 0.3129 | 0.2022 to 0.3822 | not on the label scale | 0.2852 | 0.1581 to 0.3677 |
| P1, the ridge | 0.4015 | 0.3176 to 0.4465 | 0.2163, 0.1001 to 0.3514 | 0.3814 | 0.2598 to 0.4435 |

**The ridge is ahead of the raw goodness value at both levels, by a paired
difference that excludes zero, and the marginal intervals overlap.** P1 gains
0.0885 of correlation at the phone level and 0.0962 at the word level. Those
differences are read on the same resampled speakers in every draw: the paired
interval is [+0.0521, +0.1223] at the phone level and [+0.0570, +0.1253] at
the word level, with no draw of 2,000 at or below zero.

The marginal intervals do overlap, the interval of P0 reaching 0.3822 and that
of P1 starting at 0.3176, and that overlap says nothing about the difference:
overlapping marginals and a paired difference are two quantities, and with 25
speakers the marginals are wide while the difference is not. What the reading supports is the ordering and its size. Whether the gain
is of the size the fit predicts is not measured anywhere in this module.

The penalty chosen inside the fit set is 0.001, the smallest offered, and the
out-of-fold mean squared error of the fit set rises monotonically with the
penalty from 0.1276 to 0.1471 across the six values. A choice that lands on the
end of the grid is worth saying out loud. The grid is NOT in PROTOCOL.md: it
is fixed in ALPHAS of the program, before any of this ran and not chosen
afterwards, which is what matters here, but the protocol does not state it, and what the reading says is that this design is not
over-parameterized at 108 columns on 34,258 phones.

The fit set reads 0.3712 about itself out of fold by speaker, at a mean squared
error of 0.1276. The check set reads a higher correlation, 0.4015, and a higher
squared error, 0.2163. Both can happen at once, because the correlation is
invariant to the scale of the labels of a group and the squared error is not, and
the 25 development speakers are not the 100 of the fit.

## By phone class, descriptive

| class | phones | P0 | P1 |
|---|---|---|---|
| nasals | 1,089 | +0.6508 | +0.6554 |
| liquids and glides | 1,068 | +0.4638 | +0.4942 |
| fricatives | 1,756 | +0.4431 | +0.4812 |
| vowels | 3,308 | +0.2148 | +0.2895 |
| stops | 1,968 | +0.2350 | +0.2223 |
| affricates | 72 | +0.2382 | +0.2297 |

Nasals read highest and stops and vowels lowest, and the ridge gains most on
the vowels. The 72 affricates are too
few for the difference between the two columns to mean anything.

## What is not claimed

- **This is not a comparison with the published systems.** The card's reference
  points, taken from their own tables and from different training settings, are
  0.612 at the phone level and 0.533 at the word level for GOPT, a transformer
  over per-phone features, and 0.739 at the phone level for HMamba. P1 is a ridge
  on one goodness value, the phone identity and their interaction, read on a
  check set of 25 speakers, and those are not the same quantity read on the same
  rows. What the protocol asks is what the goodness value alone carries, and the
  answer on the check set is P0, 0.3129 at the phone level and 0.2852 at the
  word level. The 0.4015 and the 0.3814 are P1, the ridge fitted on phone
  labels.
- **No conclusion about the test partition follows from this reading.** When
  this note was written the test reading had not been taken. It was taken on
  4 December 2026 and is reported in `../test-2026-12-04/TEST-NOTE.md`. What
  stands is that nothing in THIS reading says anything about that partition.
- The local fluency and prosody figures the protocol lists, pause before and
  after each word and local speech rate from a silence detector, are not in this
  reading.

## Where each part is

- The reading: `segment_evaluation.json`
- The log of the reading, with the self-check first:
  `x15-development-2026-12-07.log`, from the evaluation re-run over the saved
  scores of 4 December. Every figure it prints is the record's, and the log of
  that evaluation as it ran on 4 December, `x15-development.log`, is not on
  this branch: it is on the branch `evidence/X15`, at the same path.
- The log of the scoring pass: `scores-train-split.log`
- The per-phone scores are a product and are not committed. 15,796,186 bytes,
  sha256 `f03dd5e5e7b914b7b3454c43a4389e3ec9ccb7150507f500108f9ef0dd52f791`,
  reproducible by `segment_scores.py` over the training feature store this
  module reads, named in the record as its splits manifest. No duration of
  that pass is reported here.
