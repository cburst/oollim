# X15. Phone-level and word-level scores

## What changes

The release gives one score per recording and construct. The module adds an
optional score for each reference phone and each word and evaluates it against
the labels of SpeechOcean762: a phone accuracy label from 0 to 2 and a word
accuracy label from 0 to 10, averaged over five raters (Zhang, Zhang, Wang et
al., Interspeech 2021, doi:10.21437/Interspeech.2021-1259). The global scores
do not change.

- P0, without training: GOP-SF on the PhoneticXeus posteriors with the
  substitution and deletion graph. A word score is the mean of its phone scores.
- P1, supervised: a ridge on the GOP-SF score, the phone identity and their
  products, 108 columns, fitted on the phone labels of the training split with
  the penalty chosen by speaker-grouped five-fold cross-validation.

Quoted as recorded. X14 is resolved in the note at the end of `PROTOCOL.md`.

Clarification recorded on 11 November 2026, before any phone or word score is computed. Two points, both about what the protocol leaves open.

The GOP-SF formula of X14 carries no index on the substitution and deletion graph, while the method gives one score per canonical phone. Fixed here: the graph frees one position at a time, so for phone i it keeps every other canonical phone and lets position i be any phone of the inventory or be deleted. With every position free at once the difference would be a single number for the whole utterance, which is not a per-phone score. The implementation writes that graph as a sum over disjoint sequence families, one per candidate phone plus the one with the phone deleted, so the only likelihood it computes is the standard CTC one, which is checked against `torch.nn.functional.ctc_loss` on every run.

Method P2, the utterance-only setting of Vidal and Ferrer, is optional in the protocol and needs training. It is not implemented, and the module reports nothing for it.

This clarifies the wording and changes no method.

## Files

- `contrib/X15/ctc_graphs.py`: the CTC likelihoods GOP-SF needs.
- `contrib/X15/segment_scores.py`: phone and word scores from the saved logits.
- `contrib/X15/evaluate_segments.py`: P1, the metrics, the speaker bootstrap
  and the paired difference.
- `contrib/X15/PROTOCOL.md`: the protocol recorded on 10 November 2026.
- `contrib/X15/results/development-2026-12-04/` and `results/test-2026-12-04/`:
  each reading as a record, a note and the logs of the run.
- `results/development-2026-12-04/count_two_token.py` and
  `two-token-phones.json`: the diphthong count of the training partition.
- `contrib/X15/results/check_card.py`: derives each figure of Results and
  Limits from the records and the logs and requires it where the card says it.
- On the branch `evidence/X15`, at the same paths: the full figure checkers of
  the two notes, the complete run logs, the first development log and the
  dated corrections of the two notes, where `WITHHELD.md` lists them.

## Dependencies

numpy and torch, and `speech/pronunciation/phone_features.py` of the release
in the same checkout. The feature store written by `contrib/X4/extract.py` is
read only to recompute the scores. No GPU and no private data.

## How to verify

From the repository root, with no data:

```
python3 contrib/X15/segment_scores.py --self-check-only
python3 contrib/X15/evaluate_segments.py --self-check
python3 contrib/X15/ctc_graphs.py --self-check
python3 contrib/X15/results/check_card.py
```

`evaluate_segments.py` states 11 properties and checks each on planted data,
among them the refusal of a fit set and an evaluation set that share a
recording or a speaker. `ctc_graphs.py` prints the residuals of the forward
algorithm against exhaustive enumeration 1.78e-15, and against
`torch.nn.functional.ctc_loss` on repeated tokens 1.42e-14, and against it
over 12 sequences 5.68e-14.

The per-utterance scores files are not committed. `TEST-NOTE.md` gives the
command that compares a recomputed one by its digest without the wall-clock
`seconds` field, the digest c9c5f7fe843f4e8a for the test partition. The
scoring pass took 9,063 s over the training partition and 8,210 s over the
test partition, wall-clock figures from the logs and not a cost measurement.

## Results

**The 499 development utterances the scoring pass could score, of the 500
that split holds.** P1 is fitted on the phones of the 1,979 training utterances
the pass could score, of the 2,000 the fit split holds. Intervals are 95 per
cent over 2,000 speaker resamples at seed 42.

| method | phone level | interval | mean squared error | word level |
|---|---|---|---|---|
| P0, the goodness value as it comes | 0.3129 | 0.2022 to 0.3822 | not on the label scale | 0.2852 |
| P1, the ridge | 0.4015 | 0.3176 to 0.4465 | 0.2163 | 0.3814 |

P1 gains 0.0885 at the phone level and 0.0962 at the word level, read on the
same resampled speakers in every draw: the paired interval is [+0.0521,
+0.1223] at the phone level and [+0.0570, +0.1253] at the word level, with no
draw of 2,000 at or below zero. The marginal intervals overlap.

**The official test partition**, over the 2,483 utterances of 2,500 the pass
could score. The scoring pass ran once, on 4 December 2026. The evaluation
over its saved scores ran again on 5 and 6 December 2026 to add fields to the
record, the paired difference among them, and no earlier figure moved. The log
is of the run at 20:49 on 6 December.

| method | phone level | interval | word level | interval |
|---|---|---|---|---|
| P0, the goodness value as it comes | 0.2572 | 0.2130 to 0.2994 | 0.2541 | 0.2026 to 0.3008 |
| P1, the ridge | **0.3711** | **0.3274 to 0.4071** | 0.3458 | 0.2808 to 0.4018 |

P1 gains 0.1140 at the phone level, the paired interval is [+0.1006, +0.1258]
with no draw of 2,000 at or below zero, and the marginal intervals leave a gap
of 0.0280. At the word level the gain is 0.0917 with a paired interval of
[+0.0712, +0.1096]. Both methods read lower than on the development partition,
P0 by 0.0558 and P1 by 0.0303, and this module does not measure why.

The fit set and this partition differ by 0.0001 at the phone level: read out of
fold by speaker on the 34,258 phones it was fitted on, P1 gives 0.3712 against
0.3711 here. No interval was computed on that difference.

By phone class, descriptive, P1 reaches +0.5935 on nasals and +0.1921 on
stops, and the vowels, at +0.2408, are 15,690 of the 43,885 phones read. The
affricates row, +0.0576 over 357 phones of two distinct types, is thin.

## Limits

- The diphthongs carry no score. In the training partition that is 3,175 of
  46,694 canonical phones, 6.8 per cent, as AY 1,231, EY 800, OW 771, AW 337
  and OY 36, and in the test partition 3,167 of 47,053 labelled phones.
- The excluded phones are rated lower than the ones read, a mean label of
  1.8232 against 1.8786, with 3.41 per cent at the bottom label against 1.88
  per cent, so 0.3711 is a figure over the 93.3 per cent that remain. One `ER2`
  row is outside the fit vocabulary.
- The scoring pass could not score every recording: 17 of the test partition
  and 22 of the training partition, 21 in a speaker of the fit split and 1 in
  a speaker of the development split.
- Every method uses PhoneticXeus, whose released training configuration lists
  a development set whose transcripts come from a split named after the
  official test partition (`contrib/E2/upstream-models.md`). The test rows are
  marked as potentially optimistic in the record.
- GOPT reports 0.612 at the phone level and 0.533 at the word level and HMamba
  0.739, from their own tables and other training settings. They are not read
  on these rows. GOP-SF is implemented from the equations of the paper and is
  not validated against the authors' code.
- Not implemented: P2, the CMUdict secondary analysis, the local fluency and
  prosody outputs, the application option and the Spearman correlation.
