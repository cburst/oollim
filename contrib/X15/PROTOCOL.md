# X15 protocol: phone-level and word-level scores

Recorded on 10 November 2026, before any phone or word score is computed. Base: `cburst/oollim` at `31318b5`, with E1 applied. Data: SpeechOcean762 with the X4 partitions and the PhoneticXeus logits saved by the X4 pass.

## Reference phones

- Phone and word labels attach to the canonical phones distributed with the corpus (`resource/text-phone`, and `ref-phones` in `scores-detail.json`). X15 therefore scores those canonical phones, mapped to the PhoneticXeus inventory with the release mapping, so every score has a label.
- Secondary analysis: words whose first CMUdict entry, without stress, equals the corpus canonical phones, scored with the CMUdict reference used by the application. The share of such words is reported.
- Canonical phones that the release mapping cannot place in the PhoneticXeus inventory are excluded and counted.

## Methods

- P0: GOP-SF with the variant fixed in X14 (substitution and deletion graph), one score per canonical phone. Word score: mean of its phone scores.
- P1: ridge on [GOP-SF, one-hot phone identity, GOP-SF × phone identity], fitted on the phone labels of the 2,000 training utterances, with the penalty chosen by speaker-grouped 5-fold cross-validation (folds by sha256 of the speaker ID). Word score: mean of its predicted phone scores.
- P2 (optional): the utterance-only setting of Vidal and Ferrer (arXiv 2605.23593), reimplemented from the paper, with phone-level inputs from PhoneticXeus (GOP-SF and phone identity) and utterance accuracy labels of the 2,000 training utterances as the only targets. Architecture and training settings follow the paper and are listed in the results before training. If the description is not sufficient to reimplement it, P2 is dropped by a dated amendment before any P2 number.

## Evaluation

- Metrics, as in GOPT: Pearson correlation and mean squared error between phone scores and phone labels, and Pearson correlation between word scores and word accuracy labels. For P0, whose scores are not on the label scale, Pearson and Spearman correlations only.
- Partitions: development (500 utterances) for checks, and the official test partition once. Speaker bootstrap intervals (2,000 draws, seed 42), resampling speakers with all their phones.
- Descriptive: the same correlations by phone class (stops P T K B D G, affricates CH JH, fricatives F V TH DH S Z SH ZH HH, nasals M N NG, liquids and glides L R W Y, vowels), with the number of phones per class.
- Local fluency and prosody: pause before and after each word and local speech rate from the X7 detector D1, reported per utterance without an agreement statistic.

## Exposure

Test rows are marked as potentially optimistic, following X4, because every method uses PhoneticXeus.

## Cost

Minutes to an hour of CPU on the saved logits for P0 and P1. P2 needs training, about one to a few hours of CPU. No GPU and no private data.

## Added at 21:12 on 6 December 2026: what the internal labels in this record refer to

This protocol was recorded on 10 November 2026 and is not rewritten. It names
three contributions by the labels this project uses internally, and a reader
of the published branch has no way to resolve them, so they are translated
here rather than edited above.

- **X4** is the contribution that fixed the evaluation, where test rows are
  marked as potentially optimistic because the recognizer's own development
  set contains transcriptions of the test partition. The same reasoning is
  what paragraph 26 above applies.
- **X14** is where the GOP-SF variant with the substitution and deletion graph
  is fixed. This module implements that variant rather than importing it.
- **X7** is the silence and pause detector. The descriptive outputs paragraph
  22 names are not in this contribution at all, which the card states.

Nothing above is changed by this note, and no figure depends on it.
