# X7 protocol, thresholds and arms recorded before any fitting

Date recorded: 10 November 2026.
Base commit: `31318b5833c2d7b6ab2b86a4ad4a1b1b4e1dbd5c` of `cburst/oollim`.

Erratum, 11 November 2026, recorded before any measurement of this module: the full base commit is `31318b5fb91e50b69dc4283f7ac506b58cbaa890`, the upstream `main`. The 40-character value above was written in error and resolves to no object. The base was always the upstream `main` at `31318b5`, which is the merge base of this branch.

This protocol is fixed before any head of this module has been fitted and
before any pause feature has been computed. Every threshold
and every arm below is fixed as of the date above.

## Feature block P, six features

Only internal pauses count. Leading and trailing silence is excluded.

- p1. Pauses per second of total time.
- p2. Pauses per second of phonation time.
- p3. Mean of the logarithm of pause duration, together with an indicator for
  the no-pause case.
- p4. Phonation time ratio.
- p5. Articulation rate, defined as greedy PhoneticXeus tokens divided by
  phonation time. It does not depend on the reference.
- p6. Mean length of run, defined as tokens divided by pauses plus one.

## Thresholds, fixed here

Minimum pause duration. The primary threshold is 250 ms. A sensitivity
analysis repeats everything at 300 ms. Both are reported.

Silence level for detector D1. The primary threshold is 35 dB below the peak,
applied after peak normalization. Sensitivity analyses repeat the detection at
30 dB and at 40 dB below the peak. These three values are fixed now and are
not tuned on any split. The repository records no silence threshold, so the
value is chosen here rather than inherited, and the choice is made before any
head is fitted.

## Detectors

D1. FFmpeg `silencedetect`, using the binary that `imageio-ffmpeg` provides,
after peak normalization, at the levels above.

D2. Gaps between the reference tokens of a CTC forced alignment, computed with
`torchaudio.functional.forced_align` over the PhoneticXeus logits saved by
module X4, and confirmed by the energy criterion of D1.

## Fluency arms

Ridge heads with the release `weighted_fit`, a per-block gain of the square
root of 2048 divided by the block width, and a sensitivity run with the gain
set to 1.

- F0. XEUS plus XLS-R.
- F1. F0 plus P.
- F2. F0 plus IPA.
- F3. F0 plus IPA plus P.
- F4. XEUS plus P.
- F5. P alone.
- F6. IPA plus P.

Prosody is secondary and uses the same arms.

## X7b, accuracy

A0 is XEUS plus PhoneticXeus plus IPA.

A1 replaces, inside the IPA block, the three quantities `entropy_mean`,
`entropy_std` and `max_probability_mean` with the same measures computed in two
restricted ways, reported separately:

- over frames where the blank is not the argmax
- over the speech frames of detector D1

## Amendment of 10 November 2026, two pause variants

Recorded before any head is fitted. The released PhoneticXeus configuration
lists a SpeechOcean762 development set whose transcripts come from a split
named after the official test partition. Any rate computed from PhoneticXeus
output therefore carries that exposure, so the block is split into two
variants.

P_ref, primary on the test partition:

- detector D1 only, which is the FFmpeg energy criterion and uses no
  PhoneticXeus output
- rates p5 and p6 computed from the number of reference phones in the pinned
  CMUdict, not from PhoneticXeus tokens
- for utterances without coverage, 17 in the test partition and 22 in the
  training partition, the T-all and T-cov rule of module X4 applies

P_px, secondary:

- rates computed from PhoneticXeus tokens, with detector D2
- marked as potentially optimistic on the test partition

X7b depends on PhoneticXeus by definition. On the test partition it carries the
same mark. Its clean comparison is on the development utterances, which come
from the official training partition.

Arm F4, XEUS plus P_ref, uses no PhoneticXeus output and serves as the
control.

## Evaluation

Selection uses the 500 development utterances of SpeechOcean762 under the
project promotion rule, which requires a gain of at least 0.01 and allows no
corpus to lose more than 0.02. After selection, the official test partition is
used exactly once, through the pipeline and the coverage rule of module X4,
and carries the same PhoneticXeus upstream exposure caveat recorded there.
Intervals are speaker bootstrap intervals.

The pause features of every utterance are saved together with the raw detector
output, so each value can be checked against the audio.

## Expected cost

Minutes of CPU time, once the extraction of module X4 has produced the
features and the saved logits.

## Deviations

Any departure from this protocol is to be recorded in this file, in a later
commit, with the reason and the date.
