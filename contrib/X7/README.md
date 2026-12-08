# X7. Explicit pause features for fluency

Version: v1.5.

## What changes

The module adds a block of six pause and rate features computed from detected
silence, not from the CTC blank: internal silent pauses of at least 250 ms per
second of total time and per second of phonation time, mean log pause duration,
phonation time ratio, articulation rate and mean length of run. No released
head changes. Total time is the recording duration and phonation time is that
duration minus every silence, both fixed before any pause feature was computed,
and every output names the denominator it used.

Two detectors produce the block. D1 is FFmpeg `silencedetect` after peak
normalization, with the threshold recorded before fitting. D2 takes the gaps
between reference tokens in a CTC forced alignment of the PhoneticXeus logits
and confirms each against the D1 energy criterion.

Ridge heads with the release fitting code and block gain, on SpeechOcean762.
Fluency compares XEUS+XLS-R with and without the pause block, with and without
the 17 phone diagnostics, and the pause block alone. Every figure here is read
on the development partition, and the single use of the official test
partition is not spent.

The released PhoneticXeus training configuration lists a SpeechOcean762
development set whose transcripts come from a split named after the official
test partition (`contrib/E2/upstream-models.md`). So the primary block uses
the energy detector and the canonical phones of `resource/text-phone`, and any
variant using PhoneticXeus tokens, alignments or posteriors is secondary.

## Files

- `silence_pauses.py`: detector D1 and the primary pause block.
- `pause_features.py`: detector D2, from the saved logits, with no audio.
- `fit_arms.py`: the seven arms, both runs of the gain and the paired intervals.
- `pauses_in_speech.py`: the census of D1 pauses against the D2 speech interval.
- `restrict_to_speech.py`: the block rebuilt from the pauses inside that interval.
- `check_card.py`: derives the figures of this card from the records.
- `PROTOCOL.md` and `AMENDMENT-1.md` to `AMENDMENT-4.md`, each registered
  before the run it governs. Amendment 4 holds the seven predictions.
- `results/`: the records of every reading and four notes.
- On the branch `evidence/X7`, at the same paths: the full figure checker, the
  run logs, the peak memory records, a superseded D2 run and
  `results/TEST-READINGS-NOTE.md`.

## Dependencies

Measured on `cburst/oollim` at `31318b5`. X4, for the features and the saved
phone logits, and E2, for the coverage rule and the upstream exposure. Neither
is carried here. numpy and scipy, and torch and torchaudio for the two
detectors. No GPU and no private data.

## How to verify

```
python3 contrib/X7/check_card.py
python3 contrib/X7/check_card.py --self-check
python3 contrib/X7/silence_pauses.py --self-check
python3 contrib/X7/pause_features.py --self-check
python3 contrib/X7/fit_arms.py --self-check
python3 contrib/X7/restrict_to_speech.py --self-check
python3 contrib/X7/pauses_in_speech.py --self-check
```

Run from the repository root. `check_card.py` derives each figure of this card
from the records and requires it where the card states it, and its
`--self-check` moves each one and requires the refusal. The five self-checks
need no corpus. To reproduce the records, rerun the five programs on the X4
feature store and saved logits.

## Results

**The pause block does not help, and the base is the best arm in both
constructs.** Seven arms, every one fitted on the 1,979 covered training
utterances and read on the 499 covered development utterances, with speaker
bootstrap intervals at 2,000 draws and seed 42.

| arm | blocks | fluency | against F0 | prosody | against F0 |
|---|---|---|---|---|---|
| **F0** | xeus+xlsr | **0.8831** | base | **0.8879** | base |
| F1 | F0+P | 0.8769 | -0.0062 | 0.8812 | -0.0066 |
| F2 | F0+ipa | 0.8781 | -0.0049 | 0.8818 | -0.0061 |
| F3 | F0+ipa+P | 0.8748 | -0.0082 | 0.8780 | -0.0099 |
| F4 | xeus+P | 0.8745 | -0.0086 | 0.8722 | -0.0157 |
| F5 | P alone | 0.7303 | -0.1528 | 0.7187 | -0.1692 |
| F6 | ipa+P | 0.7620 | -0.1211 | 0.7462 | -0.1417 |

The best non-base arm is F2 at -0.0049, and F2 does not use the pause block.
The promotion rule asks for a gain of at least 0.01, and no arm comes near it,
so nothing is promoted. That is a reading and not a selection, and the report
carries `selects_nothing: true`.

**Where the harm comes from, which the sensitivity run of protocol line 49
settles.** The release per-block gain is the square root of 2048 over the block
width, so it is 1.000 for each encoder, 10.976 for the 17 phone diagnostics and
17.105 for the 7 pause columns. With the gain set to 1, adding either narrow
block to the two encoders costs nothing and gains nothing: over F1, F2 and F3
in both constructs the largest move from the base is 0.0005, where with the
release gain the same blocks cost between 0.0019 and 0.0099 and two of the
twelve cells exclude zero. So those arms are not harmed by the block's
information but by the gain. That does not extend to F4 and F5, where the
block is most of the design and stays below the base at either gain.

**What the pause block measures, and what restricting it does.** D1 calls a
silence internal when it neither begins nor ends the recording. Over the 2,478
recordings both detectors reach, 829 of the 1,715 internal pauses at the
primary setting are entirely outside the interval the D2 alignment places
tokens in, 84 straddle an edge and 802 are wholly inside. `AMENDMENT-4.md`
asked what the arms do when the block is restricted to those 802, and at the
300 ms minimum the protocol also fixes. Neither changes the outcome. The
restriction improves every arm that uses the block except F4, which falls by
0.0056 in fluency and 0.0003 in prosody, and F5 gains most at +0.0306, as the
census says to expect.

**Three of the seven statements that amendment registered failed.** P1, P5 and
P6 each say that no arm, or no arm with the pause block, reads above F0. Each
holds at the release gain and fails at a per-block gain of 1. Of the 16
readings the arms records hold, 8 have some arm above F0, all at that gain,
the largest margin being 0.000732, printed as 0.0007, inside its paired
interval and far below the +0.01 the rule asks for. The amendment did not say
which run each statement applied to, so these are recorded as failures. P2, P3
and P7 hold in both runs, and P4 is true by construction.
`results/restricted-2026-12-07/RESTRICTED-NOTE.md` reports all seven.

## Limits

The intervals are wide, as 25 development speakers give: F0 fluency is 0.8831
[0.7633, 0.9203] and F1 0.8769 [0.7516, 0.9162]. The paired interval of their
difference, [-0.0158, -0.0005], excludes zero, but the promotion rule is about
point estimates. Restricted, F1's paired interval stops excluding zero in both
constructs, and at the 300 ms minimum in fluency.

`PROTOCOL.md` names the pinned CMUdict as the source of the phone counts of p5
and p6. The block counts the canonical phones of `resource/text-phone`, a
deviation `results/PAUSES-D1-NOTE.md` declares.
