# X2. Lower-cost inference, and the attention runtime of release 0.5 read over a corpus

## What changes

Two questions over the training partition of SpeechOcean762.

**Whether the attention option release 0.5 already ships is equivalent over a
corpus.** The validation published with 0.4.1, whose runtime file 0.5 keeps
unchanged, says of itself that it establishes numerical preservation on its two
tested inputs and not corpus-wide statistical equivalence.

**How far the cost of local scoring can be reduced, and what each reduction
costs in agreement with human scores.** Eight options on the same recordings
and the same metrics. A0 is the research scoring path with E1, which runs eager attention, and A1
sets scaled dot-product attention at inference, at run time. A2 is one encoder
per construct, A3 int8 dynamic quantization of the linear layers, A4 an
intermediate encoder layer with the upper layers skipped, A5 fixed windows of
5, 10 or 20 s with exact aggregation, A6 a consumer GPU, and A7 compact
encoders. Options that change the features are paired with refitted heads. No
released head changes and no checksummed file is edited.

## Files

- Four readings with a note of their own, `results/sdpa-compare-2026-12-05/`,
  `results/equivalence-a1-2026-12-04/`, `results/csd-family-2026-12-06/` and
  `results/csd-resolution-2026-12-06/`, the memory records in
  `results/retake-2026-12-05/` and the ten test readings of A1 and the ten of
  A3 in `results/reference-fixed-2026-12-06/a1a3-test-equivalence/`.
- `PROTOCOL.md` and its fourteen amendments, which fix the target, the rule for
  equivalence and the aggregation of each arm before any measurement, with
  `SDPA-COMPARISON-PROTOCOL.md`, `RETAKE-PROTOCOL.md` and the two documents of
  `results/csd-family-2026-12-06/`, each the version committed before its own
  reading. In `RETAKE-PROTOCOL.md` that version names the other job that
  shared the machine, and the word is replaced in 10 places, which
  `check_card.py` counts against the document. Words of the same kind are
  replaced in amendments 12 and 13 in 4 places. No prediction changed.
- `AMENDMENT-8.md` and `AMENDMENT-13.md` are published without the two dated
  corrections of 5 December that say how a wrong path and a figure with no
  record were found. Both are in
  `contrib/X2/FIGURES-ONCE-DERIVED-IN-PROSE.md` on the branch `evidence/X2`.
  The path `results/A1A3-REDO-NOTE.md` that amendment 8 names is
  `results/a1a3-redo/A1A3-REDO-NOTE.md` there.
- `check_card.py` ties every figure of this file to its record and to the
  sentence that claims it, and sieves the file for a figure no record carries,
  and each note has a checker of its own. The code is `attention.py` for the
  run-time attention option of A1, `options.py` for the options and the
  measurement code they share, `extract_option.py` and `refit.py` for the
  corpus pass and the refit, `cost_run.py` for the cost of one option from 15
  to 120 s, and `machine.py` for whether the host is clean enough to measure
  on.

Recomputing a reading from the stores needs records this request does not
carry. Those, the logs, the superseded runs and the documents a note or an
amendment names are at the same path on the branch `evidence/X2`.

## Dependencies

Measured on `cburst/oollim` at `31318b5` with E1, whose memory baseline and
measurement code this module uses. `oollim_app/attention_runtime.py` is the
same file in 0.4.1, 0.5 and `4505abe`. The test predictions come from
`contrib/X4/results/predictions.npz` as `cburst/oollim` holds it at `4505abe`,
because the evaluator's own `code_sha256` changes between readings. No GPU, and
no private data for the `speechocean` family. The checkers need numpy and
scipy, and `attention.py --self-check` needs the release installed, since it
imports `pxeus`.

The machine the memory figures were read on: an Intel i5-10400F, 15.52 GiB of
memory, four threads, and an 11 GiB ceiling on the process with swap denied.

## How to verify

Run from the repository root. Each recomputes the figures it derives from the
records and refuses a divergence, and the checker of the equivalence note also
refuses any of its figures moved by one digit. All five take `--self-check`,
which plants a defect of its own kind and requires the refusal, and
`check_card.py` requires that flag of each command listed here.

```
python3 contrib/X2/check_card.py
python3 contrib/X2/results/sdpa-compare-2026-12-05/check_figures.py
python3 contrib/X2/results/equivalence-a1-2026-12-04/check_figures.py
python3 contrib/X2/results/csd-family-2026-12-06/check_figures.py
python3 contrib/X2/results/csd-resolution-2026-12-06/check_figures.py
```

## Results

**The released attention path and A1 produce the same features on every
recording of the training partition.** Over 2,500 recordings the difference is
exactly zero in all four blocks and all three constructs, the two stores being
identical byte for byte, and the control block `xlsr`, which neither path
touches, reads zero as it must. **Three of the four predictions registered
before the comparison was first read, on 4 December, failed**, all in the
direction of there being no difference to find.
`results/sdpa-compare-2026-12-05/`.

**A1 is equivalent to A0 in every one of the 81 cells of amendment 3.**
Fifteen cells over everybody and 66 by group, at level 0.9 and 2,000 speaker
resamples. A1 fails none, A2 fails 56 and A4 fails 47, so both of those are
rejected. On the test partition A1 is equivalent in all 81 cells in each of ten
readings, two head arms by five selection rules, read after the choice and
again after a bootstrap correction with no failure either time. With the result
above, this is a corpus validation of the default the release already uses, and
it proposes no change. `results/equivalence-a1-2026-12-04/` and
`results/reference-fixed-2026-12-06/a1a3-test-equivalence/`.

**Peak resident memory at 120 s of audio, two replicates each, on one host and
in one window.**

| option | peak, replicate 1 | peak, replicate 2 |
| --- | --- | --- |
| A0 | 8.228 GiB | 8.240 GiB |
| A1 | 5.805 GiB | 6.001 GiB |
| A3 | 8.996 GiB | 9.160 GiB |

A1 is the only one of the three inside the 8 GiB target of the protocol at
120 s, in both replicates: A1 is under the target by 2.0 and 2.2 GiB, A3 is
over it by 1.0 and 1.2 GiB, and A0 is over it by 0.23 and 0.24 GiB. **Three of
the seven predictions registered before this window failed and are reported as
failures**, the first because the protocol left the swap condition of one arm
unstated and a peak measured with swap permitted is a lower bound.
`results/retake-2026-12-05/`.

**The confirmatory age test of amendment 2 finds one clear effect.** It tests
the change in CSD, the age coefficient of the signed error at the same human
score, in three construct families of 13 cells on the test partition, with Holm
at alpha 0.1. A4, the layer cut, moves that coefficient in favour of the 18 and
over group in fluency from 0.094 to 0.178 points of the human score, a change
of 0.084 with a 90 per cent interval of 0.045 to 0.125 and p 0.001999, the
whole interval above the margin of 0.04 fixed in advance, so A4 is shown not
equivalent on this measure.

A5 with 5 s windows moves the same coefficient in prosody by 0.025 to 0.029
over the five rules of that family, and
Holm rejects three nearly identical selection rules of it at 2,000 resamples
and two in the check at 20,000 declared before that run, each less than two
Monte Carlo standard deviations from the threshold, so that rejection sits at
the limit of the resampling precision. **Three of the four predictions
registered before that check failed**, including the count of rejections it
would return. Accuracy rejects nothing and A1 moves no cell by more than 1e-7.
`results/csd-family-2026-12-06/` and `results/csd-resolution-2026-12-06/`.

*Dated note, 6 December 2026.* This test was read twice. The first reading
chose the reference age group inside each resample, which put zero inside every
interval. The bootstrap was corrected the same day and the figures above are
the corrected reading, which is on `evidence/X2` beside the first. Amendment 13
fixed the family of 13 after some of its members had been read in the first
form.

## Limits

One part of the released runtime is untouched by the corpus reading: its
relative-position branch never fires here, so nothing above says anything
about it. A2 and A4 have no cost figure, because `cost_run.py` wires three of
the eight installers. A5 has no window selected, A6 has not run and A7 has no
candidate list, and amendments 1 and 10 record why.

Each option is measured alone against A0, and no combination is measured. A1
alone meets the memory target and is equivalent. A2 and A4 fail equivalence,
and A3 fails it in all 10 test readings, 4 to 44 of the 81 cells, and reads
above A0 in both peak replicates, so none of the three is a candidate to
combine with A1. The one combination the protocol names, A1 with A6, waits
for A6.

No time figure is reported. Of the 46 paired
rates of the two hosts, 23 fall outside the 10 per cent band a prediction set,
22 faster on the machine named under Dependencies by 10.2 to 19.4 per cent.

Two replicates of one option differ by up to 0.20 GiB in this window, so a
margin that size is not a verdict and A0's position against the line is not one
either.

A5 is neither adopted nor rejected: amendment 1 left the choice of window to a
separate study that was not carried out.
