# X4. Evaluation on the official SpeechOcean762 test partition

## What changes

The module evaluates the released `speechocean` scoring heads, and fixed refits of them, once on the official SpeechOcean762 test partition (2,500 utterances, 125 speakers). It reports Pearson correlation, Spearman correlation and mean absolute error for sentence-level accuracy, fluency and prosody, with speaker bootstrap intervals. The protocol is recorded before any test number is computed, and the test partition informs no choice. No released file changes.

### Systems

- S1: the released `speechocean` heads for the five selection rules, as distributed.
- S2: the same block sets and penalties refitted on the full official training partition (2,500 utterances), with the release fitting code.
- S3: one ridge per block combination (XEUS, XLS-R, PhoneticXeus, phone diagnostics), with the penalty chosen on the 500 development utterances.
- S4: the repository's fusion network on the S1 block sets, five seeds.

### Reference coverage

Seventeen test references contain words outside the pinned CMUdict entries. The primary analysis keeps all 2,500 utterances and uses the incomplete-reference phone features that `phone_evidence` produces for them. A secondary analysis uses the 2,483 covered utterances, matching what the application accepts.

### Upstream exposure

The released PhoneticXeus training configuration lists a SpeechOcean762 development set whose transcripts come from a split named after the official test partition (see `contrib/E2/upstream-models.md`). For each construct, results of systems that use PhoneticXeus features are therefore reported next to the best system without PhoneticXeus features.

## Files

- `contrib/X4/prepare.py`: the manifest for the full train partition and for the
  official test partition. The train manifest is byte-identical to the one
  `reproduce.prepare speechocean` writes.
- `contrib/X4/extract.py`: resumable extraction. Calls the same
  `UnifiedScorer.extract`, accepts the test partition, records reference
  coverage per row, and saves the PhoneticXeus logits and the pooled mean and
  standard deviation of every encoder layer in the same pass.
- `contrib/X4/evaluate.py`: S1 to S4, the metrics, the speaker bootstrap
  intervals, the tables and the saved predictions.
- `contrib/X4/sample.py`: the fixed validation subset used before the full run.
- `contrib/X4/compare.py`: bitwise comparison of two feature caches, used to
  show that the cost options change no value.
- `contrib/X4/results/prefixed_reading.py`: the Results section. Derives the
  released block set and the comparison rule from the stored keys, refuses to
  run if its recomputation of the released intervals disagrees with
  `results/metrics.json` to the four decimals stated here, and writes
  `results/prefixed-reading.json`. With `--self-check`.
- `contrib/X4/results/check_card.py`: derives the figures of Results, the bound
  of Limits and the refit changes of the changelog from the records beside it
  and requires each where the card states it, the tables cell by cell. Its `--self-check` moves each derived figure in the passage its
  rule reads and requires the refusal.
- `contrib/X4/PROTOCOL.md`: recorded before evaluation, with the deviations and
  the clarifications appended later.
- `contrib/X4/results/`: `metrics.json`, `predictions.npz`, `tables.md`,
  `evaluate.log`, the gate assertions and the validation arms.
- Branch `evidence/X4`, at the same paths: the full figure checker
  `results/check_figures.py` and note C11 of the protocol.

## Limits

The original neural training configuration is not present in the repository:
`experiments/unified-neural-v1.json`, which `speech/scripts/train_unified.py`
reads, is absent. The protocol fixes the learning rate, the weight decay and
the epoch count, and this module fixes the batch size at 64 with the
`FusionNetwork` defaults. Those four values are the module's own, they are on
the list of questions for the author, and no S4 figure should be read as
reproducing the released neural comparison.

Every stored correlation recomputes from the saved predictions to within
5.1e-09, float32 against float64, so a figure holds to the four decimals it is
stated at. The intervals carry no correction for multiplicity across
constructs, arms or rules.

## Dependencies

E2 for the coverage rule. No GPU and no private data.

## How to verify

Rerun the scripts on the public corpus. Feature extraction uses the release
`UnifiedScorer.extract`, and the tables are rebuilt from the saved predictions
without extracting again.

**These three need no corpus and no GPU, only numpy:**

```
python3 contrib/X4/results/check_card.py
python3 contrib/X4/results/check_card.py --self-check
python3 contrib/X4/results/prefixed_reading.py --self-check
```

Three checks run on the corpus:

- the train manifest must have the sha256 the release manifest has,
- the pooled output of the last saved layer of each encoder must equal the
  release feature vector, on every utterance, not on a sample,
- `compare.py` must report the cache produced with `--verify-once --trim`
  bitwise identical to the cache produced without them.

## Results

In `contrib/X4/results/`. Every figure and every interval of the evaluation is
in `metrics.json`, the paired interval below is in `prefixed-reading.json`, the
tables are in `tables.md`, and `predictions.npz` holds the predictions so the
tables can be rebuilt without extracting again. Resamples 2000, seed 42.
Coverage: T-all 2500 utterances, T-cov 2483.

**The released heads as distributed**, which is S1 with the spearman rule on the
block set the release ships for each construct, Pearson on T-all with a speaker
bootstrap interval over 2,000 draws, seed 42:

| construct | released block set | Pearson on T-all | interval |
|---|---|---|---|
| accuracy | `xeus+phoneticxeus+ipa` | 0.7165 | [0.6541, 0.7625] |
| fluency | `xeus+xlsr` | 0.7882 | [0.7221, 0.8397] |
| prosody | `xeus+xlsr` | 0.7887 | [0.7317, 0.8348] |

**Among the released heads, only accuracy uses an exposed block.** The
released fluency and prosody heads both ship `xeus+xlsr`, which holds neither
PhoneticXeus nor the phone diagnostics, so for those two constructs there is
no exposure to remove from the released head and no comparison to make. That
is a statement about the released heads and not about the blocks in general:
in the T-all exposure table of `results/tables.md`, the arm
`xeus+xlsr+ipa` reads 0.7969 in fluency where the clean `xeus+xlsr` reads
0.7882, and 0.7933 in prosody where it reads 0.7887. Neither of those arms is
a released head.

On accuracy, the released set against the same set with the exposed blocks
removed, both under the one rule the store holds both arms for, which is
`S3|development-selected`:

| arm | Pearson on T-all |
|---|---|
| `xeus+phoneticxeus+ipa`, the released set | 0.7165 |
| `xeus`, the same set without the exposed blocks | 0.6835 |
| difference, paired | **+0.0330 [+0.0153, +0.0570]**, and no draw of 2,000 fell at or below zero |

The interval is paired: the same resampled speakers go to both arms in every
draw. Both arms use the same rule and the same penalty grid, and the pair is
fixed by what the release ships. The paired interval is not in the protocol. It
was computed on 6 December 2026 from the saved predictions, after the results of
11 November had been read, with the protocol's speaker bootstrap and seed, on
the pair its exposure table already reported.

## Changelog

Against the card in `main` and in the description of this request, where
Results was Pending:

- Results is filled in by `results/prefixed_reading.py` from
  `results/metrics.json` and `results/predictions.npz`.
- `fast_pearson` in `evaluate.py` flattens both inputs and refuses two
  lengths. The old and the new form return bitwise identical values on all 105
  prediction arrays of `predictions.npz`, so no figure moves.
- `results/check_card.py` is added. The version line at the top of the card is
  removed.
- The description gave the refit changes as +0.0029, -0.0014 and -0.0001. In
  the order accuracy, fluency, prosody they are -0.0001, +0.0029 and -0.0014.
- Note D3 of the protocol gives the hashing time as 16.24 s of a 27.09 s call.
  No committed record holds it, and it is withdrawn, together with the share of
  about 60 per cent that the docstring of `memoize_verification` in `extract.py`
  gives. The other cost figures of the protocol come from extraction logs that
  are not in the repository, and no figure of the evaluation depends on them.
  Note C11 on branch `evidence/X4` lists them.
- The labels and comments of `results/assertions.py` and its output
  `results/assertions-output.txt` are in English. The assertions were run again
  and every count is unchanged.
- `run.code_sha256` in `metrics.json` is the `evaluate.py` that produced the
  record. It differs from the one in `main` in four string literals of
  `write_tables`, and from this one also in `fast_pearson`.
