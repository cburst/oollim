# X20. Whose judgments the heads learn

## What changes

Nothing in the released pipeline changes. The targets average five raters,
and this module asks how much of a head's behaviour belongs to the raters it
learned.

SpeechOcean762 gives five scores per utterance and construct in
`resource/scores-detail.json`. That a column of it holds one rater throughout
is an inference, stated here and not tested. One head per rater column and
construct, plus two reference heads, one on the mean of the five columns and
one on their median, which is the released target: **21 fits**, each a release
ridge refitted on the saved features of the **2,000 training utterances** with
the penalty from **5** inner folds and scored on the **2,500 utterances** of
the reserved partition, which gives **147 rows**. The J-AESOP part of the
protocol, which needs the data owner's `Rating6_01.csv` (Zenodo,
doi:10.5281/zenodo.10907820, CC BY 4.0), is not implemented here.

## Files

- `contrib/X20/analyse_raters.py`: the analysis, with `--self-check`.
- `contrib/X20/PROTOCOL.md`: the protocol, recorded on 10 November 2026. The
  last section of `results/RATERS-NOTE.md` lists where this reading departs
  from it.
- `contrib/X20/results/raters.json`: the 21 fits and the 147 rows, with the
  correlations, the errors and the age gaps quoted from them.
- `contrib/X20/results/rater_age.py` and `rater-age.json`: the age difference
  of each rater column and of each released head, with `--self-check`.
- `contrib/X20/results/own_column.py` and `own-column.json`: the own-column
  preference with the row and column effects removed, with `--self-check`.
- `contrib/X20/results/check_card.py`: the figures of Results derived from
  the three records, each required where this card states it.
- `contrib/X20/results/RATERS-NOTE.md`: the long form.
- The run logs and the full figure checker: branch `evidence/X20`, at the same
  paths, where `WITHHELD.md` lists them.

## Dependencies

X4's saved features and its two partitions, which separate speakers. numpy and
scipy, and the `reproduce/` package of the release in the same checkout.

## How to verify

```
python3 contrib/X20/analyse_raters.py --self-check
python3 contrib/X20/results/rater_age.py --self-check
python3 contrib/X20/results/own_column.py --self-check
python3 contrib/X20/results/check_card.py --self-check
python3 contrib/X20/results/check_card.py
```

To regenerate the records themselves, with `<corpus>` the directory holding
`resource/` and `test/`:

```
python3 contrib/X20/analyse_raters.py --train-features <train store> \
    --test-features <test store> --corpus <corpus> --output contrib/X20/results
python3 contrib/X20/results/rater_age.py --corpus <corpus>
python3 contrib/X20/results/own_column.py
```

The two stores are X4's saved features of the training and the reserved
partition. The first command without `--test-features` and with another
`--output` writes the run kept here as `raters-train-only.json`.

Every rater target is rebuilt from the public files and every head is a
release ridge refitted on the saved features. `check_card.py` requires each
figure where the card states it and the 21 fits of the two records to agree
field by field.

## Results

**Measured on 4 December 2026**, with the rater side and the own-column
residual added on 6 December. No fitting choice was made on the reserved
partition. An earlier run of the same code had already written
reserved-partition rows, so this is not a first look at it, and nothing about
the design was decided from what it showed. The own-column residual was adopted
on 6 December, after the count of heads preferring their own column had been
read on that partition, and it has no setting to tune.

**A head does better on the column it learned than the easy columns explain.**
**7 of 15** heads score highest on their own column, but that count has no
clean baseline, because the five columns are not equally easy to predict: in
prosody every head that misses prefers column 2, and in accuracy the three
that miss prefer columns 0 and 3. Removing the row effect and the column
effect from each construct's five by five Spearman matrix leaves the
own-column residual **positive in 15 of 15 cells, mean +0.0374**, highest
+0.0728 and lowest +0.0145. That is the statistic to read in place of the
count, and it is a point estimate.

**The released head's age difference on accuracy is -0.2905, interval
[-0.4978, -0.0641].** The measure is the mean signed error of speakers under
18 minus the same for speakers 18 and over, over 2,000 speaker bootstrap draws
at seed 42 on the 125 speakers of the reserved partition, 64 of them under 18.
The head on the median of the five columns is the released target, so it is
the headline. Here the released head means that refit, with the release code
and block set, and not the distributed checkpoint.

**That gap is a shortfall and not a direction.** The signed error is
prediction minus score, so its age difference is the head's own difference
minus the rater's. On accuracy the humans score the younger speakers **+0.4525
higher [+0.0020, +0.8833]** and the released head **+0.1620** higher, so the
head leans the same way as the humans and by less, and the gap of -0.2905 is
that shortfall. A negative gap does not mean the head scores younger speakers
below older ones.

**The heads reproduce part of their rater's age difference, not all of it.**
Each rater column's own age difference, with no model in it, is the mean score
it gives speakers under 18 minus the mean it gives the rest, on the same rows
and the same bootstrap scheme. On accuracy, columns 0, 1 and 2 give the
younger speakers higher scores than the rest by +0.7122, +0.7241 and +0.6822,
each excluding zero, while column 3 scores them lower by -0.2110
[-0.6714, +0.2242], which includes zero. Each head's own age difference has
the same sign as its rater in **15 of 15 cells, Pearson +0.9452, slope
+0.4430**, reproducing from 0.13 to 0.89 of it with a median 0.45.

## Limits

- No interval is given for the own-column residual, the -0.9643, the +0.9452,
  the +0.4430 or any head's own age difference. The fifteen cells are not
  independent, the three constructs being the same speakers and utterances,
  and `raters.json`
  carries no per-utterance predictions, so the head side cannot be resampled
  with the rater side without refitting.
- Pairing the rater's difference against the head's gap gives Pearson -0.9643
  with a slope of -0.5570 and opposite signs in 15 of 15 cells, which is
  largely definitional: the gap is the head's own difference minus the
  rater's, so a head with no age difference of its own would give exactly
  -1.0000 there.
- The signed error is unconditional: it is not adjusted for the human score,
  so a group whose scores sit away from the mean will show a gap from
  regression alone. The conditional standardised difference that controls for
  it is not computed here, and nothing here is a fairness verdict.
- The protocol asks for test rows of heads that use PhoneticXeus to be
  marked as potentially optimistic, and `raters.json` carries no such mark per
  row. By construct: **only the accuracy heads use PhoneticXeus**, on
  `xeus+phoneticxeus+ipa`, and the fluency and prosody heads use none of it,
  on `xeus+xlsr`.
- The J-AESOP part of the protocol is not implemented here.
