## The official test partition, scored once on 4 December 2026

The protocol reads this partition once. The scoring pass ran once, on 4 December 2026, and has not been repeated. The evaluation over its saved scores ran again on 5 and 6 December 2026 to add fields the record did not carry, the paired difference among them, and no earlier figure moved. The log of the reading here is of the run at 20:49 on 6 December 2026. The scoring pass
took 8,210 s over the 2,500 utterances of the partition, 3.284 s each, and
scored 2,483 of them: the pass could not score 17 at all. Both time figures
are read from `scores-test-partition.log`, which is the only source of them:
the per-utterance scores file is not committed and the record holds no
duration. Both are wall-clock figures and not a cost measurement.
The evaluation then ran on the saved scores. P1 is fitted on the phones of the 1,979
training utterances the scoring pass could score, of the 2,000 the fit split
holds, with one penalty chosen by speaker-grouped folds inside that set, and both
methods are read here. Intervals are 95 per cent over 2,000 speaker resamples at
seed 42, resampling whole speakers.

### The reading

| method | level | correlation | 95 per cent interval | n |
|---|---|---|---|---|
| P0, the goodness value as it comes | phone | 0.2572 | 0.2130 to 0.2994 | 43,885 |
| P0 | word | 0.2541 | 0.2026 to 0.3008 | 15,416 |
| **P1, the ridge** | **phone** | **0.3711** | **0.3274 to 0.4071** | 43,885 |
| P1 | word | 0.3458 | 0.2808 to 0.4018 | 15,416 |

P1's mean squared error at the phone level is 0.1120. The penalty chosen inside
the fit set was 0.001 over five folds, and the fit used 34,258 phones of
100 speakers.

### The ridge is ahead, by a paired difference that excludes zero at both levels

P1 gains 0.1140 at the phone level and 0.0917 at the word level. Both
differences are measured on the same resampled speakers in every draw: the
paired interval is [+0.1006, +0.1258] at the phone level and [+0.0712,
+0.1096] at the word level, and no draw of 2,000 fell at or below zero.

The MARGINAL intervals separate at the phone level only, where P0 reaches
0.2994 and P1 starts at 0.3274, a gap of 0.0280. At the word level they still
overlap, 0.2026 to 0.3008 against 0.2808 to 0.4018. So the separation of the
marginals is a phone-level property and the paired difference is what holds at
both.

**The development reading supports the same ordering.** There P0 was 0.3129
with an interval to 0.3822 and P1 was 0.4015 with an interval from 0.3176, so
the marginals overlap on that partition. The paired difference there is
+0.0885 [+0.0521, +0.1223], which excludes zero as well. What 125 speakers bought is
narrower marginal intervals, not the ordering.

### Both methods read lower here than on the development set

| method | development | test | change |
|---|---|---|---|
| P0, phone level | 0.3129 | 0.2572 | -0.0558 |
| P1, phone level | 0.4015 | 0.3711 | -0.0303 |

The test set read lower for both, which is the table above read down each
column, and the ridge lost less of it, so its advantage is 0.0885 on
development against 0.1140 here. Neither the direction nor the
size was predicted in advance, nothing here tests why a check set of 25
speakers and a test set of 125 would differ, and this module attributes
neither. The word 'optimistic' is not used of the development reading for that
reason: what is recorded is that the two readings differ and by how much.

### The fit set reads close to this partition

Read out of fold by speaker on the 34,258 phones it was fitted on, P1 gives
**0.3712**, against **0.3711** here. The squared error differs more, 0.1276
against 0.1120.

Those two correlations are not a comparison of two methods and they are not
evidence that the model is good. They are evidence about one thing only: this
ridge, with 108 columns fitted on 34,258 phones, does not carry a fit to its own
speakers that it loses on new ones. One figure of merit of a held-out partition
is that it can say that, and the development set of 25 speakers could not say it
with an interval of width 0.129.

### By phone class, where the single figure hides the result

Descriptive, no intervals.

| class | phones | distinct | P0 | P1 |
|---|---|---|---|---|
| nasals | 5,003 | 3 | +0.5960 | +0.5935 |
| fricatives | 8,349 | 9 | +0.4115 | +0.5025 |
| liquids and glides | 5,207 | 4 | +0.3856 | +0.4109 |
| vowels | 15,690 | 28 | +0.1797 | +0.2408 |
| stops | 9,279 | 6 | +0.1526 | +0.1921 |
| affricates | 357 | 2 | +0.0567 | +0.0576 |

**The method is not one method.** It reaches 0.59 on nasals and 0.19 on stops,
and the vowels, where it reaches 0.24, are 15,690 of the 43,885 phones read,
which is 35.8 per cent and so the largest single class without being most of
them. Every phone enters the correlation once, so no class is weighted beyond
its count. A reader given 0.3711 alone would not know that the largest class
is among the worst served.

The ridge gains most on the fricatives, +0.0910, and the only class where it
loses is the nasals, by 0.0025, which is where P0 was already highest.

**The affricates row is descriptive and thin**: 357 phones over two distinct
types. A correlation of 0.058 on that is not a finding about affricates.

### What is not read here, counted rather than dropped quietly

Of the 47,053 phones of this partition, every one carries a human label.

| | phones |
|---|---|
| with a label | 47,053 |
| with a label and no score | 3,167 |
| outside the fit vocabulary | 1 |
| **read above** | **43,885** |

The 3,167 are **every diphthong of this partition and nothing else**: AW0, AW1,
AW2, AY0, AY1, EY0, EY1, EY2, OW0, OW1, OY0 and OY1, which is twelve types
here. The module-wide set is thirteen types with the stress digit, because this
partition holds no AY2 and the development split holds no AW2, and each
reading's own set is in its own record under `excluded_types`. No diphthong
receives a score in either reading. That is this module's documented choice
rather than a failure: a phone occupying two token positions is not scored by
freeing one
position, and freeing two jointly is a different graph, not the sum or the mean
of two separate scores. The two values are kept beside each such phone in
`scores_of_the_span` so the choice can be revisited.

**What that exclusion leaves out is measured here, and in which direction.**
The excluded phones are rated slightly lower by the human raters than the ones
read: a mean label of 1.8232 against 1.8786, and 3.41 per cent of them at the
bottom label against 1.88 per cent. So the exclusion removes a set that holds
proportionally about 1.81 times as many of the worst-rated phones. That is a
one-directional omission, not a neutral one, and a figure of 0.3711 is a figure
over the 93.3 per cent of phones that remain.

The single row outside the fit vocabulary is one `ER2`, labelled 2.0, a phone
type that never occurs in the 1,979 training utterances the fit read, so the
ridge has no column for it. The report names it in `phones_outside_the_fit_vocabulary`.

Seventeen utterances were skipped by the scoring pass, and the record names
them in `utterances_the_evaluation_scoring_pass_skipped`.

### Two things this reading is not

**These are not the published systems read on the same rows, and no claim
here is a comparison with them.** The reference points are 0.612 and 0.533 for
GOPT and 0.739 for HMamba, taken from their own tables, which report different
training settings, different inputs and a different fit. P1 is a ridge on one
goodness value and the phone identity. Reading those numbers beside P1's would
need all three run on these rows, which this reading does not do, so they are
here as context for the scale and for nothing else.

**These rows are marked as potentially optimistic, by the same reasoning
`contrib/X4` applies**, because every method here uses PhoneticXeus, whose
released training configuration lists a development set whose transcripts come
from a split named after the official test partition. The report carries that
marking in its `exposure` field.

### The word-level mean squared error is not reported

P1 is fitted on the phone label, which runs 0 to 2 with a mean of 1.8786 over
the 43,885 phones read here, and the word label runs 0 to 10 with a mean of
9.4204 over the 15,416 words, so a squared error between a mean of phone-scale
predictions and a word label measures the gap between the two scales rather
than the method: the square of the difference of the two means is 56.8785, and
that is a floor the squared error sits above whatever the method does. The word level is computed with
`on_scale=False`, so no squared error is calculated there for either method,
and `check_figures.py` of this directory requires that both methods in both
partitions publish none. That checker is not on this branch: it is on the
branch `evidence/X15`, at the same path. No correlation is affected, a correlation being
invariant to the scale of a group's labels.

### Comparing a recomputed scores file

The per-utterance scores file is not committed. For this partition it is
15,920,516 bytes with sha256
`c9c5f7fe843f4e8afca3310819b04de30caae96dffbbd890d206c5c6935ba23a`, and it
carries no `seconds` field, so the digest below is the first sixteen
characters of that one. A reader who recomputes it with `segment_scores.py`
compares its digest without the wall-clock `seconds` field:

```
python3 -c "import json,hashlib,sys; d=json.load(open(sys.argv[1])); \
d.pop('seconds',None); \
print(hashlib.sha256((json.dumps(d,indent=1,sort_keys=True,default=float) \
+ chr(10)).encode()).hexdigest()[:16])" segment_scores.json
```

For this partition it prints the digest c9c5f7fe843f4e8a.

## Figures derived here

One figure of this note is not a field of a record. It is derived from fields
that are, so that it is not a figure with no source.

- **35.8 per cent**, the vowels among the phones read: 15,690 of 43,885. Both counts
  are `by_phone_class.vowels.phones` and `methods.P1.phone_level.n` of
  `segment_evaluation.json` in this directory.
- **93.3 per cent**, the labelled phones that carry a score: 47053 labelled less
  3167 with a label and no score, over 47053, which is 93.2693 per cent. Both
  counts are `phones_with_a_label` and `phones_with_a_label_and_no_score` of
  `segment_evaluation.json` in this directory. The card states the same share
  and derives it the same way: it is here as well because this note states it
  too, and a figure accounted for in one document is not accounted for in the
  other.
