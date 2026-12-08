## The agreement half, refit on 7 December 2026 with the program on this
branch, with the same figures as the reading of 4 December 2026

What this asks: the release inserts a placeholder when a reference word is
outside the pinned dictionary, and that placeholder zeroes eight of the
seventeen phone diagnostics and carries the incompleteness in two more. Does
supplying a real pronunciation for those words change how well the model agrees
with the human scores?

The answer is no, by at most 0.0014 of Spearman, and it never improves it by
more than 0.0005, and the reason is structural rather than a property of the
pronunciations supplied.

### The three versions

| version | what it does |
|---|---|
| R0 | the release as it is, placeholder kept |
| R1 | the placeholder replaced by this module's G1 pronunciation, one per word |
| R2 | the placeholder replaced by the corpus's own pronunciation for that occurrence |

R1 substitutes by word and R2 by occurrence, which differ wherever the corpus
gives one word more than one form. In these 22 rows `henny` is the only such
word, and it has two forms at three occurrences each. The five and five below
is the whole corpus, which is a different count: this half fits on 2,000 of the
2,500 rows of the training manifest and never reads the test partition, where 4
of the 10 are.

R0 is checked against the store before any figure is read. It reproduces the
stored seventeen-wide block on all 22 affected rows with a largest difference
of **0.000e+00**. That check is the reason the figures below can be read at
all: two earlier runs of this half had defects of this module, described in
`agreement.py`, and their figures are not used.

### What the substitution does

Fitted on the 2,000 training utterances, read on the 500 of the development
partition, 2,000 speaker resamples at seed 42.

| penalty | accuracy Pearson R0 | R1 | R2 | accuracy Spearman R0 | R1 | R2 |
|---|---|---|---|---|---|---|
| 0.001 | 0.6208 | 0.6211 | 0.6223 | 0.5862 | 0.5848 | 0.5852 |
| 0.01 | 0.6557 | 0.6559 | 0.6569 | 0.6199 | 0.6190 | 0.6199 |
| 0.1 | 0.7635 | 0.7635 | 0.7642 | 0.7243 | 0.7239 | 0.7245 |
| 1.0 | 0.8386 | 0.8387 | 0.8390 | 0.8033 | 0.8031 | 0.8034 |
| 10.0 | **0.8482** | **0.8485** | **0.8487** | **0.8163** | **0.8168** | **0.8169** |
| 100.0 | 0.8152 | 0.8159 | 0.8160 | 0.7786 | 0.7790 | 0.7789 |

At the penalty that agrees best, the substitution moves accuracy Pearson by
+0.0003 for R1 and +0.0005 for R2, and Spearman by +0.0004 and +0.0005. Each is
derived from the record rather than from the rounded values of the table above.

**The sign is not stable, and it depends on which substitution as well as on
the penalty.** R1, which reads the generated pronunciations by word, makes
Spearman worse at the four smallest penalties and better at the two largest.
R2, which reads them by occurrence, makes it worse at the smallest alone and
better at the other five. Of the twelve movements the largest is **-0.0014**,
at the smallest penalty for R1, and the largest improvement is **+0.0005**, at
the best penalty for R2.

The table above rounds to four places and the record does not. Of the 24
movements against R0 the record holds, 2 are invisible in the table: R2
improves accuracy Spearman at 0.01 by 0.000042, and R1 makes accuracy Pearson
worse at 0.1 by 0.000073. The other 22 show, including the two the table gives
as 0.7243 against 0.7245 and 0.8033 against 0.8031. A pattern read off the
table is a pattern of the rounding, and the 24 movements are read from the
record.

A quantity whose sign depends on the regularization and on the unit of
substitution, at a magnitude of a thousandth, is not an effect this reading can
assert in either direction. The honest statement is that the placeholder costs
nothing measurable here, not that supplying pronunciations helps.

### Why it cannot be otherwise, and this is the useful part

**22 rows of 2,500 are affected, and 21 of them are in the training
partition.** One is in the development partition. So what the substitution can
move is the fit, over about one per cent of the training rows, and not the rows
the figure is read on. The single affected development row cannot be correlated
by itself, and the report says `not_computable: a correlation needs 2 rows`
rather than writing a number there.

That is a property of this corpus and not of the method. A corpus whose
references leave the dictionary more often would give this measurement room to
move, and this one does not.

### The words that leave the dictionary

The 22 are these, and what they are matters more than the count:

| kind | words, with the rows each appears in |
|---|---|
| proper names and possessives | `balt`, `dora's`, `hadi`, `henny` in 6 rows, `jayme's`, `layla's`, `liya`, `mandy's`, `nacy's`, `steeven` in 2 rows |
| low-frequency English | `deeps`, `hazarded`, `viewings`, `wolfs` |
| misspellings | `jumpped`, `stoped` |

The kinds are those of `results/unknown-word-kinds.json`, which every document
of this module reads, and the counts in this table are **rows**, not
occurrences. `henny` is in 6 of the 22 rows, once in each, 5 of them training
rows and 1 a development row. **Inside those rows it has 6 occurrences**, 3 in
each of two canonical forms, and that is the count the paragraph about R1 and
R2 above uses because it is the count the refit sees. Across the whole corpus
it occurs **10 times**, 5 in each form, and 4 of those are in the test
partition, which this half does not read. The 6 and the 10 count different
things, and the table above and this paragraph say which.

The gap is mostly names and it is not only names. Of the 26 words,
`results/unknown-word-kinds.json` puts 13 under a proper name or its
possessive, 4 under a misspelling of a common word, and **9 under low-frequency
English or an initialism**. The NLTK copy of CMUdict carries none of the 26,
and no larger dictionary was tested, so nothing here measures how a predictor
does on any of the three kinds.

Every word is classified exactly once, and 9 of the 26 fall in neither of the
first two kinds.

### The check that the substitution touched nothing it should not

Fluency and prosody are **identical across R0, R1 and R2 at every one of the
six penalties**, to four decimals and in the stored values.

| penalty | fluency, all three | prosody, all three |
|---|---|---|
| 0.001 | 0.7605 | 0.7554 |
| 0.01 | 0.7844 | 0.7743 |
| 0.1 | 0.8451 | 0.8373 |
| 1.0 | 0.8865 | 0.8901 |
| 10.0 | 0.8839 | 0.8876 |
| 100.0 | 0.8381 | 0.8393 |

This is a designed consequence and the run refuses if it fails. The release
fixes the `ipa` block to the accuracy head alone, so a pronunciation change
cannot reach fluency or prosody. Had those moved, the substitution would have
been reaching something it does not feed, and the module calls that a leak and
not a result.

### What this half does not say

- It reads the development partition. The test partition is not read here.
- The best penalty is read off this same development set, so 0.8482 is the
  largest of six and not a held-out figure.
- R1's pronunciations are this module's own G1 model, whose held-out rates are
  a phone error of 0.0653 and a word error of 0.2667. R1 therefore carries that
  model's errors, which is one reason R2 exists beside it.
- Of the 108 intervals this reading holds, 72 are exactly [0, 0], because the
  fluency and prosody heads are identical across the three versions, which
  leaves 36 that can exclude zero. The 0.95 level alone would be expected to
  exclude about 1.8 of those 36 by chance when there is nothing to find, and 5
  do. All 5 are one contrast, R2-R1 in Pearson, which is R2 against R1, and no
  correction for multiplicity was applied.

### A limit of both substitution arms

Both arms feed the release's `reference_tokens` the phone string without the
stress digit, and the release uses the digit for exactly one phone: it maps
`AH0` to a schwa and every other phone by its bare symbol, so dropping the
digit is lossless everywhere else. The loss is therefore countable rather than
argued, and it was counted on both arms.

R1 supplies 79 phones over 16 distinct words from the saved G1 model, and 4 of
those 79 are `AH0`, in 4 words: `dora's`, `layla's`, `liya` and `steeven`. R2
supplies 103 phones over 22 occurrences from the corpus, and 6 of those 103 are
`AH0`, in 5 words: those four and `jumpped`, which R1 does not put an `AH0` in.
Both counts are in `results/stress-in-the-substitution.json` and
`results/stress-both-arms-2026-12-07.json`, with the phone list of every word
so the count can be recomputed rather than taken.

That is the whole of the loss: those phones reach the release as bare vowels
instead of schwas, and the arms are otherwise identical to the release path.
