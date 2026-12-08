# X9. Pronunciations for words outside the pinned CMUdict

Base: `cburst/oollim` with E1 and E2 applied.

## What changes

The release builds reference phones from the first entry of each word in the
pinned CMUdict and rejects a reference that holds any other word. In
SpeechOcean762 that is 39 references over 26 distinct words: 21 of the 2,000
training utterances, 1 of the 500 development utterances and 17 of the 2,500
test utterances, which is the coverage finding of E2.

This module lists those words, trains a Phonetisaurus model (G1) on the pinned
dictionary to generate their pronunciations, measures them against held-out
dictionary words and against the corpus phones, and refits the release accuracy
head with them on the development split. It changes no release file.

Three parts of `PROTOCOL.md` are not done: the application option is not
written, the test partition has not been read, and coverage with the option off
and on is not measured.

## Files

- `PROTOCOL.md`, `AMENDMENT-1.md`: the plan fixed before any pronunciation was
  generated, how the tools are pinned, and their licences.
- `survey.py`, `results/unknown-word-survey.json`, `results/SURVEY-NOTE.md`:
  which references hold which missing words.
- `results/unknown-word-kinds.json`: one classification of the 26 words.
- `pronounce.py`, `results/pronunciation-2026-12-05/`: G1 as the primary system
  and g2p_en (G2) as a descriptive one, on held-out dictionary words and on the
  corpus words. `PRONUNCIATION-NOTE.md` in that directory is the reading, and
  names the two programs beside it and what each writes.
- `agreement.py`, `results/agreement-2026-12-04/`: the accuracy head refitted
  under R0, the release placeholder, R1, the G1 pronunciations substituted by
  word, and R2, the corpus phones substituted by occurrence, with the note
  `results/agreement-2026-12-04/AGREEMENT-NOTE.md`.
- `results/stress-in-the-substitution.json`,
  `results/stress-both-arms-2026-12-07.json`: the stress digits the
  substitution drops, counted from the saved model and from the corpus.
- `check_other_dictionary.py`, `results/other-dictionary-check.json`: the
  CMUdict copy that NLTK distributes, against the 26 words.
- `check_licences.py`: the licence claims, against the installed packages.
- `check_figures.py`: every figure of this README recomputed from the records
  and required in the sentence or table row that claims it, and every figure of
  the three notes required to be derivable from a record of this request. The
  second is a sieve and not the first: it does not know which sentence a figure
  belongs to. It prints what that sieve would accept at random by format,
  because a sieve is a check at four decimals and almost none at a small
  integer.

The two superseded runs and the logs of the runs that produced these records
are on the branch `evidence/X9`, at the same path they have here.

## Dependencies

Upstream main only: `speech/pronunciation/text_reference.py`,
`reproduce/train.py`, and the X4 feature store and partitions. No GPU and no
private data.

Not added to the project dependencies, and needed only for the full runs:
phonetisaurus 0.3.0, an MIT wrapper around Phonetisaurus, which is BSD 3-Clause
and is published only as a Linux x86_64 wheel. g2p_en 2.1.0, Apache 2.0,
requires distance 0.1.3, whose licence file is the GNU General Public License
version 2: the amendment of 13 November read only a classifier for that package
and the installed distribution carries a GPLv2 licence file, which
`check_licences.py` reads. nltk with its cmudict corpus is also needed. The
full runs also need the pinned `cmudict.dict`, the SpeechOcean762 text-phone
file and the X4 training feature store. `--help` lists the arguments.

## How to verify

From the repository root. Standard library only:

    python3 contrib/X9/survey.py --self-check
    python3 contrib/X9/check_other_dictionary.py --self-check
    python3 contrib/X9/results/pronunciation-2026-12-05/stress_round.py --self-check
    python3 contrib/X9/check_figures.py
    python3 contrib/X9/check_figures.py --self-check

numpy, and for `agreement.py` also scipy and torch:

    python3 contrib/X9/pronounce.py --self-check
    python3 contrib/X9/agreement.py --self-check

nltk and its cmudict corpus:

    python3 contrib/X9/check_other_dictionary.py

phonetisaurus 0.3.0, g2p_en 2.1.0 and distance 0.1.3 installed, and exit 1
otherwise:

    python3 contrib/X9/check_licences.py
    python3 contrib/X9/check_licences.py --self-check

## Results

Agreement, on the 500 development utterances, fitted on the 2,000 training
ones, with a paired speaker bootstrap of 2,000 resamples at seed 42. Over six
ridge penalties, accuracy Spearman moves by between -0.0014 and +0.0005 against
R0, and accuracy Pearson by between -0.0001 and +0.0015. At the best penalty,
10.0, Spearman is 0.8163 under R0, 0.8168 under R1 and 0.8169 under R2. The
sign depends on the penalty and on the unit of substitution. No interval of R1
or R2 against R0 excludes zero, and of the 36 accuracy intervals the 5 that
exclude zero are all R2 against R1 in Pearson. Only 22 of the 2,500 rows are
affected, 21 of them training rows, and `agreement.py` refuses the whole run if
R0 fails to reproduce the stored diagnostics on any of them, since R0 is the
release treatment and a difference there is a defect of the program.

Pronunciation accuracy, with the stress digit removed as the protocol fixes:

| | phone error | word error | word error, stress counted |
|---|---|---|---|
| G1, 6,303 held-out dictionary words | 0.0653 | 0.2667 | 0.3397 |
| G1, the 172 words g2p_en predicts | 0.0806 | 0.3372 | |
| G2, the same 172 words | 0.2114 | 0.6395 | |

G2 reads 0.0084 on all 6,303, but it answers 6,131 of them from its homograph
table or from the NLTK copy of CMUdict and predicts only 172, so that figure is
a lookup and not a prediction. Counting stress, 460 of the 4,622 words G1 gets
right have a wrong stress pattern.

On the 39 corpus occurrences, both models differ from the corpus phones in 15
of 184 phones, which is 0.0815, and 13 of the 15 come from how the corpus
transcribes the words rather than from either model.

Of the 26 words, 13 are names or their possessives, 4 are misspellings and 9
are low-frequency English or an initialism. The NLTK copy of CMUdict, which
holds 123,455 entries against the 126,052 of the pinned one, carries none of
them.

## Limits

- The development split only. The best penalty is chosen on it, as the release
  does. Two earlier runs of this half had defects of this module and their
  figures are not used.
- One affected development row, so the affected subset cannot be correlated.
- R2 against R1 by Pearson excludes zero at five of the six penalties, by at
  most 0.0011. No correction for multiplicity was applied.
- R1 and R2 drop the stress digit, and the release maps only AH0 to a schwa: 4
  of 79 phones in R1 and 6 of 103 in R2.
- The CMUdict copy g2p_en reads is downloaded by NLTK and not pinned. Its
  sha256 is recorded in `results/other-dictionary-check.json` and
  `results/pronunciation-2026-12-05/g2-lookup-share.json`.
- `phonetisaurus-apply` returns nothing for a model path that holds a space.
  `pronounce.py` trains and reads models in a temporary directory without one.
- The trained G1 models are not committed.
