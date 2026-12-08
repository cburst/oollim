# How good the two grapheme to phoneme models are, recorded 5 December 2026

Nothing here reads a human score, fits a head or touches an utterance, and the
record says so in its `fits_nothing_and_scores_no_utterance` field.

## What was fixed before measuring

The **Pronunciation accuracy (score-blind)** section of `PROTOCOL.md`, written
before any model was trained. It fixes:

- **G1, Phonetisaurus, is the primary model.** G2, `g2p_en`, is descriptive,
  because the dictionary that trained its released model is not documented and
  its held-out results may include words it has seen. G2 replaces G1 only if G1
  fails technically, and that replacement would need a dated amendment.
- Held-out CMUdict words: phone error rate as edit distance over the reference
  phone count with stress ignored, and word error rate as the share of words
  with any phone wrong.
- SpeechOcean762 words outside the pinned dictionary: the same two rates
  against the canonical phones the corpus distributes, with position markers
  and stress removed.

G1 trained and decoded, so **it did not fail technically and no amendment is
owed.**

## The two models on the held-out words

A uniform 5 per cent draw at seed 42: 6,303 words held out of the pinned
dictionary, and G1 given the 119,749 that remain, of which it trained on
119,722: the trainer refuses 27 of them.

| model | phone edits | reference phones | phone error rate | words wrong | words | word error rate |
|---|---|---|---|---|---|---|
| **G1, primary** | 2,615 | 40,040 | **0.0653** | 1,681 | 6,303 | **0.2667** |
| G2, descriptive | 335 | 40,040 | 0.0084 | 180 | 6,303 | 0.0286 |

So **0.0653 is the module's figure**. 0.0084 is measured the same way and is
not comparable to it, and the reason is measured further down rather than
argued: g2p_en answers 6,131 of the 6,303 held-out words from a CMUdict copy,
whose sha256 this module records, and predicts only 172. 0.0084 is therefore
mostly the rate at which one copy of CMUdict agrees with another, and on the
172 words it does predict its phone error rate is 0.2114 against G1's 0.0806 on
the same words.

## The corpus words, where the two models read identically

The 26 words SpeechOcean762 uses that the pinned dictionary does not, over
their 39 occurrences, against the canonical phones of `resource/text-phone`.

| model | phone edits | reference phones | phone error rate | words wrong | words | word error rate |
|---|---|---|---|---|---|---|
| G1 | 15 | 184 | 0.0815 | 14 | 39 | 0.3590 |
| G2 | 15 | 184 | 0.0815 | 14 | 39 | 0.3590 |

**The two rates are identical and that is not equivalence.** The models
disagree on exactly two of the 26 words, each occurring once, and trade one
error each:

| word | G1 | G2 | canonical | who is right |
|---|---|---|---|---|
| `birdbath` | `B ER D B AE TH` | `B ER D B AA TH` | `B ER D B AA TH` | G2 |
| `liya` | `L IY AH` | `L AY AH` | `L IY AH` | G1 |

One phone edit each and one word each, so the rates coincide. Over 184
reference phones a single edit moves the rate by 0.0054 and over 39 words a
single word moves it by 0.0256, so **this table could not have established an
ordering in either direction and does not establish equality either.** It is
reported because the protocol asks for it, and read as 26 words rather than as
a comparison.

### And 13 of the 15 edits are not model errors

Counted from the `per_word` table of the record, which lists every canonical
form the corpus gives for each word:

| edits | what they are |
|---|---|
| 5 | `henny`, which the corpus transcribes `HH EH N IY` five times and `HH EH N IH` five times, so **no single pronunciation can match both** |
| 6 | a final `Z` where the corpus wrote `S`, in `dora's` twice and in `killing's`, `lynda's`, `mandy's` and `viewings`, where both models give the standard English voicing of a possessive or plural |
| 2 | `hazarded`, whose corpus reference `HH AE Z ER D` drops the final syllable of `HH AE Z ER D IH D` |
| 2 | genuine disagreement, and **the pair is not the same for the two models**. For G1: `birdbath`, `AE` for `AA`, and `nacy's`, `EY` for `AA`. For G2: `liya`, `AY` for `IY`, and the same `nacy's`. The two models happen to have 15 edits each and the same rate, which is what let one pair stand for both |

So the same measurement reads **0.0815 over all 15 edits and 0.0109 over the 2
that remain**, and the difference is transcription convention on 26 words
rather than model quality. The 5 of `henny` are not reducible by any model: the
corpus gives two incompatible references for the same name.

**A reader quoting 0.0815 without this table would read it as "the model is 92
per cent right", which is not what was measured**, and the same holds for
0.3590 at the word level. What the pair of figures supports is narrower and
still useful: on the words this corpus needs and the dictionary lacks, the
generated pronunciations differ from the corpus references in about 8 per cent
of their phones, which is a rate per phone and not per word or per occasion,
and most of that is the corpus writing a possessive unvoiced or a name two
ways.

Where the models agree, which is 24 of the 26 words, the record keeps both
pronunciations and the canonical forms beside each word in `per_word`, so an
agreement can be read and not only counted.

## What the aligner refused, counted rather than lost

The Phonetisaurus aligner refuses entries it cannot line up and says so on the
inherited file descriptors of the process rather than through its Python
caller, so the counts are in the record instead of in whatever terminal the run
used.

| model | given | refused | trained on | bytes | sha256 |
|---|---|---|---|---|---|
| `g1-full.fst` | 126,052 | 28 | 126,024 | 43,551,593 | `5bb79e42` |
| `g1-held-out.fst` | 119,749 | 27 | 119,722 | 42,071,164 | `efa895f4` |

The refused entries are abbreviations whose letters and phones cannot be
aligned: `a a a`, `b b q`, `b m w`, `c r .`, `c x c`, `d f w`, and the record
lists twelve examples. A model trained on fewer words than it was given is a
different model, which is why the count is reported and not rounded away.

28 of 126,052 is 0.022 per cent. The record keeps 12 of the 28 as examples, so
the claim that none of the refused entries is a word this corpus uses holds of
those 12 and is not checkable here for the other 16.

## The defect that stopped the first run of this file

`phonetisaurus-apply` returns no pronunciation for a model whose path holds a
space, and does not say that is the reason: it reports only that it could not
open the file. Under such a path it returns nothing for every word while
appearing to work.

Every model is therefore trained and read under a directory without a space and
copied to the output afterwards for the record, which names both the temporary
directory it was read from and the reason in `no_space_reason`. The helper
refuses outright if the temporary directory it is given holds a space, so the
failure cannot come back silently.

## What this does not say

- It is not a reading of any human score, and no figure here shares a table
  with a correlation.
- **The G2 rates are not comparable to the G1 rates** and the one place that
  matters, the held-out table, says so in the record itself.
- The corpus-word table is 39 occurrences over 26 words. It is descriptive, and
  neither an ordering of the two models nor their equality is a finding of it.
- Nothing here measures what accepting a generated pronunciation does to a
  score. That is the agreement measurement, which is in
  `results/agreement-2026-12-04/`.

**5,000 references were checked** to find the corpus words: the 2,500 rows of
the training manifest, which holds the 2,000 training and 500 development
utterances, and the 2,500 of the test manifest. The copied tokenizer agreed
with the release on every one of them, which is the check that the words
counted as outside the dictionary are the words the release would also count.

## The G2 rate is a lookup, measured

The protocol calls the G2 rate descriptive because the dictionary behind the
released g2p_en model is not documented, so a held-out word it gets right may
be a word it was trained on. That caveat is measured here, and the measurement
reverses the comparison.

g2p_en does not predict every word it is given. Its `__call__` consults a
homograph table, then the NLTK `cmudict` corpus it downloads on first use, and
reaches its predictor only for what is left:

    elif word in self.cmu:  # lookup CMU dict
        pron = self.cmu[word][0]
    else: # predict for oov
        pron = self.predict(word)

Of the 6,303 words this module holds out of the PINNED dictionary, **6,131 are
in a CMUdict g2p_en reads**, which is 97.3 per cent, and it predicts the other
172, 2.7 per cent. **6,131 plus 172 is the whole 6,303.** 10 of the looked-up
words resolve as homographs, which is a kind of lookup and inside the 6,131. So
the published G2 rate of 0.0084 is mostly the rate at which one copy of CMUdict
agrees with another.

On the 172 words g2p_en actually predicts, both models read on the same words
and against the same reference:

| model | phone error rate | word error rate |
|---|---|---|
| G1, Phonetisaurus, primary | 0.0806 | 0.3372 |
| G2, g2p_en, descriptive | 0.2114 | 0.6395 |

**G1 is 2.62 times better on the words G2 predicts.** The protocol fixes G1 as
primary for this exact risk, so the choice stands and the reason for it is a
number.

`g2_lookup_share.py` in this directory rebuilds the same held-out draw from the
same dictionary and seed, asks g2p_en which words it would look up, and reports
both models on what is left. It reads the G1 model rather than training one, so
it does not repeat the expensive half of the run, and it refuses a model path
holding a space because phonetisaurus-apply returns nothing for one, silently.

Every program of this module reads the dictionary through `load_dictionary` of
`speech/pronunciation/text_reference.py`, the release function, which is what
`pronounce.py` imports and what `stress_round.py` in this directory calls.
`g2_lookup_share.py` calls the release function too, it refuses a reference
whose phones are not ARPAbet symbols, and `--self-check` plants a dictionary
line carrying a comment and shows that refusal fire. The superseded run of this
measurement and the logs are at the same paths on the branch
`evidence/X9`.

## What ignoring the stress digit buys, read 6 December 2026

The protocol fixes every rate above with the stress digit removed from both
sides. That is a defensible comparison and it was an unmeasured one: a reader
of this note could not tell whether G1 places stress well, badly, or not at
all, and the difference decides whether a pronunciation the rates above call
correct is one a listener would accept.

`stress_round.py` reads the SAME saved held-out model, refuses a model whose
digest is not the recorded digest, rebuilds the draw from the recorded fraction
and seed and refuses a draw of a different size, and refuses unless its
stress-ignored rate reproduces the rate above exactly. Both held.

| system | PER ignored | PER counted | the digit hides | WER ignored | WER counted | the digit hides |
|---|---|---|---|---|---|---|
| G1 | 0.0653 | 0.0901 | +0.0248 | 0.2667 | 0.3397 | +0.0730 |
| G2 | 0.0084 | 0.0142 | +0.0059 | 0.0286 | 0.0527 | +0.0241 |

**Counting the stress digit raises G1 word error from 0.2667 to 0.3397.** **460
of the 4,622 words the protocol reads as correct, 9.95 per cent, carry a right
phone sequence and a wrong stress pattern.** That is the share of the words
read as correct, which is the quantity the sentence is about. The WER rises by
27.4 per cent of itself, from 1681 wrong words to 2141, and that relative rise
is a different number and not this one.

G2 stays descriptive and neither of its rounds is comparable to G1, because it
answers 6,131 of the 6,303 words by lookup. Its own ratio is worth a sentence
anyway. G1 goes from 0.0653 to 0.0901, which is 1.38 times, and G2 from 0.0084
to 0.0142, which is 1.70 times, so a larger share of the few errors G2 makes is
stress alone. That is a statement about the two error profiles and not a
ranking.

## Figures derived here

Each percentage below is derived from the record named beside it. No record of
this module carries a percentage: the records carry the rates and the counts
the percentages are of. `contrib/X9/check_figures.py` derives each one from the
record named beside it and refuses this note if it states a value no record of
this request gives, so these lines say where the figures come from rather than
excusing them. Each item carries its arithmetic in parentheses, and that
program does the arithmetic and refuses the item if the two disagree. Apart
from these, it does not tie a figure of this note to the sentence that states
it: it refuses a figure no record carries.

- 99.2 per cent (= 100 x (1 - 0.0084)): one less the G2 held-out phone error
  rate, from `pronunciation.json`. The rate is written to four decimals here
  because `contrib/X9/check_figures.py` refuses a four-decimal figure nothing
  derives, and a sixth decimal holds a different four inside it
- 93.5 per cent (= 100 x (1 - 0.0653)): one less the G1 held-out phone error
  rate, from the same record
- 0.022 per cent (= 100 x 28 / 126052): the entries `g1-full.fst` refused to
  align over the entries of the dictionary, both from `pronunciation.json`.
  The held-out model refused 27, a different count over the same denominator
- 2.7 per cent (= 100 x 172 / 6303): `share_it_predicts` of
  `g2-lookup-share.json`, the held-out words the released model predicts
  rather than looks up over all of them
- 9.95 per cent (= 100 x 460 / 4622): the stress digit makes 2,141 words wrong
  where ignoring it makes 1,681, a difference of 460, and 6,303 held-out words
  less 1,681 is the 4,622 the protocol reads as correct, all from
  `stress_round.json`
- 27.4 per cent (= 100 x 0.0730 / 0.2667): the rise in G1 word error relative
  to itself, from the same record. This is not the share above and the note
  says so where it appears
