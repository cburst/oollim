# The words SpeechOcean762 uses and the pinned dictionary does not

The first measurement X9 needs, and the one that fixes how much work the module
has. Nothing is generated here: no pronunciation, no model, no training.

## How it was measured

The release's own tokenizer and dictionary loader, `text_to_phones` and
`load_dictionary` of `speech/pronunciation/text_reference.py`, under the normalization
the release names, `cmudict-first-entry-text-v1`. What counts as a word outside
the dictionary depends on how the text is normalized and split, so a second
implementation of that would be measuring something else.

The dictionary is the pinned `cmudict.dict`, verified against the sha256 in its
receipt before anything is counted, and the run refuses if it differs, because a
count from another dictionary describes another resource. It holds 126,052
entries.

Three refusals, each shown to fire by `survey.py --self-check`: a dictionary
whose hash does not match, a recording id appearing in more than one manifest,
which would double-count it, and any disagreement with the figures the protocol
records. The command prints one line per refusal and refuses itself if fewer
than three fire.

## What it found

| split | references | with an unknown word | covered |
|---|---|---|---|
| train | 2,000 | 21 | 1,979 |
| validation | 500 | 1 | 499 |
| test | 2,500 | 17 | 2,483 |

Twenty-six distinct words, in 39 references.

Every one of the six figures PROTOCOL.md records agrees: 21 in training, 1 in
development, 22 together, 17 in test, 2,483 covered test references, and 39
utterances whose phone diagnostics the Cost section says have to be
re-extracted. Those were written down on 10 November before any pronunciation
was generated, and they are now reproduced from the corpus and the dictionary
rather than carried.

## The words themselves

Ten references share one word, `henny`. The rest are thin: three have `jayme's`,
two have `dora's` and two `steeven`, and the remaining twenty-two words appear
once each.

By kind, and this bears on what G1 can be expected to do: thirteen are proper
names or their possessives, `balt`, `dora's`, `hadi`, `henny`, `jayme's`,
`killing's`, `layla's`, `liya`, `lowen's`, `lynda's`, `mandy's`, `nacy's`,
`steeven`. Four are misspellings of common words, `jumpped`, `stoped`, `seak`,
`affecties`. The remaining nine are low-frequency English, `birdbath`, `cense`,
`deeps`, `grift`, `hazarded`, `quirt`, `viewings`, `wolfs`, and the initialism
`dv`.

That matters for the primary model. A grapheme to phoneme model trained on
CMUdict is being asked mostly for names and typos, which is the case where its
phone error rate on held-out dictionary words is least informative about what it
will do here. The protocol already separates those two measurements, held-out
CMUdict words and corpus words outside the dictionary, and this says why the
separation earns its place.

## What this does not say

Nothing about accuracy. The phone error rate of G1 and G2 on these words, and on
held-out dictionary words, is the next measurement and needs the models. It also
says nothing about whether the application should accept a generated
pronunciation, which is the option the protocol keeps off by default.
