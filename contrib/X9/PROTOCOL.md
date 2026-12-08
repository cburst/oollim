# X9 protocol: pronunciations for words outside CMUdict

Recorded on 10 November 2026, before any pronunciation is generated for SpeechOcean762. Base: `cburst/oollim` at `31318b5`, with E1 applied.

## Dictionary and models

- Dictionary: the pinned CMUdict (`cmusphinx/cmudict` at commit `74790861`, `cmudict.dict`), first entry of each word only, as in the release (`cmudict-first-entry-text-v1`).
- G1: Phonetisaurus, version and commit pinned with the results, trained on that dictionary with default settings. A second G1 model is trained without a held-out sample of 5% of the words (uniform draw, seed 42).
- G2: g2p_en, version pinned with the results, used as distributed.
- Output phones are ARPAbet with stress digits, which the release mapping to the PhoneticXeus inventory already handles.

## Pronunciation accuracy (score-blind)

- Primary model, fixed here: G1. G2 is descriptive, because the dictionary that trained its current model is not documented and its held-out results may include words it has seen. G2 replaces G1 only if G1 fails technically (does not train or does not decode), and that replacement is declared by a dated amendment.
- Held-out CMUdict words: phone error rate (edit distance over reference phone count, stress ignored) and word error rate (share of words with any phone wrong) for G1 trained without them, and for G2 with the caveat above.
- SpeechOcean762 words outside the pinned dictionary: the same rates against the canonical phones distributed with the corpus (`resource/text-phone`, which `run_fusion_baselines.py` already reads when `reference_source` is not `cmudict`), with position markers and stress removed.

## Agreement

- Versions for the affected references: R0, the release treatment (incomplete-reference diagnostics). R1, pronunciations from G1. R2, the corpus canonical phones (upper bound, not available to the application).
- Heads: the released `spearman__speechocean` block sets, refitted on the 2,000 training utterances with the release fitting code, once per version. The 22 affected training references (21 in training, 1 in development) follow the same version.
- Evaluation: Spearman and Pearson correlation on the 500 development utterances, then once on the official test partition through X4 (T-all). Reported on all utterances and on the 17 affected test references alone, with paired speaker bootstrap intervals (2,000 draws, seed 42). With 17 references, the subset results are descriptive.
- Coverage: the number of SpeechOcean762 references the application accepts with the option off and on.

## Application option

- A configuration option, off by default, lets the reference check accept a word outside the dictionary when G1 returns a pronunciation.
- The application then lists each generated pronunciation with a warning that it was not taken from the dictionary.
- With the option off, outputs are unchanged for every covered reference. This is checked on the 2,483 covered test references before release.

## Exposure

Test rows for heads that use PhoneticXeus are marked as potentially optimistic, following X4.

## Cost

Training G1 takes minutes on CPU. Re-extracting the phone diagnostics of 39 utterances and refitting the heads take minutes. No GPU and no private data.
