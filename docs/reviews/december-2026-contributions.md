# oollim December contribution audit — 8 December 2026

## Decision

Keep the current utterance-level leaders. These six PRs do not establish a new accuracy, fluency, or prosody leader that warrants another Stella evaluation. They add useful reproducibility evidence, pronunciation coverage research, segment-scoring research, and runtime analysis.

All six contributor branches were merged locally with merge commits, preserving their histories, into `review/december-contributions` at `/Users/agent/Public/oollim-pr-review-20261208`, starting from public main `4505abe`. Nothing has been pushed or deployed. The live WSL APIs were not restarted or changed.

## What was actually tested

- Executed all 36 supplied result checkers and self-checks: all passed. These validate supplied evidence and calculations; they are not fresh corpus extraction/training runs.
- Full local suite after maintainer fixes: 91 passed, 27 skipped. Skipped tests are not counted as verified behavior.
- Checked all 1,176 tracked files under models, configs, oollim_app, speech, and reproduce against the base: unchanged by all six PRs. All 181 contribution changes are under contrib. Thus merging these PRs changes no deployed scoring formula or encoder behavior on SpeechOcean, Korean, or J-AESOP. No new corpus-wide refit was performed or claimed.
- Fixed the pre-existing runtime verifier: it now discovers the union of blocks required by every family, including intermediate layers, instead of extracting only four final-layer blocks. Added three orchestration tests, one for each baseline/cache/SDPA mode.
- Restored `.gitignore` and `.gitattributes` from the existing release source. Both were already required by the packaging manifest but missing in the GitHub checkout. The ignore file also prevents generated Python caches from entering the update.
- No private recordings or ratings were loaded; no new official SpeechOcean test predictions were generated for model selection. Existing test summaries were inspected as archived evidence, not treated as a newly untouched test.

## Results and implications

| Contribution | Evidence checked | Decision |
|---|---|---|
| X4 / #3 | Archived official-test Pearson: accuracy .7165, fluency .7882, prosody .7887, with speaker-bootstrap intervals. `fast_pearson` fixes shape/length handling; stored one-dimensional predictions are unaffected. | Useful evaluation tooling and evidence, not a new model. These Pearson figures must not be compared directly with earlier development Spearman figures. |
| X9 / #7 | Out-of-dictionary pronunciation support; development accuracy correlation changes approximately −.0014 to +.0005. | Coverage benefit, no demonstrated scoring improvement. Keep research implementation separate until portable dependencies and licensing are resolved. |
| X2 / #8 | Release SDPA path has byte-identical four-block features on 2,500 training recordings. Saved equivalence checks support A1; lower-cost alternatives are not uniformly equivalent. | Supports the already-shipped attention path. No need to rerun private data solely for this merge. |
| X7 / #6 | Pause/rate additions did not clear the .01 improvement gate. Baseline development Spearman was .8831 fluency and .8879 prosody. | Do not promote pause features. This experiment used the older final-layer baseline, so it does not exhaust possibilities with current intermediate-layer heads. |
| X15 / #5 | Phone Pearson .2572 → .3711; paired difference interval [.1006, .1258]. Word correlation difference +.0917, interval [.0712, .1096]. | Meaningful segment-scoring result against its GOP baseline, not an improvement over current utterance accuracy. Resolve excluded two-token diphthongs and model-exposure limitations before production use. Stella utterance ratings cannot validate word accuracy. |
| X20 / #4 | Per-rating-column fits and rater/age analyses reproduce their saved checks. | Useful characterization of supervision, not a replacement head or proof of current-release demographic bias. |

The supplied uncertainty intervals above concern the contributor's specified comparisons. Passing an evidence checker does not independently reproduce the full training run or remove pretrained-model exposure concerns.

## Current-release gaps worth resolving

1. **Age analysis:** the reported intermediate-layer A4 increase in adult conditional fluency advantage does not use the current 0.5 layer configuration. Run or obtain the contributor's planned training-only, speaker-disjoint out-of-fold analysis for the actual current profile before drawing a current-release conclusion. Avoid duplicating their ongoing work.
2. **Prosody labels:** strong SpeechOcean fluency/prosody label coupling plausibly limits distinct supervision, but does not establish why private prosody agreement is lower. A within-corpus label analysis is informative; private labels should not become a tuning target.
3. **Memory claims:** the reported 120-second A1 measurements of about 5.8–6.0 GiB use a different baseline/hardware configuration from the paper's older 22.52 GiB figure. Report the configuration and hardware explicitly; do not silently substitute one measurement as if it were the same benchmark.
4. **Segment scoring:** the archived phone result excludes 3,167 two-token diphthongs out of 47,053 phones. Coverage and upstream exposure must accompany any claim or integration.

## Recommended next action

Accept the contribution histories as research/evidence additions, retain released heads, and obtain the current-profile age check. Prioritize completing and validating the segment-scoring path if word feedback is the next product goal. Another broad private utterance evaluation is not justified by these six PRs alone.

## New current-profile public-audio check

Ran the repaired verifier in separate CPU processes on WSL against the installed current-leaders profile, using the existing public fixture of SpeechOcean training utterances 000010011 and 000010035 joined by 0.3 seconds of silence (6.31 seconds total). Both baseline and SDPA modes completed all three heads, including `xeus:block17` and `xlsr:block16`. SDPA recorded 38 attention calls. Maximum absolute score difference was **1.99e-7 on the 0–10 scale**, consistent with floating-point rounding, not a meaningful score change. The largest feature-block difference was 4.77e-6. This is a short-sample runtime regression check, not a corpus-level significance experiment or a 120-second memory benchmark. Timings were not controlled for cache/order and are not used to claim speed improvement.

## Applying the integrated update

The accompanying `oollim-december-update.bundle` preserves the six contributor histories and the separate verifier/packaging repair. From an up-to-date clone containing main `4505abe`, fetch the bundle's `review/december-contributions` branch and merge it normally. Do not replace the repository contents with extracted files; that would lose the benefit of preserving contributor history. The bundle has been verified locally. GitHub main and the live API remain unchanged.
