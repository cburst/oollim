## Amendment 3, 11 November 2026

Recorded before any X2 measurement. It adds an equivalence test by group, the signed error and the spread of scores by group, a rule that chooses the default lower-cost profile by its worst group, and a layer curve by group. Amendments 1 and 2 are unchanged, and everything they report is still reported.

### Why

A lower-cost option can keep the correlation while shifting the level of the scores for one group, and a correlation alone cannot show that. In SpeechOcean762 the two age groups differ in exactly the way that makes correlations misleading. Computed on 11 November 2026 from `resource/scores.json` and `resource/scores-detail.json`, before any X2 number, on the 2,000 training utterances (dev speakers removed):

| Group | Speakers | SD of the release target (A, F, P) | One rater against the median of the other four, Spearman (A, F, P) |
|---|---|---|---|
| Under 18 | 51 | 0.95, 0.88, 0.86 | 0.41, 0.49, 0.49 |
| 18 and over | 49 | 1.99, 1.79, 1.71 | 0.79, 0.82, 0.80 |

The official test partition shows the same pattern (64 speakers under 18, 61 adults). With half the spread and half the rater agreement, a correlation for the children moves for reasons that have nothing to do with the option under test. Every correlation by group is therefore reported next to the measures below.

### Measures added, for every option, construct and group

- Mean signed error, prediction minus human score, in each group. Amendment 2 reports only its difference between groups, as OSD.
- The standard deviation of the human scores and of the predictions in each group.
- For every measure, the paired difference from A0 in the same group, with a paired speaker bootstrap within the group (2,000 draws, seed 42, the same speakers resampled for both options in each draw).

### Equivalence margins, fixed here

Each margin is a fraction of the disagreement between human raters, measured on the 2,000 training utterances with each of the five rater columns compared against the median of the other four, so the margins do not depend on the test partition or on any model. Standard deviations of scores within a group, in the table above, are population values. Standard deviations across the five raters, used for the margins below, are sample values with n minus 1 in the denominator.

| Measure | Margin | Basis |
|---|---|---|
| Spearman and Pearson correlation | 0.01 | The X2 target. It is below half the smallest standard deviation of the single-rater correlation across the five raters in any group and construct (0.0254). |
| MAE | 0.08 points | One tenth of the smallest mean single-rater MAE against the median of the others, over the five raters, in any group and construct (0.8895), rounded down. |
| Mean signed error and CSD coefficient | 0.04 points | One tenth of the smallest standard deviation of rater severity across the five raters, in any group and construct (0.4861), rounded down. Severity is the mean difference between a rater and the median of the other four. |
| SMD | 0.05 | A third of the 0.15 that Williamson, Xi and Breyer (2012) give as an acceptability threshold. |

### Equivalence test

- Two one-sided tests at α = .05 for each option, construct, group and measure. An option is equivalent to A0 on that measure if the 90% paired bootstrap interval of its difference from A0 lies entirely inside the margin.
- CSD is already a difference between groups, so its test applies to the change of the CSD coefficient from A0, once for age and once for gender.
- An option is declared equivalent only when every measure passes in every group and construct. This is an intersection of tests, so no multiplicity adjustment is applied, and the joint claim is conservative.
- An interval that crosses a margin is reported as not shown to be equivalent. It is not read as evidence of harm unless it also excludes zero.

### Default profile, chosen by the worst group

- The rule uses no test number. For each option, and for the combinations that X2 measures, the measures above are computed on cross-validated predictions of the 2,000 training utterances. The cross-validation is speaker-grouped, with 5 folds assigned by sha256 of the speaker ID and the heads refitted in each fold as the option requires. A0 is computed the same way.
- An option is eligible if it meets the X2 memory target, scoring 120 s on CPU within 8 GB, and if it is equivalent to A0 on every measure in every group, which is the same as passing in the group where it does worst.
- The default lower-cost profile of the application is the eligible option with the lowest measured peak memory at 120 s. Ties are broken by time per minute of audio, then by disk footprint. If no option is eligible, A0 stays the default.
- The official test partition then evaluates every option once, with the same equivalence tests, as confirmation. A test result does not change the choice. If the chosen option fails equivalence in a group on the test partition, the table says so.

### Layer curve by group

- This curve is the scoring analogue of a report that removing encoder layers widens group gaps in speech recognition (Kolluri et al., arXiv 2609.38106, 2026, preprint).
- The heads use XEUS alone, the A2 block set for every construct without the phone diagnostics. XEUS is cut after block k, for every k from 0 to 18 (the X12 indices), so inference can stop at that block.
- The phone diagnostics need the complete PhoneticXeus pass, so the curve does not apply to them.
- Every head is fitted on the per-layer pooled features that the X4 pass saved, with the same cross-validation. Every measure and equivalence test of this amendment is reported at every k, against A0 and against XEUS alone at the last block.
- The curve is descriptive and chooses nothing. The A4 choice of a single layer is unchanged.
- No new extraction is needed. The cost is one ridge per block, construct and fold.

### Scope

The same measures and equivalence tests are reported, descriptively, for the X13 windows, the X8 budgets and the X5c permissive configurations, as amendment 2 already does for its measures.
