## Amendment 2, 10 November 2026

Recorded before any X2 measurement. It adds agreement by group to every option and changes nothing else.

### Question

Lower-cost options keep or lose agreement on average. The amendment asks whether the loss falls on some groups of speakers more than on others, including shifts in the level of the scores that a correlation does not show.

### Groups

- SpeechOcean762 official test partition: age under 18 against 18 and over (primary), and gender as coded in the corpus (secondary), from the metadata pinned in X3.
- Speech Accent Archive: L1 groups as defined in X3 amendment 3, as convergent evidence only.

### Measures, for every option and group

- Spearman and Pearson correlation and MAE.
- SMD: the standardized mean difference between predicted and human scores, with the definition used in X6, (mean prediction − mean human) / √((SD prediction² + SD human²) / 2) (Williamson, Xi and Breyer, Educational Measurement: Issues and Practice 31(1), 2012, pp. 2 to 13, doi:10.1111/j.1745-3992.2011.00223.x).
- OSA, OSD and CSD, the fairness measures of Loukina, Madnani and Zechner (BEA 2019, pp. 1 to 10, doi:10.18653/v1/W19-4401), in the form implemented by RSMTool (`fairness_utils.get_fairness_analyses`, Apache 2.0, version pinned with the results). With error = prediction − human score:
  - OSA: least-squares regression of the squared error on the group.
  - OSD: regression of the error on the group.
  - CSD: regression of the error on the group and on the human score as a categorical variable. The human scores of the release targets are integers, so each value is one category.
  - For each, the group coefficient against the largest group, in score points, and the R² that RSMTool reports: the adjusted R² for OSA and OSD, and for CSD the adjusted R² of the model with the group minus that of the model with the human score alone.
  - The CSD coefficient equals the group coefficient in a regression of the prediction on the same human score categories and the group, because the error is the prediction minus the human score.
  - The values come from RSMTool itself, or from an implementation checked against it on the same data.
- Intervals: speaker bootstrap within groups (2,000 draws, seed 42).

### Confirmatory test

- Statistic: for each option that changes the features (A2, A3, A4, A5 and, if run, A7), the change in the age CSD coefficient relative to A0, ΔCSD = CSD(option) − CSD(A0), on the official test partition, with a paired speaker bootstrap interval (each draw resamples the same speakers for both options). The change in the CSD R² is reported next to it.
- Holm adjustment over the options that were run. An interval that includes zero is reported as inconclusive.
- A1 and A6 are expected to leave scores almost unchanged by their acceptance criteria, so they are reported descriptively.
- The same measures are reported for X13 windows, X8 budgets and X5c permissive configurations, descriptively.

### Cost

No new extraction. The predictions already exist for every option, so the measures take minutes.
