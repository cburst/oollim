# Public development data

[All 91,728 rows](full-ablation.csv) cover 1,456 configurations × 7 training families × 3 constructs × 3 public modes. The three underlying corpora contribute equally to each macro result. The files link by mode, family, construct and blocks.

- [Raw](raw/corpus-metrics.csv) uses the fitted regression directly.
- [Calibrated](calibrated/corpus-metrics.csv) fits a slope and intercept on speaker-fold predictions at the training-wide penalty.
- [Nested](nested/corpus-metrics.csv) retunes the penalty inside each calibration fold.

Each detailed file contains 91,728 corpus rows. There are 275,184 in total. These are development results. The private Stella evaluation is separate.

Each block names the encoder and representation. Baseline means the final representation. IPA identifies the 17 phone diagnostics. Alpha is selected by training-fold MSE. CV MSE describes the base fit. Slope and intercept encode the affine map. MAE and MSE use 0–10 label units and squared units respectively. Kappa uses the rounded, bounded 0–100 scale. Correlations and point components are averaged over sources. Each component uses the full min–max range within its development corpus and construct across all modes. MAE is reversed. Total is the sum of three components. Rank and gap refer to candidates within mode, family and construct. Exact ties share a rank. There are 66 first-place entries for 63 deployed heads.

From the repository root, run `python experiments/scalar-v2/full_table.py` to rebuild the combined table and verify first places. See [reproduction protocol](../../experiments/scalar-v2/PROTOCOL.md) for refitting from cached features.
