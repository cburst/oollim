# Public source analysis

Use the source preparation instructions in docs/REPRODUCE.md. Set OOLLIM_CACHE_PARENT to the directory containing ablation-mac-v1/{speechocean,korean,aesop}/manifest.json and their features.npz files. Set OOLLIM_SOURCE_ROOT to the root containing resources with the pinned encoders, corpus/speechocean762/WAVE, seven-families-v1/aesop-manifest.json, koreanocean-v1/korean-manifest.json and dropbox-download-v3/TS_PRN_en_NA_NA.zip. Corpus licenses and access requirements apply. The repository does not redistribute recordings.

Set S to the absolute path to this directory. Run in a new working directory with the research dependencies and CUDA for extraction. The original run reused previously pooled SpeechOcean layers. A fresh run regenerates them. Small numerical differences are possible across devices. Use fresh output directories if changing any inputs.

```sh
set -e
python "$S/nested.py"
python "$S/source_report.py"
python "$S/transfer.py"
python "$S/banding.py"
python "$S/public_layers.py"
python "$S/equal_screen.py"
mkdir release
cd release
python "$S/refit.py"
python "$S/package_heads.py"
```

The fixed-feature comparison uses nested speaker folds. Historical file keys preserve compatibility with earlier experiments. The matched banding comparison varies only the relative penalty. The layer screen shortlists one intermediate block per encoder on training-fold MSE and compares 52 combinations per construct, giving one third to each corpus. Fit preprocessing inside each fold. Select the lowest training cross-validation error, using the stronger penalty on a tie. Report development results separately. See paper/appendix-v2.tex for the search grid and limitations.

The release refits the three selected representations for all seven families. Each included corpus has total weight 1/K. Each family reports development metrics averaged over its own included sources. The default uses all three. The final packaging step writes selected heads and API hashes into the checkout. Earlier final-layer heads remain available for comparisons. No external ratings or proficiency labels enter these steps.

## Separate external evaluation

Run run_families.py for a read-only input audit. With --send it requests all seven fixed families from the private CUDA service, or CPU with --cpu. Use --corpus stella or --corpus icnale for separate passes. The default processes whole recordings in that order. This study-specific client requires the original private folder layout and frozen recovery plan. Supply --token-file if the token is outside Downloads. Never commit the token or study outputs.

Outputs are under Downloads/master/oollim-families, grouped by the bundle hashes. Repeat the command to resume. Summary files use raw scores multiplied by ten. Stella averages three comparisons to two-rater means. ICNALE reports recording-level Spearman correlations with ordered proficiency and omits flagged exclusions from the summary while retaining their scores. Reference recovery and pronunciation fallback flags are preserved. The script does not select models, calibrate, or estimate significance. It tests the common architecture across training families.

## Exhaustive public ablation

From a POSIX working directory with the three verified feature caches prepared above, set OOLLIM_CACHE_PARENT and S as described above. Run the following single command. Repeating it resumes atomic checkpoints for the same source data and code.

```sh
python -B "$S/exhaustive.py" --work exhaustive
```

This replaces the shortlisted screen for the exhaustive comparison. It requires the prepared equal/ and screen/ layer arrays, with no shortlisting results or prior fits. Each encoder is omitted or represented by one of eight cached layers. At least one encoder is required. Phone diagnostics are optional. The 1,456 configurations are crossed with seven source subsets and three targets. Each training corpus contributes the same total weight. Intercepts, means and scales are estimated within each fit.

A 49-value scalar penalty grid is tuned using five speaker folds. The raw and two recalibrated scores use the same full-training ridge model. Ordinary recalibration uses predictions held out by fold at the global training-CV penalty. Nested recalibration picks the penalty separately for each held-out fold by four-fold validation on the other folds. Each pair of excluded folds shares one model fit, with predictions scored separately. Both linear maps use equal-corpus weighted least squares on out-of-fold training predictions.

The three common development sets each receive one third of the ranking weight. Within each construct and evaluation corpus, scale Spearman, quadratic weighted kappa and reversed MAE to 0–100 using common extrema across all families, configurations and modes. Average the three corpus sums. The resulting rankings are selection statistics. Nested penalty tuning does not independently validate the choice of architecture. The search covers only the cached layers.

Read the run directory name from exhaustive/current. Its results folder contains all-leaders.csv and separate raw, calibrated and nested rankings, corpus metrics and HTML tables. Use --report-only to regenerate them from a complete run. The runner leaves deployment models unchanged.

### CUDA execution

From the same prepared public cache directory, run
`python -B experiments/scalar-v2/exhaustive.py --device cuda --work exhaustive-cuda`
using the repository script path and a CUDA-enabled PyTorch installation.
All inner, outer and final ridge solves use double precision on GPU.
Fold scheduling, calibration, metrics and reporting use the host CPU.
The PyTorch allocator is capped at 28% of device memory for the shared 10 GB card.
Repeat the command to resume completed configurations in the same environment.
CPU and CUDA caches are separate. CUDA failure never silently selects CPU.

## Frozen release

In the extraction workspace run `python "$S/build_leaders.py"` to refit from the included first-place table and validate all five metrics on each development set. For a new run pass `--results "exhaustive-cuda/$(cat exhaustive-cuda/current)/results"`. Work in a fresh checkout because this writes models. The builder folds the affine map into the coefficients and intercept. Ties use the lexically first block string. Regenerate the API manifest with `python "$S/freeze_api.py"` before staging. The 52-configuration models belong to the historical comparison.
