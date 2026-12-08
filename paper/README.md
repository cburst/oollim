# Manuscript editions — December public-data validation update

- `oollim-arxiv.tex/pdf`: single-column paper with all appendices embedded.
- `oollim-interspeech.tex/pdf`: two-column paper; all main content, the main table, and disclosure fit within four pages. References follow the main text.
- `oollim-interspeech-supplementary.tex/pdf`: complete original family comparisons, paired contrasts, public development results, label rubrics, representation ablations, environment, and rater details, plus the new layer comparison.
- `main.tex/pdf`: mirror of the Interspeech edition. `supplementary.tex/pdf`: mirror of the Interspeech supplement.

The five scoring rules are 1G-S, 1G-AMAE, 5G-AMAE, 3RB-C, and 3RB-A. Their definitions and grids are unchanged. The layer comparison adds 35 intermediate-representation accuracy heads and 35 intermediate-representation fluency heads, preserving all original heads. Prosody is unchanged. The main table selects descriptive leaders and ties within .001 across 70 accuracy, 70 fluency, and 35 prosody configurations for Spearman, QWK, and MAE. All use the same 305 recordings and matched two-rater references. Higher correlation/QWK and lower MAE are better.

The current-leaders profile retains final-layer 1G-S-koreanocean accuracy, uses intermediate-layer 3RB-C-aesopocean fluency, and retains final-layer 5G-AMAE-koreanocean prosody. These are numerical-agreement choices rather than a claim that one model wins every metric. Private ratings were not used for fitting, hyperparameter tuning, or calibration; choosing a profile after reviewing external results is separately disclosed.

Original final-layer paired comparisons retain 1,200,000 draws per seed (42 and 2026), correcting 510 contrasts. The additional layer comparison uses 20,000 paired draws, seed 42, correcting 12 contrasts. New fluency QWK exceeds the human point estimate, but its adjusted difference interval narrowly includes zero. The corresponding correlation advantage and QWK improvement over the prior fluency representation have positive adjusted intervals. The complete 156-comparison encoder screen, public family comparisons, 210 new-head public-development metrics, and 140 external final/intermediate results are included in the supplement and aggregate release. Full-precision layer aggregates and public-development comparisons are in `../results/layer-release-v1/`. No recording-level private data or identifiers are included.

To regenerate the current main table from public aggregates:

```bash
python -m reproduce.layer_leader_tables --output output/layer-leaders
```

`evaluation/layer-release/summarize.py` and `paired.py` document the calculations; recomputing statistics requires authorized access to the private row-level archives. The public aggregates reproduce the printed tables but cannot independently reproduce the underlying human evaluation.

Compile each named source with pdfLaTeX twice or latexmk. Sources embed tables and references; Interspeech also requires the included unmodified `Interspeech.cls`. These named-author drafts are not anonymized submissions. Neither fonts nor template margins were reduced to achieve the page limit.

## December contribution update

Appendix I, **Contributor-led public-data validation**, documents the six preserved contributor PRs, their earlier-version scope, the official-test/exposure analysis, runtime equivalence and memory measurements, reference coverage, pause features, segment scoring, and rater/age findings. All appendices A–I are named in the main text. The external-results table and all private-evaluation statistics are unchanged. Current-profile age analysis and full segment coverage remain follow-up work; no unperformed experiment is reported as completed.

The older 22.52-GiB capacity trace remains identified in Appendix E; the newer 5.8–6.0-GiB results in Appendix I use a different host/configuration and do not replace that measurement. No change to released scoring weights or new installer is required for this documentation/research update.
