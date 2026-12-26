# *oollim* 0.6.0 manuscripts

[Combined preprint](oollim-arxiv.pdf) and [standalone LaTeX](oollim-arxiv.tex) follow the earlier arXiv edition. The main text reports public selection and Stella passage assessment. Appendices include all 21 profiles, controlled omissions, whole and sentence comparisons, local recalibration and paired bootstrap results. These local drafts have not been submitted.

Compile with `latexmk -pdf oollim-arxiv.tex`. Use the same command on `oollim-interspeech.tex` and `oollim-interspeech-supplementary.tex` for the conference layout. The conference sources include study-v2, appendix-v2 and references-v2. The main and supplementary files mirror those editions.

- [Full ranked ablation](../results/exhaustive/full-ablation.csv)
- [Development data dictionary](../results/exhaustive/README.md)
- [Stella comparisons](../results/stella-060/)
- The older ablation-corpus-results.csv is a historical subset. Use the full table for 0.6.0.
