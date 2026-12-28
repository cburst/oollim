# oollim 0.6.0 papers

Each article contains its own text, tables and references. The arXiv source also contains all appendices. Upload oollim-arxiv.tex alone for arXiv.

Compile with pdfLaTeX twice or use latexmk -pdf on the chosen file. Keep Interspeech.cls next to main.tex for the conference paper.

- oollim-arxiv.tex and PDF contain the full article.
- main.tex and PDF contain the Interspeech submission.
- supplementary.tex and PDF contain the separate supplement.
- oollim-interspeech and oollim-interspeech-supplementary are identical copies of main and supplementary.
- SpeechOcean762.csv contains the 48 test comparisons.
- ablation-corpus-results.csv contains 945 data rows.

The source-parts folder preserves the original shared TeX fragments for reference. Edits to these fragments do not propagate to the standalone articles.
