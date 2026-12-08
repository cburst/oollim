## Amendment 1, 10 November 2026

Recorded before any X7 analysis is run.

- X7b, the blank-free uncertainty diagnostics for accuracy, moves to X14 as analysis D3 (D3a for non-blank frames, D3c for speech frames of detector D1). X14 owns every change to the accuracy phone diagnostics, so the block has one owner in the combined evaluation.
- X7 keeps the pause and rate block for fluency and prosody, with P_ref as the primary version on the test partition and P_px as the secondary version, as specified before.
- Detector D1 is unchanged. X13 (silence boundaries) and X14 (D3c) reuse its output.
- The card loses the sentence on the second variant and lists `contrib/X7/uncertainty.py` as moved to `contrib/X14/diagnostics.py`.
