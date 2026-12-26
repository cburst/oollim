# Oollim 0.6.0

The [leader register](../results/exhaustive/LEADERS.md) freezes seven training subsets in three modes. Selection used public speech corpora only. The 0.6.0 whole-recording API reports 63 scores from a shared set of encoder activations. Training-derived calibration is already embedded. The release includes no ICNALE-specific fit. Keep any later ICNALE calibration separate under 0.6.1.

## External evaluation

Use the research environment with NumPy, SciPy and imageio-ffmpeg. The client expects the local study layout described by the arguments in [run_families.py](../experiments/scalar-v2/run_families.py). It reads stella305.csv and stella/ under Downloads, the matched/ audio and transcripts, data5.csv and the hash-verified assignment in master/speechace_exchange. No participant files or bearer tokens ship with the checkout.

Run the client without --send to audit files. Set OOLLIM_RESEARCH_HOST to the server's private Tailnet IP, or use loopback. The --send option requires the staged 0.6.0 service and a private --token-file or Downloads/client-token. CUDA uses port 8792 and --cpu uses 8782. The client checks release, device and bundle hashes before submission. Use --corpus stella or --corpus icnale to separate runs. By default Stella runs first. Restart with the same arguments to resume identical successful inputs.

Results under Downloads/master/oollim-0.6.0 include per-recording scores, review files and summaries. Stella uses a rotating two-rater reference. ICNALE reports rank association with ordered proficiency bands after flagged exclusions. This is a different criterion. Keep repeated speakers together in any subsequent training or inference on uncertainty. Preserve 0.6.0 outputs before fitting any later mapping.

## Fresh whole and sentence runs

The dedicated 0.6.0 validation launchers use `--units --fresh --send` with a single corpus. Unlike the legacy whole-only client, every invocation starts a new run, moves prior outputs to previous/ and never reads old Oollim scores. Use --units without --send or --fresh for an input audit. Supply --op with a local Stella CSV containing row, unit (whole or sN), accuracy, fluency and prosody, or the ICNALE pair-check export. Private data must remain outside the repo.

The runner checks 1,216 Stella clip hashes against study-sentences.json and 15,890 ICNALE clips against the frozen plan. It stores whole and individual clip responses separately. Each recording gets an arithmetic mean of available assigned clips with used, assigned and partial indicators. Rows 33, 85, 108 and 117 of Stella start at sentence 2. An unscorable unit contributes no score. The 50/50 ensemble uses unrounded predictions on the 100-point scale, paired within each recording and unit before averaging. Only matching OpenPronounce units contribute. Whole and sentence comparisons are descriptive, and the same recording can contribute to both. Review the exclusion flags and coverage before interpreting correlations.
