## Amendment 1, 10 November 2026

Recorded before any X2 measurement. It changes option A5, adds option A6 and renames the optional compact encoders to A7. Options A0 to A4 are unchanged.

### A5, windows chosen by X13

- The sweep over window lengths moves to X13, which chooses a window per construct by cross-validation on training data.
- A5 measures the cost of the X13 choice: peak resident memory with the E1 harness at 15 to 120 s, time per minute of audio with four threads, and the agreement already reported by X13. If X13 selects the full recording for a construct, A5 reports no change for it.
- With independent chunks, peak memory is bounded by the window length and does not grow with the recording. With the attention mask of X13, it still grows with the recording, and the table says which arm was measured.

### A6, scoring on a 6 GiB GPU

- Device: GTX 1660 SUPER with 6 GiB (Turing, fp16 supported, no bf16, no FlashAttention 2), CUDA as installed on the measuring machine and recorded with the results.
- Configurations: fp32 at 15, 30, 45, 60, 75 and 90 s, and fp16 at 15 to 120 s in steps of 15 s. Encoder weights and activations use the stated precision. Waveform normalization, pooling, phone diagnostics and the ridge heads run in fp32. One encoder is loaded at a time, as in the release.
- Memory: `torch.cuda.max_memory_allocated` per encoder, plus the device peak reported by the driver, which includes the CUDA context. A configuration fits if it completes without an out-of-memory error, and the device peak is reported next to the 6 GiB capacity.
- Agreement with CPU: the released heads score the GPU features of the fixed E1 recordings and of the 500 development utterances. Acceptance, stated before the run: no non-finite value, a maximum absolute score difference from CPU fp32 of at most 0.01 on the 0 to 10 scale for fp32 and at most 0.05 for fp16, and an absolute change in development Spearman correlation of at most .001 for every construct. The mean absolute difference is reported as well.
- Time per minute of audio on the GPU is reported next to the CPU time of A0.
- A6 can be combined with A1, and the combination is reported separately.

### A7, compact encoders (optional)

The compact encoders formerly listed as an optional sixth option are now A7, unchanged.
