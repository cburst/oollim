# X2 protocol, target and arms recorded before any measurement

Date recorded: 10 November 2026.
Base commit: `31318b5833c2d7b6ab2b86a4ad4a1b1b4e1dbd5c` of `cburst/oollim`,
with the E1 change applied on `essential/memory-leak`.

Erratum, 11 November 2026, recorded before any measurement of this module: the full base commit is `31318b5fb91e50b69dc4283f7ac506b58cbaa890`, the upstream `main`. The 40-character value above was written in error and resolves to no object. The base was always the upstream `main` at `31318b5`, which is the merge base of this branch.

This protocol is fixed before any option has been measured and before any head
has been refitted. The target and the arms below
are fixed as of the date above.

## Target, recorded before the measurements

Score a 120 second recording on CPU within 8 GB of memory, with a change in
Spearman correlation of at most 0.01. The GPU may only make an option faster.
Each arm runs entirely on one device, never split across devices.

## Order of work

The arms are taken in order of expected return for the effort: A2, A4, A1,
then A3 and A5.

## Arms

A0. The release with E1 applied. This is the baseline for every measure.

A1. Scaled dot-product attention at inference, so the attention probabilities
are never materialized. Applied by a run-time patch in a separate module,
`contrib/X2/attention.py`. No file that carries a provenance hash is edited.

- PhoneticXeus. Set `use_sdpa=True` on the `MultiHeadedAttention` instances
  after the model is loaded. The path already exists in the vendored class, as
  `forward` tests `getattr(self, "use_sdpa", False)`, but the constructor never
  turns it on and no configuration passes it.
- XEUS. An equivalent scaled dot-product forward for the attention of the
  pinned ESPnet fork.
- Acceptance. A score change of at most 0.01 on the 0 to 10 scale and a
  Spearman change of at most 0.001 on the development utterances, with the
  heads unchanged.
- Expectation. About 3 GiB per encoder at 120 s.

A2. XEUS alone per construct, and XEUS plus IPA for accuracy, with the
`speechocean` family refitted on the X4 features.

A3. Dynamic int8 quantization of the `Linear` layers, through fbgemm on AVX2.
Checked on this machine before recording: `torch.ao.quantization.quantize_dynamic`
is present in torch 2.11.0, and `fbgemm` is among
`torch.backends.quantized.supported_engines`, together with `qnnpack`,
`onednn` and `x86`. The torchao weight-only fallback is therefore not needed
and torchao is not installed. The heads are refitted on the quantized
features.

A4. One intermediate layer L, chosen on the development utterances from the
per-layer features that the X4 extraction pass saves. No new extraction pass
is needed.

A5. Fixed windows of 5, 10 and 20 s with exact aggregation, carrying the
count, the sum and the sum of squares so the pooled mean and standard
deviation are exact rather than approximated, and the heads refitted.

## Measures

- Peak resident memory through the E1 harness, for durations from 15 to 120 s.
- Time per minute of audio with four threads.
- Disk footprint and load time.
- Spearman correlation on the SpeechOcean762 development utterances.
- Pearson and Spearman correlation once on the official test partition,
  through the pipeline of module X4 and under its coverage rule and its
  PhoneticXeus exposure caveat.

## Deviations

Any departure from this protocol is to be recorded in this file, in a later
commit, with the reason and the date.

## A3 quantization paths

Recorded before any quantization is measured.

In torch 2.11.0 `torch.ao.quantization.quantize_dynamic` still exists but is
marked deprecated. Verified on this machine: the function carries a
`@typing_extensions.deprecated(DEPRECATION_WARNING)` decorator in
`torch/ao/quantization/quantize.py` of the installed wheel, and the exported
name is a wrapper. The release documentation directs users to torchao instead.

Arm A3 therefore measures two paths and reports them separately:

- path a, `quantize_dynamic` over `nn.Linear` with the fbgemm engine
- path b, torchao 0.18.0, with `quantize_(model, Int8DynamicActivationInt8WeightConfig())`
  and with `Int8WeightOnlyConfig()`

Only `nn.Linear` layers are quantized. The convolutional front end stays in
float32.

Processor instruction set, recorded before the runs. `lscpu` on this machine
reports `avx` and `avx2` and no VNNI of any kind. Neither `avx512_vnni` nor
`avx_vnni` is present, which is expected for the Intel Core i5-10400F. Integer
dot products therefore run without VNNI acceleration, so `reduce_range` may
matter for accuracy and is recorded with each result.

Installing torchao in the virtual environment waits for permission to execute,
so the availability of version 0.18.0 and of those two configuration classes is
not verified here.
