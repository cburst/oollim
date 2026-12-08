## Protocol for comparing the released attention path against this module's A1

Recorded 4 December 2026, before any figure of this comparison is read. It adds
a measurement and changes no arm, no margin and no decision rule of amendment 3.

### Why the comparison exists

Release 0.5 ships an attention option of its own, `oollim_app/attention_runtime.py`,
and amendment 11 records that this module's equivalence is evidence about this
module's patch and does not transfer to it. The release's own validation says the
same thing from the other side, in its words: "These checks establish numerical
preservation on the tested inputs, not corpus-wide statistical equivalence." The
tested inputs are two, the 8.21 s public fixture and a 120 s repeated-speech
stress input, on two systems. This reads 2,500 real recordings instead.

### The two paths are not two spellings of one arithmetic

Read from the two sources before running anything.

| | this module's A1 | the release's runtime |
|---|---|---|
| plain `MultiHeadedAttention` with a `use_sdpa` flag | sets the flag, so **upstream's own** SDPA runs | binds **its own** forward over it |
| plain `MultiHeadedAttention` without the flag | binds **this module's** `_sdpa_forward` | binds **its own** forward |
| the two relative-position classes | **refuses**, by design, because their forward would ignore the flag and the option would look applied while the maps were still materialized | patches them, computing the relative bias by hand and passing it to SDPA as a float mask |

So on the phonetic encoder the comparison is upstream's SDPA against the
release's, and on the speech encoder it is this module's against the release's.
Those are different questions in one run and the report keeps them apart.

**Both report 38 instances, and that agreement has a cause worth stating.** The
extraction record of the A1 training pass reports `patched: 38`, `refused: 0`
over 89,300 attention forwards, and A1 raises rather than skipping when it meets
a relative-position instance. So all 38 patched instances in these models are
plain, the release's relative-position branch never fires on this corpus, and the
agreement in the count is not evidence that the two cover the same classes in
general.

### What is predicted, written down before the run

1. **The XLS-R block differs by exactly zero.** It is a transformers Wav2Vec2
   model and neither path touches it. This is the control, and it is the same
   block the A1 pass already checks against the store every 200 recordings. A
   non-zero difference here means the harness is wrong, not the release.
2. **The PhoneticXeus block is where a difference is most likely**, because that
   is the only block where the two run genuinely different SDPA implementations
   rather than one implementation reached two ways.
3. **The XEUS block may differ at the scale the release reports**, around 1e-06
   on the 0 to 10 score scale, since both bind a hand-written forward there.
4. **The difference grows with duration.** The release's own two points go from
   0.66 per cent of its acceptance threshold at 8.21 s to 13.1 per cent at 120 s.
   This corpus holds 832 recordings over 5 s, 79 over 10 s and one of 20.41 s, so
   the test is whether the trend is visible inside the corpus's own range.

A prediction that fails is reported as a failed prediction and not quietly
dropped.

### What is read

- Feature level: the largest absolute difference per block, per recording, over
  the 6,161 columns, and the distribution of it, not only the maximum.
- Prediction level: the three constructs on the 0 to 10 scale, per recording,
  against the release's acceptance threshold of 0.0001.
- Localization: by block, by construct, and against duration, which is read from
  the audio as `len(waveform)/16000` and not from the frame grid, following the
  correction of 4 December in the g2p module.
- A NaN or an infinity anywhere is a refusal and not a row. The release's
  relative-position branch passes a float mask built with `masked_fill(-inf)`,
  which on a fully masked row is a known way for SDPA to return NaN. That branch
  is not expected to fire here, by the cause given above, and the check is
  written anyway because an expectation is not a measurement.

### How it is run and what it is not

One pass of the release's runtime over the 2,500 training recordings, four CPU
threads, with `--not-a-measurement` and a reason, because the machine is shared
with another project. This module's side is already extracted, 8,376.1 s at
3.55 s per utterance, so no second pass of it is needed.

**No timing or memory figure comes out of this.** The comparison is of numbers,
on a shared machine, and amendment 8 confines cost measurement to a quiet one.

## Amendment, written before the comparison was read

Four things were established after the predictions above were committed and
before any difference between the two stores was computed. They are recorded
here because a condition discovered after a figure is an excuse, and a condition
recorded before it is a method.

### The conditions of the two passes are matched, and the control depends on it

A reader raised the right objection against prediction 1. "The XLS-R block
differs by exactly zero" is a claim about floating point reproducibility, not
only about which code ran. Addition is not associative, intra-op parallelism
splits reductions across threads, and a different thread count can therefore
change the last bits of a sum without anything being wrong. A control that
asserts exact zero has to hold the conditions fixed or it is asserting nothing.

So the conditions were read off the baseline pass record rather than assumed:
threads 4, interop threads 4, OMP_NUM_THREADS 4, torch 2.11.0+cu130, Python
3.11.15, E1 installed, verify-once on, trim on, the persistent path, the same
manifest of 2,500 recordings, the same reference store and the same checked
block. The release pass was launched with every one of those matched. The card
of this module carries the same list.

The graphics card is not in use by either pass. nvidia-smi lists no compute
process, and the open nvidia descriptors are the driver that torch initializes
because a card is present. This matters twice: the control is a CPU control, and
the card belongs to another project on this machine.

### The pass record does not name the device, which is a gap and not a finding

`options.environment()` carries Python, torch, three thread counts, whether CUDA
is available, the memory cap and the cgroup limit. Its docstring says it holds
"what has to travel with any cost figure for it to mean anything", and it does
not name the device the tensors ran on. The extractor configuration asks for
`"device": "mps"`, which is Apple Metal and absent from this machine, so a run
here resolves to something else and the record does not say what. No figure in
this comparison depends on it, because both passes are on the same machine
through the same configuration. It is written down because the standing rule of
this project is that no figure from this machine shares a table with one from the
old machine, and a record that cannot name the device cannot enforce that rule.

### The instance count is the same under the same conditions

The smoke test of the release path reported 114 instances patched, and the long
A1 passes report 38. That looked like the count difference these predictions
anticipate, and it was nearly written down as one. It is not. Run under the same
three recording conditions, this module's patch also reports 114, with
already_patched 114, refused 0 and models_walked 12, while the long persistent
passes walk 4 models and hold them across calls. The two numbers describe two
settings, not two implementations, and reading one against the other is the error
this project refuses in its own tables.

What the matched comparison says is that both implementations reach the same 114
instances and both report refused 0. The branch where the two genuinely differ,
relative-position attention, does not occur on this corpus, so the difference
between them has to be read in the features and cannot be read in a count.

### The cache could have manufactured a difference of zero

The cache key held the option and not the implementation, and A1 is now
applicable two ways out of one file, so both passes produced the same key.
Pointing both at one cache would have mixed the two sets of vectors and the
comparison would have read zero everywhere: equivalence proved by comparing a
set against itself. The key now carries the implementation and refuses the
collision by name. The two passes of this comparison use separate caches.

### The release store was encoded on two hosts, and that was tested rather than argued

The release pass was interrupted at 2403 of 2500 by a card swap and finished on
the other host. Its first 2403 vectors were encoded on the machine with an RTX
5060 Ti and 23.37 GiB of memory, digest 82f98147, and the last 97 on the machine
with a GTX 1660 SUPER and 15.52 GiB, digest 6f52df75, which is the host every
other figure in this project comes from. The provenance of the pass records the
split itself, as `taken_from_the_cache` 2403 beside `extracted_in_this_run` 97.

A store assembled on two hosts can carry a difference that came from the host,
and this comparison attributes differences to an implementation. So the test was
run rather than reasoned: six of the recordings encoded on the first host were
encoded again on the second, with the same flags and a separate cache, and the
vectors were compared bit for bit by `contrib/X2/host_split_check.py`, whose
prediction of identical bits was committed before the probe was read.

Result: 6 of 6 identical, 0 differing. The check refuses a pair whose audio
digests differ, so a difference could not have been the corpus, and its
self-check plants a one bit change that reads 5.551e-17 and is reported rather
than passed. The same conclusion arrived independently from the other project on
this machine, whose networks reproduced a September file field for field on this
same card after the swap.

The probe tests the six recordings it was given, which are the first six of the
pass and are short. A difference that appeared only on long recordings, or only
in one block, would need a sample chosen for that, and this does not rule it out.
