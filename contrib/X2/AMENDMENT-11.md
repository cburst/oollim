## Amendment 11, 4 December 2026

Recorded after the release shipped an attention option of its own and before this
module compares the two. It changes no arm, no measure, no margin and no decision
rule. It fixes what this module may claim about the released implementation.

### The release ships A1 by a different mechanism

Version 0.5 of the release carries `oollim_app/attention_runtime.py`, a scoped
inference SDPA for the two pinned ESPnet attention implementations, written
upstream. This module's A1 is a run-time patch installed by
`contrib/X2/extract_option.py`. They are two implementations of one idea and not
one implementation, so **the equivalence this module measured is evidence about
this module's patch and does not transfer to the release path by itself.**

That matters because the equivalence is strong. A1 is equivalent to A0 in all 81
cells of amendment 3, the only option of the eight read this week that is, with a
largest absolute difference of 1.680e-06 against a smallest margin of 0.01. It
would be easy to let that figure stand for the released code. It does not.

### What the two mechanisms have in common, measured

They intervene on the **same 38 attention instances**. The release's validation
reports "all 38 intended attention instances ran through SDPA" on Apple Silicon
and "all 38 attention calls covered" on Windows. The extraction record of this
module's A1 pass over the training partition reports `patched: 38`,
`models_walked: 4`, `refused: 0`, over 89,300 attention forwards.

So the two differ in arithmetic and agree in surface. That makes the comparison
owed below a sharper test than it would otherwise be: it compares two
implementations of the same intervention over an identical set of modules, rather
than two interventions that might not even reach the same places.

### What the release's own parity covers, in full

From `docs/RELEASE-0.4.1.md`, and the file `oollim_app/attention_runtime.py` is
unchanged between tag 0.4.1 and the 0.5 main, blob `438d7937f` in both, so the
validation below exercises the code that 0.5 ships.

| system | input | largest difference on the 0 to 10 scale | share of the 0.0001 threshold |
|---|---|---|---|
| Apple Silicon | the 8.21 s public SpeechOcean fixture | 0.000000662 | 0.66 per cent |
| Apple Silicon | a 120 s repeated-speech stress input | 0.0000131 | 13.1 per cent |
| Windows Server 2022 | the 8.21 s public fixture | 0.000001602 | 1.60 per cent |

Two inputs, one real and short and one artificial and long, on two systems, with
126 head outputs on the fixture and sentence and word changes below 0.0000032.

**The release says in its own words what this is not**: "These checks establish
numerical preservation on the tested inputs, not corpus-wide statistical
equivalence." This amendment takes that sentence at face value and does not argue
with it.

### The observation this module adds

**The difference grows with duration, and that is the argument for the
comparison.** From 8.21 s to 120 s on the same system the largest difference goes
from 0.000000662 to 0.0000131, a factor of about twenty, while the input grows by
a factor of about fifteen. Both figures pass, and the longer one uses 13.1 per
cent of the acceptance threshold against 0.66 per cent for the shorter.

Nothing here extrapolates that trend. Two points do not establish a law, the
120 s input is repeated speech rather than real long speech, and a factor of
twenty on a quantity at 1.3e-05 is still four orders below the scores it
perturbs. The point is narrower and it is about where to look: the quantity is
not flat in duration, this corpus has 832 recordings over 5 s and one of 20.41 s
by the measurement in this module's card, and a check on two inputs cannot say
what 2,500 real recordings do.

### What is owed

A comparison of the released path against this module's patch, prediction by
prediction, over the 2,500 training recordings. The features for this module's
side are extracted and recorded, 8,376.1 s at 3.55 s per utterance, so the cost
is one pass of the released runtime over the same recordings, about 2 h 20 on
four CPU threads, and minutes to compare. No GPU.

Until that is read, this module's statements about the release's attention option
are confined to what the table above says, which is numerical preservation on two
inputs and two systems.

### Read at 14:57 on 5 December 2026

It is in `results/sdpa-compare-2026-12-05/`. **The two implementations produce
identical features over all 2,500 recordings**: every block and every construct
differs by exactly zero, and the two feature stores are byte for byte identical,
which was checked against `numpy.savez` being deterministic rather than assumed.

Three of the four predictions this protocol committed failed. The XLS-R control
holds. The PhoneticXeus block, named as where a difference was most likely, is
zero. The XEUS block, where a difference around 1e-06 was allowed for, is zero.
And the difference does not grow with duration, because there is no difference:
every duration band reads zero, the one recording over 20 s included.

The cause is worth stating because it is not what the predictions assumed. On
the plain `MultiHeadedAttention` instances, which is all 38 this corpus reaches,
both paths end in the same `scaled_dot_product_attention` call with the same
arguments. The predictions were about which code runs. The answer is about what
that code computes, and these are two routes to one arithmetic rather than two
implementations.

So this module's statements about the release's attention option are no longer
confined to two inputs, for **plain attention on this corpus**. The release's
relative-position branch never fires here, 38 patched and 0 refused over 89,300
forwards, so that branch is untested by this reading and is the one place a
difference could still live.
