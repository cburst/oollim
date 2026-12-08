## Amendment 13, 5 December 2026

Recorded before the official test partition is read for A3 and before any figure
of such a reading exists. It adds no arm, no measure and no margin, and it
changes no decision rule. It fixes the method for the one reading amendment 3
still owes, and two things amendment 2 left underdetermined about the family its
confirmatory test is adjusted over.

### Why it is needed now

Amendment 3, line 45: the official test partition evaluates every option once,
with the same equivalence tests, as confirmation, and a test result does not
change the choice. `results/TEST-READINGS-NOTE.md` is the account of which
readings are spent. Against the records of 5 December it stands as:

| option | state |
|---|---|
| A0 | read, and not by this module: it is the X4 store |
| A1 | **read**, 4 December, `results/equivalence-a1-2026-12-04/` |
| A2 | **read**, 4 December, `results/test-reading-2026-12-04/` |
| A4 | **read**, 4 December, `results/test-reading-2026-12-04/` |
| A5, 5 s and 10 s | read, `results/a5-test-reading/` and `results/a5-test-equivalence/` |
| A5, 20 s | declined by amendment 7 |
| A6, alone and with A1 | not run, and not blocked: see the deviations below |
| A7 | not run: amendment 10 records that it has no specification |
| **A3** | **owed, and this amendment is its method** |

So A3 is the last reading this module owes, and amendment 2's confirmatory
family cannot be computed until it is taken, because that family is adjusted
over the options that were run and A3 is named in it.

### A3's reading, fixed here

- **The mechanism is A1's.** A3's features do not exist on the test side, so the
  reading is a pass over the test rows with A3 installed, and then the option's
  store carried through `x4_cache_adapter.py` into the same harness the baseline
  used. The baseline side is not re-extracted: the X4 store is the A0 of this
  module, which the card records and `results/a0-identity/identity-test.json`
  checked on ten test recordings chosen by a rule fixed before any figure was
  read.
- **The install order is not free**: option, then `build_scorer`, then
  `persistent.install()`, as `pass_by_encoder.install_option_for` applies it. A3
  is a global forward pre-hook, so a scorer built before it is never reached.
- **The control is the installer receipt and not a block comparison.**
  `UNTOUCHED_BY` gives A3 an empty tuple because it replaces every linear layer,
  567 of them, so no block is left intact to compare against the release store.
  The reading is refused if `option_instances_touched` is zero, and the
  `vector_sha256` of the new store is compared against the existing A3 record.
  That control is stronger than a block comparison, because it covers the whole
  vector instead of the blocks an option happens to leave alone.
- **The tests are amendment 3's**, unchanged: the same measures, the same
  margins, the same groups, the paired speaker bootstrap of 2,000 draws at
  seed 42.
- **It is confirmation and it reopens nothing.** A3 is rejected, and the
  rejection rests on the acceptance rule, which is a score margin on the
  development utterances; failing one half of that rule is enough. A reading
  that showed A3 equivalent on the test partition would be reported as what it
  is, a disagreement between partitions, and would not make A3 eligible.
- **No figure of this reading shares a table with a figure of memory or of
  time**, which belong to a host. This reading is not a cost measurement.

### The conditions the pass runs under

- CPU with four threads, which is the thread count notes C9 and C10 record for
  the store, so the vectors are comparable with it.
- Under `systemd-run --user --scope -p MemoryMax=11G -p MemorySwapMax=0`, **both
  halves always**, which is the rule amendment 9's companion failure fixed: with
  swap permitted a peak is a lower bound and not a peak.
- **No figure of time is taken from it.** The machine is shared with another
  job on it, and a time read on a shared machine is not a measurement of anything.
  A confirmation reading needs correlations, not seconds.
- **The memory this pass needs is not the 120 s rung.** That rung exists because
  the target of this module is scoring 120 s of audio, and no recording of the
  corpus is near it: the longest is 20.41 s, the median 3.53 s and the 99th
  percentile 11.12 s. A3's ladder reads 6.073 to 6.172 GiB at 15 s and 6.131 to
  6.200 at 30 s over five replicates. No peak of a pass over a whole partition
  has ever been measured in this module, which measures one recording per
  process, and none is claimed from this one.

### The confirmatory family of amendment 2, fixed here

Amendment 2 fixes the statistic as the change in the **age** CSD coefficient
against A0 on the official test partition, ΔCSD = CSD(option) − CSD(A0), with a
paired speaker bootstrap in which each draw resamples the same speakers for both
options, and "a Holm adjustment over the options that were run". An interval
that includes zero is reported as inconclusive. A1 and A6 are outside that
family by line 31 and are reported descriptively.

Two things that sentence does not settle:

1. **The statistic exists once per construct**, three times per option, and
   amendment 2 names no collapse across constructs. So "over the options" does
   not say whether the family is the options within one construct, or the
   options and the constructs together.
2. **A5 contributes more than one cell per construct**: two windows read, by two
   arms, by the five score definitions of the module. Amendment 7 fixes the
   refit arm as primary and the released-heads arm as a declared sensitivity.

Fixed here:

- **Three families, one per construct.** The adjustment is within a construct,
  because every measure of this module is reported per construct and the three
  constructs are three questions rather than three measurements of one.
- **The family of a construct is every cell for which a primary ΔCSD was
  computed.** A2, A3 and A4 contribute one cell each. A5 contributes ten, two
  windows by its five score definitions, because Holm adjusts over the tests
  that were performed and picking one of five after the figures exist would be a
  selection on the partition. So each family holds **13 tests** once A3 is
  read.
- **The released-heads arm of A5 is not in any family.** Amendment 7 declares it
  a sensitivity and never the headline, and a sensitivity that entered the
  adjustment would widen the interval of every other option on the strength of a
  reading the module does not headline.
- **The family is computed once, after the last member that will be run has been
  read**, which is A3. Until then every ΔCSD this module has reported is
  **unadjusted**, and a document that quotes one has to say so.

### Why this may be fixed now, when some of its members are already read

Choosing a family size after some of its intervals are known could favour a
result, and here it cannot, which is measured rather than asserted.

**66 age ΔCSD cells have been read on the test partition**, 3 for A2, 3 for A4
and 60 for A5, over its twenty cells, and **not one of their unadjusted intervals
excludes zero**. The largest movement among them is 0.0842, for A4 on fluency,
with an interval from −0.1131 to 0.1195. Every one of the 66 is therefore
already inconclusive under amendment 2's own rule, and a Holm adjustment only
widens an interval. So no choice of family changes any outcome already reported,
whether it holds 4 tests or 13 or all 66. The only option whose adjusted
interval this choice can affect is A3, and A3 is unread.

`results/test-reading-2026-12-04/check_csd_family.py` derives those counts from
the records and refuses this amendment if any of them stops being true.

### What this does not do

- It does not make A3 eligible, and it does not reopen the rejection. The
  rejection is a score margin on the development utterances.
- It does not touch A1's eligibility or the default profile.
- It reads nothing and fixes no figure. It is written before the pass so that
  the method is not a method chosen after a number exists.

### Deviations recorded, 5 December 2026

The table above read **"A6, alone and with A1: blocked by the device clause of amendment 1"** when this amendment was written, and that row is superseded. The clause names a GTX 1660 SUPER with 6 GiB and the card was swapped back on 4 December 2026, which `results/HOST-2026-12-05.json` records with the digest of 18 November reproduced. So the clause is satisfied and A6 is unrun rather than blocked. This changes nothing in this amendment: A6 is outside the confirmatory family by amendment 2 line 31 and reported descriptively, so the family of 13 tests is the same whether A6 runs or not.

The pass this amendment is the method for ran under conditions that differ from
the ones fixed above. They are recorded here rather than absorbed, and the
amendment's text above is left as it was written.

**The ceiling was 8G and not 11G.** The driver refuses to start when what the
machine has available is below the ceiling plus a margin of 1.5 GiB, because the
ceiling cannot threaten the other job on this machine unless the machine is
already short. At 11:17 MemAvailable was 9.61 GiB, so 9G was refused, and the
pass ran at 8G with `MemorySwapMax=0`, both halves as the rule requires. Why this
cannot reach the product: a ceiling either kills the process or is invisible to
it, so the only thing it can change is whether the pass finishes. The pass
finished, and the running control below reports the features unchanged across
it. No figure of memory is taken from the pass, as the amendment already states.

**The route of the persistent path is new.** The amendment fixes the control as
the installer receipt, which it remains, and says nothing about how the pass is
run. The first attempt ran per call, because `extract_option.py` refuses
`--persistent` without a running re-check and the only route it had was a
bitwise comparison of the blocks the option leaves untouched, of which A3 leaves
none. Per call measured 52.4 s a recording over 13 recordings, which is 36.4 h
for 2,500 (**both figures are withdrawn**, see the correction of 13:50 below:
they have no record and the reason that survives is that every recording
rebuilds four encoders and re-quantizes 567 layers). So the runner gained a second route, `--recheck-first-every N`: the first
recording of the pass is extracted again by the same held scorer every N
recordings and has to come back bit for bit. On 30 recordings it reported a
difference of exactly zero at positions 1, 11, 21 and 30, and the pass runs with
N of 50. Its limit is that it cannot see a difference constant from the second
call onward, which is the persistent-against-per-call question and is what
`results/persistent-identity-by-option/identity-A3.json` measures, over twenty
recordings with a one bit probe that detected.

**No figure of time comes out of either reading.** The 52.4 s, now withdrawn,
and the rate of the persistent smoke are scheduling estimates read on a machine
another job is working on, and they are written here as the reason for a
decision about how to run a job, not as a measurement of either path. The
card's per-call figure of 73.3 per cent is unaffected and is not restated by
them.

### CORRECTED at 13:38 on 5 December 2026: two things this amendment got wrong about its own reading

The test pass it fixes has run. 2,500 rows, 0 failures, the installer receipt
reporting 567 of 567 linear layers replaced across 3 modules, and 51 running
re-checks of the first recording at every 50th call and at the end, every one of
them bit for bit identical, largest absolute difference 0.000e+00. The record is
`extract-A3.json` beside the features. Running it showed two defects in this
amendment.

**The digest control has nothing to compare against.** This amendment says "the
`vector_sha256` of the new store is compared against the existing A3 record".
There is no existing A3 record covering any row of the test partition. Every
per-recording A3 digest this module holds is in the four ladder records of
`results/a1a3-redo/`, labelled by duration rather than by recording, and the
only other A3 pass is the one over `results/dev50-manifest.json`, which shares
no recording with the test partition by construction, since the module refuses
an overlap. So the clause is unsatisfiable as written, not failed.

What stands in its place is the control this same amendment introduced for this
exact reason: the running re-check, 51 of them over 2,500 calls, which compares
the whole vector rather than the blocks an option leaves alone and which the
dev50 pass could not have provided. What links the two passes without a shared
recording is the extractor: both carry
`extractor_sha256 c819c6af0cbff5ef591168580e2cdec02345d596cfd43f65c99c3f72cbfa71ee`.
A future amendment that wants a cross-pass digest comparison on this option has
to ask for a shared recording first.

**The reading needs two passes and this amendment described one.** It says "the
baseline side is not re-extracted: the X4 store is the A0 of this module", which
is true of the baseline arm of the paired comparison and says nothing about the
side the scorer is fit on. The reading fits on the train partition and predicts
on the test partition, and it has to fit on features produced the way the ones
it predicts on were produced. The A1 reading of 4 December did exactly that: its
train manifest is `x2-products/a1-test-reading/cache-train/manifest.json`, whose
`features_sha256` is `3c173bf42f6eb113...` against the X4 store's
`d30d35164f91e7be...`, adapted from `a1-train-2026-12-04/features-A1.npz`. So
A3 owes a train pass too, over the 2,500 rows of
`work/X4/train-features/manifest.json`, and it is running as this is written.
The cost of A3's reading is therefore two passes of about an hour and three
quarters each and not one, and that is a correction to what this amendment told
the reader to expect.

Neither defect touches a figure, because no figure of the reading exists yet.
Both were found by running the thing, which is the only way either would have
been found: the first reads as a control until you look for the record it names,
and the second reads as a complete method until you compare a digest with the
reading it was modelled on.

### Read at 15:57 on 5 December 2026

The reading this amendment required is in `results/a3-test-reading/`, with the
two drivers that produced it, their digests, the digests of both uncommitted
feature stores and a checker that refuses the note when the records move.

The control this amendment fixed held. The installer receipt reports 210 linear
layers converted per model walk by the `fbgemm` engine, so the run is refused
on nobody's behalf as having reached no instance, and the running re-check
compared the first recording again every 50 recordings and read a difference of
exactly zero every time, 2,500 recordings on the training side.

The reading changes no choice, which is amendment 3's rule, and A3 stays
rejected on the score half. What it adds is that the refitted correlations are
now measured: 0.7026, 0.7777 and 0.7751 Spearman against A1's 0.7047, 0.7882 and
0.7859. No equivalence verdict is claimed, because that test is a paired interval
against A0 and this reading is against A1.

### Computed at 03:46 on 6 December 2026: the family is closed and rejects nothing

The clause above says the family "is computed once, after the last member that
will be run has been read", and adds: "Until then every ΔCSD this module has
reported is **unadjusted**, and a document that quotes one has to say so." A3 was
read at 15:57 on 5 December 2026 and its paired test followed the same evening,
so that condition is met and the family has been computed.

The record is `results/csd-family-2026-12-06/`, with the method committed before
the computation, the program that assembles the families from the records, the
record of every cell and every step, and a checker that derives each figure of
the note from it.

**Nothing is rejected, in any of the three families.** Each holds the 13 tests
this amendment fixes, the two sided alpha a 90 per cent interval implies is 0.10,
Holm's first threshold is 0.10 / 13, and the smallest p value of each family is
at least 0.10 because every member's interval holds zero. So the first step
rejects nothing and the step down stops there. All 39 cells are inconclusive
under amendment 2's rule, adjusted, which is what the module has been reporting
unadjusted since 4 December.

Three things this adds that the amendment could not have stated:

- **A3's cells are small but not the smallest.** They are -0.0076, -0.0043 and
  -0.0021 against A0, each with an interval holding zero, which is the
  smallest of the thirteen in prosody and the sixth smallest in accuracy and
  in fluency. The member that completed the family is not the member that
  moves it.
- **The choice of A3's cell does not carry the result.** This amendment gives A3
  one cell and its reading produced five, one per selection rule. The adjustment
  was repeated with each of the five in A3's place and rejects nothing under any
  of them.
- **The census this amendment rests on is now twice the size and still holds.**
  It recorded 66 age ΔCSD cells read with none excluding zero. The count is now
  126, none excluding zero, and the largest movement among all of them is still
  the 0.0842 of A4 on fluency that this amendment named.

**What changes in the prose of this module**: a ΔCSD figure may now be described
as adjusted, and the clause quoted above no longer requires a document to say
"unadjusted". The sentence in the section before this one, that not one of the 66
cells has an unadjusted interval excluding zero, is left exactly as it was: those
intervals are unadjusted, that is what made fixing the family safe, and it was
true on its date.

**What does not change.** A3 stays rejected on the score half of the acceptance
rule. This family is amendment 2's confirmatory test and is not the 81 cell
intersection of amendment 3, which carries no multiplicity adjustment. A1 and A6
remain outside the family by amendment 2 line 31 and are reported descriptively,
and A1's 30 cells in the census of 126 are there as description.

### Corrected at 16:05 on 6 December 2026: the family rejects four cells, and the section above is withdrawn

The section above rests on a defect in how the readings it summarises were
computed, and its central claim is false. It is left in place because it is a
dated record, and this section says what replaces it.

**What is withdrawn.** The sentence "**Nothing is rejected, in any of the three
families**" and its reason, "the smallest p value of each family is at least
0.10 because every member's interval holds zero". Also withdrawn: "All 39 cells
are inconclusive under amendment 2's rule, adjusted", and the census line "The
count is now 126, none excluding zero".

**Why those readings were wrong.** Each one chose the reference group inside
every bootstrap draw, as the group with more rows in that draw. With two age
groups of similar size the reference moved from draw to draw, and the
coefficient is the one for the OTHER group, so its sign flipped with the
reference. An interval built from draws of both signs straddles zero whatever
the quantity is. The intervals held zero by construction, not by measurement,
which is why no cell could reject and why nobody looked.

**The corrected readings** fix the reference group on the whole sample before
drawing, in `results/reference-fixed-2026-12-06/`. Of the 126 age cells, **38
exclude zero**, not none. The three families of 13 give **4 rejections**, with
Holm at alpha = 0.10 and a first threshold of 0.00769231:

| cell | ΔCSD against A0 | 90 per cent interval | exact p | Holm threshold |
|---|---|---|---|---|
| A4 fluency | +0.0842 | +0.0447 to +0.1252 | 0.001999 | 0.00769231 |
| A5 w5 banded_3ratio_accuracy_mae prosody | +0.0255 | +0.0104 to +0.0420 | 0.003998 | 0.00769231 |
| A5 w5 banded_3ratio_spearman prosody | +0.0254 | +0.0101 to +0.0418 | 0.004998 | 0.00833333 |
| A5 w5 historical_grid_damae prosody | +0.0261 | +0.0097 to +0.0439 | 0.006997 | 0.00909091 |

Accuracy rejects nothing. The p values are two sided MONTE CARLO p values from the same 2,000 speaker
draws as the intervals, min(1, 2(a + 1) / 2001) where a is the number of draws
on the far side of zero, so the floor is 0.000999 and no value here is exact
in the sense of a closed form. They are needed because a 90 per cent interval
bounds p only at 0.10 and the smallest threshold here is 0.00769. Their
granularity matters at these thresholds: A4 on fluency has 1 draw on the
opposite side against a rank limit of 6, and the three prosody cells have 3, 4
and 6 against limits of 6, 7 and 8, so a different seed would move the total.

**What the sign means.** The coefficient is for speakers 18 and over, with
speakers under 18 as the reference, from a regression of the signed error,
prediction minus human score, on the human score categories and the group. A
positive ΔCSD says the option **moves the coefficient in favour of speakers 18
and over**, at the same human score. All four rejections are positive, so all
four move in that direction. Whether that WIDENS a gap or closes one depends
on the sign of the baseline's own coefficient, which the readings as first
written did not record: only the difference was stored. equivalence.py now
records both levels beside the difference, and all four are a WIDENING. The
baseline's coefficient is already positive in each, and the option's is
larger: A4 on fluency moves it from +0.0943 to +0.1784, and the three prosody
cells from +0.0961, +0.0904 and +0.1051 to +0.1216, +0.1158 and +0.1312. So
the gap at the same human score is wider with the option than without it, in
every cell that rejects, and none of the four crosses zero or moves towards
it. A4 on fluency moves it by 0.0842 of a point on
the 0 to 10 utterance scale, which is 0.059 of a standard deviation of the
human score. The point estimate is over twice amendment 3's margin of 0.04,
and so is the interval: it runs from +0.0447 to +0.1252, whose lower end is
ABOVE 0.04, so the comparison against the margin holds for the range as well
as for the point, and this cell is the one cell of the 39 that the margin
shows NOT equivalent. A first version of this paragraph said the interval
"contains 0.04" and drew the weaker conclusion from it, which understated the
finding: 0.0447 is greater than 0.04. The prosody cells move it by about 0.026, under that margin.

**The prosody rejection appears only at w5, and it is one finding and not
three.** The three cells are the same option in the same window under three
rules that are near copies of one another, so they are three readings of one
comparison. The same option under the same rules at w10 gives +0.0037, +0.0040
and +0.0031, with p of 0.208896, 0.201899 and 0.256872, none of which rejects.
That the two windows differ is NOT itself tested here: no interval of the
difference between windows was computed, so what can be said is that the
rejection appears at w5 and not at w10, and not that the window causes it.
Nothing in this module says which window a release would use.

**The argument for fixing the family after some members were read does not
survive, and a weaker one replaces it.** The section headed "Why this may be
fixed now" rests on 66 cells of which "not one of their unadjusted intervals
excludes zero", and on the largest movement being the 0.0842 of A4 on fluency
"with an interval from -0.1131 to 0.1195". Both are properties of the
uncorrected readings. Corrected, 38 of the 126 exclude zero, and A4's interval
on fluency runs from +0.0447 to +0.1252. So it is no longer true that no
choice of family changes an outcome already reported.

What remains is weaker and is stated as such: the family was fixed by an
amendment written when nobody knew the correct intervals, since the readings it
consulted were artefacts, and 13 tests is the strictest of the sizes that
amendment considered, because Holm's thresholds shrink as the family grows.
A family chosen to favour a result would have been chosen smaller.
`results/test-reading-2026-12-04/check_csd_family.py` still derives its counts
from the uncorrected records and still passes, which is why it did not catch
this.

**The family of 13 is the one this amendment fixed, and it stays.** Ten of the
13 are the five A5 rules in each of the two windows, so the same option under
the same rule contributes two cells. Counting both does not loosen the
thresholds, it tightens them: Holm's first threshold is alpha over the number
of tests, so a larger family gives smaller thresholds at every rank, and
correlated tests leave Holm conservative rather than invalid. The family is
therefore valid and, if anything, conservative. What would not be allowed is
choosing one of the two windows after seeing which rejects, and that was not
done: both are in the family and both are reported.

**One sentence of the section above survives.** The largest movement among all
126 cells is still the 0.0842 of A4 on fluency that amendment 13 named before
any of this was computed.

**And one defect in the assembling program is corrected here too.** It named
each A5 cell by option, rule and construct, with no window, so the ten A5 cells
of each construct carried five names between them and the step down ranked two
different measurements under one label. The program now reads the window from
each record's own `option_name` field and refuses a family in which two cells
share a name.

## Correction of 6 December 2026: the four rejections are not resolved at the B they were read at

**Nothing above is rewritten.** This section is appended because the figures of
this amendment were read at B = 2,000 resamples and that B cannot resolve the
comparison the step down makes.

A two sided Monte Carlo p with the plus one on both sides takes only the values
2(a+1)/(B+1). At B = 2,000 it moves in steps of 0.001000. The gap between
the first two Holm thresholds of a family of 13, 0.10/13 and 0.10/12, is
0.00064103. **One step of the statistic is wider than the gap between the
thresholds it is compared against**, so only 1 attainable value of the
statistic lies between any two consecutive thresholds, 0.007996 in the first
gap, and where the step down stops turns on that single lattice point: one
more or one fewer draw on the far side of zero moves the p across a whole
threshold. A first version of this paragraph wrote that the statistic
"cannot take a value between two consecutive thresholds", which is false, and
the count is what is true. At B = 20,000 the same three gaps hold 7, 7, 10
attainable values. That is true of the answer this amendment reports and would have been
true of any other.

The same 13 cells per construct, re-read at B = 20,000 in
`results/csd-resolution-2026-12-06/`:

- **`A4` on fluency rejects and is certified.** p = 0.000800, which is
  +7.91 deviations below its threshold, measured against the spread of a
  count AT the threshold, which is the null being tested. An earlier line
  gave +26.05 by dividing instead by the spread at the observed p, which
  is smaller whenever the p is small and so inflates the distance. Put
  plainly: the estimate itself moves by 0.000265, so three Monte Carlo
  deviations of slack still leave this p below 0.0016. The two spreads answer
  two questions and this line needs both: the distance to the threshold is
  measured against the spread AT the threshold, and how far the estimate
  itself could be out is measured against the spread at the estimate.
- **The two prosody cells reject on the point estimate and are not certified.**
  `A5w5-S2-banded_3ratio_spearman` at p = 0.006300 and `A5w5-S2-banded_3ratio_accuracy_mae` at p = 0.007000 sit +1.77 and +1.61
  deviations of their own p from their thresholds, so each one's Monte Carlo
  uncertainty spans the threshold it is compared against.
- **`A5w5-S2-historical_grid_damae` on prosody does not reject and is not resolved either.** p =
  0.009200 against a threshold of 0.00909091, which it misses by
  1.09 of a step.
- Accuracy rejects nothing and nothing is close.

So the count of **four** in the table above does not survive more resamples,
and a count is the wrong thing for this amendment to have reported. What the
module can state at B = 20,000 is one rejection it can certify, two it cannot,
and one unresolved. `results/csd-resolution-2026-12-06/NOTE.md` gives the
reading, the program that assembles it and a checker that derives every figure
of it, and names the B the whole family would need: 75,969, raised for every
cell and not for the ones that are close, because giving more resamples only to
the borderline cells is a selection on the result.
