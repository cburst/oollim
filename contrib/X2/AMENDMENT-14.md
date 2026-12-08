## Amendment 14, 5 December 2026

Recorded after the figures it governs were measured and before the next document
quotes one. It adds no arm, no measure and no margin, and it changes no decision
rule. It fixes **which pair of readings a difference may be quoted from**, which
is the one thing this module has got wrong three times in one day, each time
without any single number being arithmetically false.

### What went wrong three times

The saving of A1 over the release at 120 s is a difference between two readings,
and this module holds several readings of each. Each document paired the records
that happened to sit in its own directory:

| document | the pair it used | the saving it published |
|---|---|---|
| this card, until 5 December | one December pair | 1.958, then 1.96 |
| `results/a1a3-redo/A1A3-REDO-NOTE.md` | a different A1 replicate | 1.962 |
| this card, at 05:46 on 5 December | every pair of a 16 reading census | 1.74 to 2.45 |
| this card, at 12:14 on 5 December | every pair of an 8 reading census | 2.21 to 2.43 |

None of the four is an arithmetic error. Each is a correct subtraction of two
real readings, and they disagree by more than the quantity they are reported to.
Two replicates of the A1 ladder differ by up to 0.053 GiB across the durations,
which is larger than the third decimal every one of the first two figures was
quoted to, so the module published a precision its instrument does not have, and
then spent a day correcting the precision rather than the practice.

The practice is the defect. A document that pairs the records beside it will
always produce a defensible figure, and nothing in the document says which pair
it is.

### The rule

The census that answers all of this for the 120 s rung is
`results/rung-120s-spread-2026-12-05/`, built by the `build_census.py` in it
over every cost record of the module, with every exclusion named and its reason
given. The rules below are written against it.

**1. A difference is reported as an interval over every comparable pair, with
the number of pairs stated.** Not as one number, and not as an interval over the
pairs a document happens to hold. The saving at 120 s is between 2.21 and 2.43
GiB over 9 pairs, and a document that says 2.3 is saying something this module
cannot support.

**2. Comparable is a property of the records and is read from them.** Two
readings may be paired when they agree in: the option or arm, the duration, the
thread count, whether the release memory hook is installed, and **swap denied,
recorded in the reading and not inferred from its file name**. That last clause
is there because the census of the 120 s rung kept three readings taken with swap
permitted, which are lower bounds and not peaks, and the figure in row three of
the table above is what that produced.

**3. The host enters differently for memory and for time, and the difference is
measured.** `results/retake-2026-12-05/` read the same arms on both host
configurations of this machine: memory peaks reproduce to about a thousandth, 46
of 46 feature digests identical and the arm nearest the ceiling at 9.351 GiB
against 9.354, while **23 of 46 paired rates fall outside a 10 per cent band and
22 of those 23 are faster on the configuration that is this host, by 10.2 to
19.4 per cent**. So a
**memory** figure may be paired across those two configurations, and the pairing
has to cite that measurement. A **time** figure may not be paired across them at
all. Neither may be paired across machines, which is the standing rule of this
project and is not relaxed here.

**4. The interval is quoted to two decimals.** The spread between replicates
exceeds a thousandth of a gibibyte, so a third decimal is a digit the instrument
cannot resolve. `results/a1a3-redo/check_figures.py` already refuses a document
that quotes the saving to three.

**5. A single pair may be named only as an illustration, with both record paths,
and only in the document that holds those records.** It is never the module's
figure and never appears in this card's summary of what A1 saves.

**6. A quantity with one comparable pair is reported as one reading of a
difference, in those words, and not as the saving.** One pair carries no
interval, and a figure with no interval invites the reader to supply a precision
nobody measured.

**7. A document quoting a difference names the census it comes from.** The
census is built by a program over every record of the module, and the program
declares its exclusions with reasons. A document may not assemble its own pool,
which is what rows one and two of the table above are.

### What this does not do

- It does not change any figure. It fixes how the next one is quoted.
- It does not bound the run-to-run variation. Replicates on a quiet machine are
  owed and this rule does not buy them; what it does is stop a document from
  implying a precision while they are owed.
- It does not reach beyond this module. Every module of this project that
  reports a difference between arms has the same exposure, and whether this rule
  should be theirs too is not settled here.

### Corrected at 18:51 on 5 December 2026: the figure rule 1 illustrates has moved

Appended, not written over, because the rule is what this amendment fixes and the
rule has not changed. What has changed is the figure it was illustrated with, and
it changed in exactly the way rule 1 says a figure should when more readings
arrive.

Rule 1 above says the saving at 120 s is between 2.21 and 2.43 GiB over 9 pairs,
and that a document saying 2.3 is saying something this module cannot support.
**The saving at 120 s is between 2.10 and 2.52 GiB over 36 pairs**, from the
rebuilt census of `results/rung-120s-spread-2026-12-05/`, which now admits
fourteen comparable readings rather than eight. The six new ones are the quiet
window of this evening, `results/rung-spread-quiet-2026-12-05/`, three ladders of
each arm alternated so that no two readings of one arm were consecutive.

The 2.21 to 2.43 was not wrong arithmetic and it was not quoted from a pool a
document assembled for itself, which is what this amendment was written to stop.
It was the interval over every comparable pair then held, stated with its pair
count, exactly as rule 1 asks. It was still too narrow, because the readings it
rested on were three consecutive ladders of each arm, and three consecutive
ladders understate the spread by a factor of **5.5** on this host: 0.033 GiB
against 0.180. So rule 1 earns a sentence it did not have, and the sentence is
not a new rule but a consequence of the one it already states: **two readings of
one arm taken back to back are not two readings for the purpose of an interval.**
The census admits them and should, since nothing in the records marks them, and
a document that quotes an interval built only from consecutive readings is
quoting a lower bound on the spread.

Rule 4's two decimals are unaffected and now have more behind them: the spread
between replicates is 0.180 GiB, so the third decimal remains a digit this
instrument cannot resolve, and the second is doing real work.
