## Amendment 6, 13 November 2026

Recorded before the measurement it describes. It adds an exploratory measurement
and fixes its size in advance. No target changes, no arm is added or dropped, no
measure changes, and nothing here enters the rule that picks the default
lower-cost profile.

### What is being measured and why it is exploratory

Calling `malloc_trim(0)` at every phase boundary of a scoring call. This is not
an arm of X2. PROTOCOL.md lists A0 to A5 and none of them is this. It is
practice D4 of module X4, measured here because fact 3 found that it returns
about 6 GiB per call and lowers the resident floor between phases from about
2.8 GiB to about 0.5, and because that may bear on the target.

It bears on the target in one specific way. PROTOCOL.md line 15 fixes the target
as scoring a 120 second recording within 8 GB of memory, and neither it nor
AMENDMENT-3 line 43 says whether GB means 10^9 bytes or 2^30. Under the binary
reading A0 is inside the target and under the decimal reading it is not. The
figures already recorded put the whole-call peak of A0 at 120 s between 7.657
and 7.731 GiB, which is 8.22 to 8.30 GB decimal, above 8. If the trim takes off
what fact 3 suggests it might, the decimal reading could change. So the question
is whether a practice from another module decides whether this one meets its own
target under one reading of its unit, and that is worth measuring and worth
keeping out of the eligibility rule.

The result is reported beside eligibility, against both readings of the unit,
and labelled exploratory. The default lower-cost profile continues to be chosen
among A0 to A5 under AMENDMENT-3 line 43, with no trim.

### The size, fixed now

Eight replicates per arm. One arm with the trim at every phase boundary and one
without. A0 only. 120 s only. Every replicate is reported whatever it shows,
including any that fails, and the file names carry the replicate so one cannot
overwrite another.

The two arms are interleaved, one replicate of each in turn, rather than all of
one arm and then all of the other. Anything that drifts over an hour and a half
of measuring, a warming cache or a filling swap, then falls on both arms alike
instead of on whichever ran second. Each measurement is its own process, because
the peak of a process that already measured something else is not the peak of
this one, which is the argument `cost_run.py` already makes for one option per
process.

The analysis is the one `trim_verdict.py` already performs, with both of its
readings over the eight replicates per arm: the difference of means against the
spread, under the convention `eligibility-cross.json` states, and the order of
the values, which does not use the spread. Both are reported even when they
disagree.

### Why this is not five more replicates of the fact 3 runs

The coordination's instruction was five more replicates per arm on top of the
three fact 3 already has, pooled to eight. That pooling is not available, and
the reason is a property of the measurement rather than anything seen in it.

Fact 3 was measured by `phase_run.py`, which resets the memory high-water mark
at every phase boundary so that each phase's peak can be attributed to that
phase. Its reported peak is therefore the maximum over the phases, which is a
lower bound on the peak of the whole call and not the same quantity. Measured
against the runs that carry no probes, the gap is 0.145 GiB: the phase runs put
A0 at 120 s without the trim at 7.540 GiB and the probe-free runs put it at
7.657 to 7.731.

That gap is larger than the margin this question turns on. Projecting the trim's
effect onto the whole-call figure gives about 7.351 GiB, which is 7.893 GB, only
1.34 per cent below 8 x 10^9. A projection is not a measurement and 1.34 per
cent is inside the variability of every peak measured in this module, so the
cell cannot be settled by arithmetic on the phase figures.

So the eight replicates per arm are measured by `cost_run.py` with a new flag,
`--trim-between-phases`, which installs the trim at the same points inside a
call that `phase_run.py` uses, the three encoder builds, and probes nothing, so
the figure stays the peak of the whole call. The totals differ between the two
runners and the reason is worth stating: this flag installs once for the process
and therefore also trims through the discarded warm-up call, which reports seven
calls where the fact 3 arm reports four. The warm-up is discarded either way and
the measured call is trimmed at the same three boundaries in both. The three replicates per arm that fact 3 reports stand as what they are,
the peak over the phases, and are not pooled with these.

The method changed and the size did not, and the method changed for a reason
stated before the new runs rather than after seeing their figures.
