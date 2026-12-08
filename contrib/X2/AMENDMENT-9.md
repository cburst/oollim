## Amendment 9, 4 December 2026

Recorded after the agreement half of this module closed and before any further
cost measurement on this host. It changes no arm, no measure, no equivalence
margin and no decision rule. It fixes one word that amendment 3 left open: the
unit of the 8 GB memory target.

The reason does not depend on any result, and the figures below show that it
changes no verdict this module currently holds. Both of those are the point of
fixing it now rather than when a figure lands in the gap.

### What amendment 3 left open

Amendment 3 makes an option eligible if it meets the memory target, "scoring
120 s on CPU within 8 GB", and if it is equivalent to A0 on every measure in
every group. It does not say whether 8 GB is 8 GiB, which is 8,589,934,592
bytes, or 8 x 10^9 bytes.

The two readings differ by 0.5899 GB, and the band between them is the interval
where a figure passes one reading and fails the other:

| boundary | in GiB | in GB |
|---|---|---|
| 8 x 10^9 bytes | 7.4506 | 8.0000 |
| 8 GiB | 8.0000 | 8.5899 |

A peak inside [7.4506, 8.0000] GiB is eligible read one way and not the other.

### The unit is 8 GiB

A machine sold as a machine of 8 GB has 8 GiB of memory installed. The target of
this module describes the machine an application has to run on, not a count of
decimal bytes, so the target is 8 GiB. That argument rests on what the target is
for and on nothing measured here.

Every table of this module that reports a peak against the target reports it in
both units, so a reader who takes the other reading can apply it without
recomputing anything.

### What this does to the figures already filed

Nothing, on this host. Measured at 120 s on the host of 1 December, in
`contrib/X2/results/ladders-2026-12-02/`:

| arm | peak GiB | peak GB | within 8 GiB | within 8 x 10^9 |
|---|---|---|---|---|
| A1, replicate A1 | 5.8500 | 6.2814 | yes | yes |
| A1, replicate b | 6.0424 | 6.4880 | yes | yes |
| A3, replicate A3 | 9.0096 | 9.6740 | no | no |
| A3, replicate b | 9.0142 | 9.6789 | no | no |

The release arm on this host peaks at 8.2246, 8.2410 and 8.2572 GiB at 120 s
over its three replicates, so it fails both readings in all three. Of the
figures this host has produced, none sits in the band, and the eligibility of A1
as the default lower-cost profile holds under either reading. This amendment
does not create that verdict and does not disturb it.

### Why it is fixed anyway

One figure of this module has already landed in the band. On the host of
13 November, with 15.52 GiB of memory, `contrib/X2/results/a5-cost/a5-cost.json`
puts the control arm, which is the release, at a peak of 7.7027 GiB at 120 s,
which is 8.2707 GB. Read as 8 GiB the release met this module's own target
there. Read as 8 x 10^9 bytes it did not, by 0.2707 GB. The verdict on the
release's own eligibility has therefore already depended on which reading is
taken, and the three windows measured in the same file, at 5.5211, 5.5628 and
5.7096 GiB, pass both readings and so were never the ambiguous case.

That figure is superseded as a figure for this host by the comparability rule of
amendment 8, and it is not restored here. It is cited because it shows the band
is reachable by this measurement on this corpus, which is what makes the unit a
precondition of calling anything eligible rather than a point of style.

The module has also already leaned on the other reading once without fixing it:
amendment 6 reports a projection as "1.34 per cent below 8 x 10^9". That
projection is unaffected as arithmetic, and it is named here because a document
that uses one reading in one place and leaves the rule open in another is the
inconsistency this closes.

### What would have to happen for this to matter

A later option whose peak at 120 s on this host falls inside [7.4506, 8.0000]
GiB. By this amendment such an option is not eligible, and the table reports its
peak in both units next to both boundaries, so the reader sees that it would
have been eligible under the other reading. No measurement is scheduled against
that possibility and none of the options with a figure is near the band.
