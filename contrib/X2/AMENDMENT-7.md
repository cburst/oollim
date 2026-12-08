## Amendment 7, 18 November 2026

Recorded before any figure of the official test partition is read for the
fixed-window option. It fixes which reading of that partition is primary, adds a
second reading as a declared sensitivity, and states one window whose reading is
settled without spending a look at the partition.

### Why it is needed

The evaluation of the test module takes a training manifest and a test
manifest, and an option that changes the features can be carried to the test
partition in two ways that answer different questions. The protocol settles
which is primary and the amendment records that, so the choice is not made
after the figures exist.

### The primary reading

`PROTOCOL.md` defines this option as fixed windows with exact aggregation "and
the heads refitted", and amendment 3 computes every measure with the heads
refitted in each fold as the option requires. The primary reading on the test
partition therefore uses the option's features on both sides: the heads are
refitted on the option's training features and evaluated on the option's test
features.

Amendment 3 also fixes what that reading is for: the test partition "evaluates
every option once, with the same equivalence tests, as confirmation. A test
result does not change the choice."

### The declared sensitivity

A second reading is reported beside it and labelled "deployment without refit":
the released heads, fitted on the release features, applied to the option's test
features. It answers a practical question the primary reading does not, because
nobody refits a published head when they switch the inference path for a cheaper
one, so this is what a user of the option would see. It is a sensitivity and
never the headline, and it is declared here rather than introduced later.

### The 20 s window, settled without a reading

On the official test partition no recording is longer than 20 s. At that window
every recording is therefore inherited, the option reproduces the release for
every row, and the features are identical to the release in all four blocks with
zero difference, which
`results/a5-test/features-identity.json` records as measured through the loader
of the test module itself.

A reading of the test partition at that window would return the release figures
exactly and would measure nothing about the option. So the 20 s window is
reported as identical to the release by construction, with that file as the
evidence and the released figures of the test module as its result, and no new
reading of the partition is spent on it. The single reading covers the 10 s and
5 s windows.

### What this does not change

The margins, the equivalence test, the groups and the rule that chooses a
default profile are unchanged. This amendment fixes only how the option reaches
the test partition and which of its windows needs a reading.
