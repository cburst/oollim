## Amendment 12, 4 December 2026

Recorded before the test partition is read for any option other than A1, and
before any figure of such a reading exists. It adds no arm, no measure and no
margin, and it changes no decision rule. It fixes **how** the confirmation that
amendment 3 already requires is produced for the options that need no new pass
over the corpus.

### Why this is needed

Amendment 3, line 45: the official test partition evaluates every option once,
with the same equivalence tests, as confirmation, and a test result does not
change the choice. That requirement has been met for A1 and for nothing else.

For A1 the mechanism was available: A1 changes the features, so its test reading
is the option's feature store carried through the same harness the baseline used,
and `x4_cache_adapter.py` exists to hand an option store to that harness.

A2 and A4 are not feature-level options. A2 is a block set per construct, XEUS
alone with the phone diagnostics kept for accuracy, and A4 is one intermediate
layer per encoder. Neither can be expressed as a store the baseline harness
would read: the harness concatenates the blocks `FIXED` names, and a store that
simply lacks `xlsr` would break fluency and prosody rather than score them the
way A2 does. `refit.py` holds the arithmetic for both options and is, by its own
docstring, the training-partition step.

So the tooling for the A2 and A4 confirmation does not exist, and the work owed
was recorded in the working notes of this module as "refit and reading, no extraction",
which was wrong about the first half. This amendment states the method before it
is built, because the partition is read once and a method chosen after a figure
exists is not a method.

### The method, fixed here

- The quantity on both sides is the same one `reading_store.py` names as
  primary: heads fitted on the 2,000 training utterances and applied to the
  official test partition. The released heads applied to features are a
  different quantity and the two are never mixed in one test.
- **Alpha selection uses no test row.** The alpha of each construct is chosen by
  the inner cross-validation over the training rows only, by the same rule
  `refit.py` already applies inside each outer fold, run once over all training
  rows. The chosen alpha is recorded per construct.
- Heads are then fitted on all 2,000 training rows at that alpha and applied to
  the test rows. One prediction per construct per option, which is the shape
  `equivalence.py` reads.
- **A4's layer is the layer already chosen on the 500 development utterances**,
  by `choose_layer_on_development`, carried over unchanged. The layer is not
  re-chosen on the test partition and not re-chosen on the training rows. The
  recorded layer indices are the ones in
  `results/equivalence-a2a4-2026-12-04/refit-A4.json`.
- **A2's block set is `A2_BLOCKS`**, unchanged: accuracy from xeus and ipa,
  fluency and prosody from xeus alone.
- A0 is read the same way in the same run, because the equivalence test is
  paired and a baseline produced by another route would make the difference an
  artefact of the route.
- The equivalence tests, margins and speaker groups are those of amendment 3,
  with the paired speaker bootstrap of 2,000 draws at seed 42.

### What a reading of it may and may not say

- It is confirmation. Both options already fail eligibility on the training
  partition, A2 in 56 of the 81 cells and A4 in 47, and a test result does not
  move that. A reading that showed either option equivalent on the test
  partition would be reported as what it is, a disagreement between partitions,
  and would not make the option eligible.
- No figure of this reading shares a table with a figure of memory or of time,
  which belong to a host, and this reading is not a cost measurement.

### The one-shot rule, stated plainly

The partition is read once per option. Re-running the arithmetic over the same
stored partition is not a second reading of the human scores, as recorded for
A1 on 4 December 2026, as long as nothing is selected on the result. Choosing an
alpha, a layer, a block set or a selection rule on a test number would be a
selection on the partition, and each of those is fixed above before any number
exists, which is the point of writing this first.
