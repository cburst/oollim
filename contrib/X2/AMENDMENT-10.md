## Amendment 10, 4 December 2026

Recorded on the same day as amendment 9 and kept separate from it because it is
a different kind of change. Amendment 9 fixes a unit that was ambiguous.

This one records that option A7 has no specification, so it cannot be measured,
and says what would have to be written for it to become measurable. It changes
no target, no measure and no decision rule, and it does not remove A7.

### What A7 says and what it points at

`contrib/X2/options.py` defines it as:

    Option('A7', 'Compact encoders',
           'optional, and specified in the encoder comparison module.',
           True, 'amendment 1', depends_on=('X5',))

So the candidates are not named here, by design, and the module that was to
name them is X5.

### X5 does not name them

The protocol of X5 specifies six models: HuBERT Large, WavLM Large,
w2v-BERT 2.0, the Whisper large-v3 encoder, ZIPA-CR and the XLSR-53 espeak
recognizer. Every one of them is a large model, and the protocol's three parts
are an encoder comparison, a phone recognizer comparison and a permissive
weights comparison. None of them is a comparison of compact encoders.

No file of X5 mentions X2 or A7. The dependency runs one way: this module
defers to X5 and X5 does not know it was deferred to.

### What follows

A7 is a forward reference to a specification that was never written. The
consequence is that the sentence this module has carried, that A7 waits on the
encoder comparison, is wrong in a way worth correcting: it describes A7 as
scheduled behind another module's work, which suggests that finishing X5 would
release it. Finishing X5 as written would not, because X5 as written produces no
compact encoder to measure.

The README of this module now says this where A7 is defined and in the two
places that listed the reasons the options are undecided.

### What would make it measurable

A named candidate list, recorded before any figure of it is measured, as every
other option of this module was. Choosing which compact encoders are worth
comparing is a scientific judgement about what the application needs, not a
scheduling decision, so this amendment does not invent one. Once a list exists,
A7 needs what A1 needed: an extraction pass per candidate, a cost ladder under
the ceiling of amendment 8, and the 81 equivalence cells of amendment 3.

### Why this is not a reason to drop A7

It was optional from the start, by amendment 1, and nothing measured since
depends on it. The seven other options keep their dispositions. Recording the
gap costs nothing and leaves the option available to whoever writes the list,
where silently dropping it would lose the fact that compact encoders were
considered worth measuring.
