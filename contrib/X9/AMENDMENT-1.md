## Amendment 1, 13 November 2026

Recorded after the tools of this module were installed and before any
pronunciation is generated. It records how G1 is pinned, what could not be
pinned, and a licence constraint on G2 that the protocol did not anticipate.
The protocol is otherwise unchanged.

### How G1 is pinned, and what the protocol asked for that cannot be given

The protocol asks for "Phonetisaurus, version and commit pinned with the
results". The tool is installed from the Python package index, where the
distribution is a repackaging by a third party that bundles the compiled
binaries, and the upstream commit is not in it.

What can be pinned, and is:

- the wheel `phonetisaurus-0.3.0-py3-none-manylinux1_x86_64.whl`, 11.5 MiB,
  sha256 `4ad830d748234d778c9e55da731df319f92805120d158825cf8162616bbccc09`,
  which was downloaded separately and verified against the value the index
  publishes for that file;
- the repackaging, `rhasspy/phonetisaurus-pypi` by Michael Hansen, whose
  repository carries an MIT licence file, bundling the upstream project
  `AdolfVonKleist/Phonetisaurus`, whose repository carries a BSD 3-Clause
  licence file. Both were read at the source rather than taken from a summary.
  The package metadata states its licence as UNKNOWN, which is a gap in that
  metadata and not an absence of a licence.

What cannot be pinned: the upstream commit. The bundled binary prints its own
revision as the literal string `package`, so the identifier is not recorded in
the artefact. Pinning it would mean building the upstream project from a commit,
which needs OpenFST and OpenGrm as system packages on this host. The wheel
instead ships those binaries, which is why no system package was needed.

The honest statement of the pin is therefore: the wrapper version and the wheel
hash, and no upstream commit.

### A licence constraint on G2, which the protocol did not anticipate

G2 is `g2p_en`, which the protocol already treats as descriptive because the
dictionary that trained its model is not documented. There is a second reason to
keep it out of anything the release ships. It depends on the package `Distance`
at version 0.1.3, whose only licence statement is a classifier naming the GNU
General Public License, with its licence field reading UNKNOWN and its
repository carrying a licence the hosting service classifies as NOASSERTION.
The release is under a custom source-available licence for non-production use,
and the two are not compatible if combined and distributed.

The rule this module follows, from the coordination of 13 November 2026:

- G2 runs only in this evaluation, on this machine, and never on a path the
  application imports.
- The pull request of this module does not add `g2p_en` to the dependencies of
  the project.
- If the pull request carries the evaluation script of G2, that script states at
  the top that it needs `g2p_en` installed separately by the reader, and names
  its licences, including the GNU General Public License of `Distance`.

The application option the protocol describes uses G1 alone, so nothing above
touches it.

### What was installed, and what was checked

Eight packages entered the local environment: `phonetisaurus` 0.3.0,
`g2p_en` 2.1.0, `nltk` 3.10.4, `inflect` 7.6.0, `distance` 0.1.3, and
`defusedxml`, `jaraco-functools` and `more-itertools` as their dependencies.
Of those, `inflect` declares MIT in the licence expression field of the index,
which the older licence field and the classifiers leave empty.

G1 was checked end to end before this amendment was written, on 2,000 entries
drawn from the pinned dictionary with seed 42: the alignment converged, the
joint n-gram model trained, the conversion to a weighted transducer succeeded,
and five held-out words decoded. One of the five matched its reference exactly,
which is what a model trained on 2,000 entries is expected to give and is not a
result of this module. The figure the protocol asks for comes from the full
dictionary.

A first attempt with nine invented words failed, because an eight-gram model
cannot be estimated from nine words. That is recorded so the failure is not
mistaken later for a defect of the tool.

### Also noted

`g2p_en` downloads data of its own at first use, which no checksum is verified
against beforehand, because the package triggers that download itself. This is
a third reason the module keeps G2 descriptive.
