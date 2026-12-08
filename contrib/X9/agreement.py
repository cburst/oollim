#!/usr/bin/env python3
"""X9 agreement: what a generated pronunciation does to the accuracy head.

The release cannot convert a reference word outside the pinned dictionary into
phones, so `text_to_phones` inserts a `<UNKNOWN:word>` placeholder and
`phone_evidence` then takes the incomplete path: the four edit rates, the three
CTC features and the greedy-to-reference length ratio are all zero, and
`reference_complete` is zero. Eight of the seventeen diagnostics are set rather
than measured, and two more carry the incompleteness.

This module asks what happens to the head if the missing phones are supplied.
Three versions, exactly as PROTOCOL.md fixes them:

- R0, the release treatment, with the placeholder and the zeroed diagnostics.
- R1, the G1 pronunciation of each missing word.
- R2, the corpus canonical phones of each missing word, which the application
  does not have and which are therefore an upper bound and not a candidate.

Only the words the dictionary misses are substituted, in R1 and in R2 alike.
The protocol names R2 as "the corpus canonical phones" without saying whether
that means the whole reference or the missing part of it, and substituting the
whole reference would change every word of an affected utterance and confound
the comparison with the difference between two transcription conventions. So
the three versions differ in one thing only, which is where the phones of a
missing word come from, and that is the quantity the module exists to measure.

The seventeen diagnostics are the `ipa` block, and `reproduce.train.FIXED` puts
that block in the accuracy construct alone: fluency and prosody read `xeus` and
`xlsr`, which no reference phone touches. So fluency and prosody have to come
out bitwise identical across the three versions, and `check_constructs_without_ipa`
refuses the run if they do not. That is a check that can fail, and it is the one
that would catch a substitution leaking into a design matrix it should not reach.

Nothing here is reimplemented from the release. `phone_evidence`, `text_to_phones`,
`load_dictionary`, `weighted_fit`, `FIXED` and `ALPHAS` are imported and called.
`speaker_draws` is adapted from `speaker_resamples` at line 71 of
contrib/X4/evaluate.py on `cburst/oollim` main, and `interval` from `intervals`
at line 80 of the same file, copied rather than imported because the two
modules are separate branches, with the same seed and draw count the protocol
fixes.
"""
import argparse, hashlib, json, sys, wave
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from reproduce.train import ALPHAS, CONSTRUCTS, FIXED, weighted_fit
from speech.pronunciation.phone_features import FEATURE_NAMES, phone_evidence
from speech.pronunciation.text_reference import load_dictionary, text_to_phones

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pronounce

VERSIONS = ('R0', 'R1', 'R2')
SEED = 42
RESAMPLES = 2000
LEVEL = 0.95
# The block gain is the release rule sqrt(2048/d) per block. Unlike the arms of contrib/X4,
# every version here keeps all seventeen diagnostics and
# changes only their values, so the ipa width never moves and no sensitivity on
# the gain is owed.
IPA_WIDTH = len(FEATURE_NAMES)


def speaker_draws(speakers, reps=RESAMPLES, seed=SEED):
 """Adapted from `speaker_resamples` at line 71 of contrib/X4/evaluate.py on
 `cburst/oollim` main.
 """
 speakers = np.asarray(speakers)
 names = sorted(set(speakers.tolist()))
 index = [np.flatnonzero(speakers == s) for s in names]
 rng = np.random.default_rng(seed)
 return [np.concatenate([index[i] for i in rng.integers(0, len(names), len(names))])
         for _ in range(reps)]


def interval(values, level=LEVEL):
 """Adapted from `intervals` at line 80 of contrib/X4/evaluate.py on
 `cburst/oollim` main.
 """
 values = np.asarray(values, float)
 low = (1 - level) / 2
 lo = float(np.nanquantile(values, low)); hi = float(np.nanquantile(values, 1 - low))
 return {'low': lo, 'high': hi, 'level': level,
         'excludes_zero': bool(lo > 0 or hi < 0),
         'nan_resamples': int(np.isnan(values).sum())}


def flat(values):
 """One dimension, or a refusal.

 `weighted_fit` reshapes a one-dimensional y to a column, so the release fit
 returns predictions of shape (n, 1) while the human scores are (n,). Multiplying
 a column by a row broadcasts to (n, n) and the correlation of that comes back
 near zero without raising: measured here, a pair whose correlation is 0.9947
 returned 8.11e-17.

 So the comment is here as much as the code: flattening is not a convenience,
 it is the difference between a correlation and a number that looks like no
 correlation.

 Lengths that differ after flattening are refused rather than broadcast, because
 two arrays of different length are never two readings of the same thing.
 """
 out = np.asarray(values, float).reshape(-1)
 return out


def pearson(a, b):
 a, b = flat(a), flat(b)
 if a.shape != b.shape:
  raise ValueError(
      f'a correlation of {a.shape[0]} values against {b.shape[0]} is not a '
      f'correlation. Broadcasting them would return a number rather than an '
      f'error, and that number is what this refusal exists to prevent')
 if len(a) < 2:
  return float('nan')
 a = a - a.mean(); b = b - b.mean()
 d = float(np.sqrt((a * a).sum() * (b * b).sum()))
 return float((a * b).sum() / d) if d > 0 else float('nan')


def ranks(values):
 values = flat(values)
 order = values.argsort(kind='stable')
 out = np.empty(len(values), float)
 i = 0
 while i < len(order):
  j = i
  while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
   j += 1
  out[order[i:j + 1]] = 0.5 * (i + j) + 1.0
  i = j + 1
 return out


def spearman(a, b):
 return pearson(ranks(a), ranks(b))


def affected_rows(rows, dictionary):
 """Which references hold a word the dictionary misses, and which words.

 The store already records `unknown_words` per row, and this recomputes it from
 the reference text rather than reading it, then requires the two to agree. A
 disagreement would mean the store was built against a different dictionary or
 a different tokenizer, and either one invalidates every version below.
 """
 found, disagreements = {}, []
 for index, row in enumerate(rows):
  missing = [w for w in pronounce.words_of(row['reference_text']) if w not in dictionary]
  stored = list(row.get('unknown_words') or [])
  if missing != stored:
   disagreements.append({'recording_id': row['recording_id'],
                         'recomputed': missing, 'stored': stored})
  if missing:
   found[index] = missing
 if disagreements:
  raise ValueError(
      f'the store records unknown words that this dictionary and tokenizer do '
      f'not reproduce, in {len(disagreements)} of {len(rows)} rows, first '
      f'{disagreements[0]}. The store would have been built against a different '
      f'dictionary or a different normalization, and the three versions below '
      f'all rest on agreeing about which words are missing')
 return found


def phones_for(row, version, dictionary, g1, corpus):
 """The canonical phones of one reference under one version.

 R0 calls the release conversion and keeps whatever it produces, placeholder
 included. R1 and R2 rebuild the same sequence word by word and substitute only
 where the dictionary misses the word, so the phones of every covered word come
 from the release dictionary in all three versions.

 R1 substitutes by word, because G1 is a model and gives one pronunciation per
 spelling. R2 substitutes **by occurrence**, from the word index the corpus
 keys its canonical phones by, and that is not a refinement: the corpus gives
 the name `henny` as HH EH N IY in five of its ten occurrences and HH EH N IH
 in the other five. A per-word R2 would have to pick one of the two and would
 be wrong in five references, which is five of the fifteen phone edits the
 score-blind half of this module reports. The upper bound has to be the bound
 the corpus actually offers for that utterance.

 The word indices align because the tokenizer is the release's own: the
 score-blind half measured that the copy agrees with the release on all 5,000
 references, and the word order of `text_to_phones` is the order of the same
 `re.findall`.
 """
 words = pronounce.words_of(row['reference_text'])
 phones, info = text_to_phones(row['reference_text'], dictionary)
 if version == 'R0':
  return phones, info
 out = []
 for index, word in enumerate(words):
  if word in dictionary:
   out.extend(dictionary[word])
   continue
  if version == 'R1':
   supplied = g1.get(word)
   where = f'the G1 table, for the word {word!r}'
  else:
   supplied = (corpus.get(row['recording_id']) or {}).get(index)
   supplied = pronounce.unmarked(pronounce.bare(supplied)) if supplied else None
   where = (f'the corpus canonical phones, at word index {index} of '
            f'{row["recording_id"]}')
  if not supplied:
   raise ValueError(
       f'version {version} has no phones in {where}, which the reference of '
       f'{row["recording_id"]} needs. Every missing word of every affected row '
       f'has to be supplied or the version is not the version the protocol '
       f'names, and a silent fallback to the placeholder would make this '
       f'version a copy of R0 for that row')
  out.extend(supplied)
 return out, info


def g1_table(report, needed):
 """The G1 pronunciation of each word this reading has to substitute.

 Read from `corpus_words.per_word` of the score-blind half's report, which is
 the only place that table exists. An earlier form of this file read a key
 named `g1_corpus_words`, which no report has ever carried, so R1 would have
 been built from an empty table and refused by `phones_for` at the first
 affected row. That is the right failure and it is better not to reach it.

 Every word of every affected reference has to be present. A missing one is
 refused here, with the word named, rather than at the row that needs it,
 because the cause is the report and not the row.
 """
 table = {}
 for entry in (report.get('corpus_words') or {}).get('per_word') or []:
  if entry.get('G1'):
   table[entry['word']] = list(entry['G1'])
 absent = sorted(needed - set(table))
 if absent:
  raise ValueError(
      f'the pronunciation report has no G1 pronunciation for {absent}, which '
      f'the affected references need. The report is read from '
      f'corpus_words.per_word and carries {len(table)} words, so either the '
      f'report is of a different corpus or G1 failed to decode these')
 return table


def cleaned_argv(args):
 """The arguments, with absolute paths written as the project's root.

 Paths inside the repository are printed as <repo>/..., and a path
 outside it as <elsewhere>/<name>, which still says which file was read without
 saying where this machine keeps it.
 """
 here = Path(__file__).resolve()
 root = None
 for parent in here.parents:
  if (parent / 'contrib').is_dir():
   root = parent
   break
 out = []
 for arg in args:
  if not arg.startswith('/'):
   out.append(arg)
   continue
  path = Path(arg)
  if root is not None:
   try:
    out.append('<repo>/%s' % path.relative_to(root).as_posix())
    continue
   except ValueError:
    pass
  out.append('<elsewhere>/%s' % path.name)
 return ' '.join(out)


def store_identity(store):
 """What the store IS, not where it sits on the machine that read it.

 An absolute path into a working tree opens nothing for a reader of the
 published branch and names one machine. The identity is written instead: the
 digest of the manifest, which fixes every row, split and target the figures
 depend on, and the name of the features file. Two runs over the same store
 agree on all of it and no part of it names a machine.
 """
 manifest = store / 'manifest.json'
 blob = manifest.read_bytes()
 read = json.loads(blob)
 return {
  'what': 'the training feature store of the split this module reads, '
          'identified by the digest of its manifest rather than by a path',
  'manifest_sha256': hashlib.sha256(blob).hexdigest(),
  'features': read['features'],
  'rows': len(read['rows']),
  'splits': dict(Counter(r['split'] for r in read['rows'])),
 }


def ipa_matrix(rows, store_dir, manifest, version, dictionary, g1, corpus, affected):
 """The seventeen diagnostics, with the affected rows recomputed.

 Unaffected rows are copied from the store and not recomputed. That is not an
 optimization: recomputing them would produce the same vector by construction,
 and copying makes it impossible for this module to perturb a row the version
 does not touch.
 """
 base = aligned_store(store_dir / manifest['features'], rows)['ipa']
 if base.shape != (len(rows), IPA_WIDTH):
  raise ValueError(f'the ipa block is {base.shape} and not {(len(rows), IPA_WIDTH)}')
 out = np.array(base, dtype=float)
 vocabulary = json.loads((store_dir / manifest['logits_vocabulary']).read_text())
 vocab, blank_id = vocabulary['vocabulary'], vocabulary['blank_id']
 logits_dir = store_dir / manifest['logits_directory']
 touched = []
 for index, missing in sorted(affected.items()):
  row = rows[index]
  phones, _ = phones_for(row, version, dictionary, g1, corpus)
  logits = logits_of(logits_dir, row['recording_id'])
  if logits.shape[0] != int(row['frames']):
   raise ValueError(
       f'the saved logits of {row["recording_id"]} have {logits.shape[0]} '
       f'frames and the store records {row["frames"]}. The diagnostics are '
       f'computed over frames, so a store and a logits file that disagree '
       f'would give a vector of neither')
  vector, _ = phone_evidence(logits, vocab, blank_id, phones,
                             duration_of(row['audio_path']))
  out[index] = np.asarray(vector, float)
  touched.append(row['recording_id'])
 return out, touched


SAMPLE_RATE = 16000


def duration_of(audio_path):
 """The duration the release passes to phone_evidence, read from the audio.

 `speech/pronunciation/fusion.py` calls `phone_evidence(..., len(waveform)/16000)`
 and so do the two training scripts, so the duration of that feature is the
 length of the audio and nothing else.

 This is not the `duration_s` the store records. `contrib/X4/extract.py` writes
 that field as `len(frames) * stride_samples / 16000`, which is the frame grid
 and is shorter: for 014190114 the field is 3.02 and the audio is 3.04, one
 frame period apart, because the encoder drops a final partial window. contrib/X4
 measured the same gap from its own side, 0.01 s in 1,238 recordings and 0.02 s
 in 1,262 of the training store.

 Reading the field instead of the audio is what the first version of this file
 did, and it moved `greedy_tokens_per_second` and
 `reference_tokens_per_second` in every affected row: 6.291391 against the
 store's 6.250000 for that recording. Two of the seventeen diagnostics were
 therefore wrong in all three versions, which is a difference between versions
 of nothing and a difference against the release of something.
 """
 with wave.open(str(audio_path)) as f:
  if f.getframerate() != SAMPLE_RATE:
   raise ValueError(f'{audio_path} is at {f.getframerate()} Hz and the release '
                    f'divides by {SAMPLE_RATE}')
  return f.getnframes() / SAMPLE_RATE


def aligned_store(features_path, rows):
 """The store, with its rows shown to be these rows, in this order.

 THE POSITIONAL ASSUMPTION THIS REPLACES. Everything in this file is aligned
 by position: the truth vector, the speaker labels, the split, the design
 matrix and the row-by-row comparison with the stored ipa block all index the
 store with the index of a manifest row. The store carries `recording_ids` and
 nothing read it.

 A store written from a different ordering of the same recordings would
 therefore have produced a complete run of figures about the wrong rows, and
 the one check that looks like it would catch it does not: R0 against the
 stored block compares the store's row with the vector rebuilt for the
 manifest's row at the same index, so under a permutation it compares two rows
 that are both wrong together and the largest difference it reports is the
 difference between two unrelated recordings, which is a refusal for the wrong
 reason or, where the two happen to be close, no refusal at all.

 This is cheap, it is exact, and it fires on the only thing it could fire on.
 """
 store = np.load(features_path)
 if 'recording_ids' not in store:
  raise ValueError(
      f'{features_path} holds {sorted(store)} and no recording_ids, so the '
      f'rows of this store cannot be shown to be the rows of the manifest and '
      f'every figure of this reading would rest on their order matching')
 ids = [str(one) for one in store['recording_ids']]
 want = [row['recording_id'] for row in rows]
 if len(ids) != len(want):
  raise ValueError(
      f'{features_path} holds {len(ids)} rows and the manifest has {len(want)}')
 wrong = [i for i in range(len(want)) if ids[i] != want[i]]
 if wrong:
  first = wrong[0]
  raise ValueError(
      f'the store and the manifest are not in the same order: row {first} is '
      f'{ids[first]!r} in the store and {want[first]!r} in the manifest, and '
      f'{len(wrong)} of {len(want)} rows differ. Every figure here is indexed '
      f'by position, so this is not a mismatch to work around')
 return store


def check_r0_reproduces_store(rows, store_dir, manifest, dictionary, affected):
 """R0 is the release treatment, so it has to give the block the store holds.

 The store's ipa block was written by the release path over these same logits
 and these same references, and R0 rebuilds it. Every value has to come back,
 and this refuses on any difference rather than on a tolerance, which is what
 contrib/X4/PROTOCOL.md asks of itself for the same reason, where it reports
 twenty of twenty rows "bitwise identical over nine array names" with a largest
 absolute difference of 0.0. A line number was given here instead, and it
 pointed at a paragraph about which systems are reported side by side.

 Without this check the run completes and reports. It did: the first run of this
 file gave the accuracy head a development Spearman of -0.0275 under R0 against
 0.8281 under R1, a difference no 22 rows of 2,500 can produce, and the cause
 was two features of those 22 rows computed from the wrong duration. A version
 that cannot reproduce the baseline is not measuring a gain over it.
 """
 base = aligned_store(store_dir / manifest['features'], rows)['ipa']
 vocabulary = json.loads((store_dir / manifest['logits_vocabulary']).read_text())
 logits_dir = store_dir / manifest['logits_directory']
 worst, where, feature = 0.0, None, None
 for index in sorted(affected):
  row = rows[index]
  phones, _ = phones_for(row, 'R0', dictionary, {}, {})
  vector, _ = phone_evidence(logits_of(logits_dir, row['recording_id']),
                             vocabulary['vocabulary'], vocabulary['blank_id'],
                             phones, duration_of(row['audio_path']))
  gap = np.abs(np.asarray(vector, float) - base[index])
  if gap.max() > worst:
   worst, where = float(gap.max()), row['recording_id']
   feature = FEATURE_NAMES[int(gap.argmax())]
 if worst:
  raise ValueError(
      f'R0 does not reproduce the ipa block the store holds. The largest '
      f'difference is {worst:.4e} in {feature} of {where}, over '
      f'{len(affected)} affected rows. R0 is the release treatment, so a '
      f'difference here is a defect of this file and not a result, and every '
      f'gain this module would report is a gain over something the release '
      f'does not compute')
 return {'rows': len(affected), 'largest_difference': worst}


def logits_of(logits_dir, recording_id):
 """The saved PhoneticXeus logits of one recording.

 The store keys them by the sha256 of the recording id, in an npz under the name
 `logits`, which is the convention of whatever wrote them and of
 contrib/X4, which reads them. An earlier form of this file looked for
 `<recording_id>.npy` and died on the first affected row with a
 FileNotFoundError that named a path and not a cause.
 """
 key = hashlib.sha256(recording_id.encode()).hexdigest()
 path = logits_dir / f'{key}.npz'
 if not path.exists():
  raise ValueError(
      f'no saved logits for {recording_id} at {path}. The store keys them by '
      f'the sha256 of the recording id, so a missing file means this store was '
      f'not written by the extraction of the test module')
 with np.load(path) as f:
  if 'logits' not in f:
   raise ValueError(f'{path} holds {sorted(f)} and not an array named logits')
  return np.asarray(f['logits'])


def design_of(store, blocks, ipa):
 parts, widths = [], []
 for name in blocks:
  array = ipa if name == 'ipa' else np.asarray(store[name], float)
  parts.append(np.asarray(array, float))
  widths.append((name, array.shape[1]))
 gain = np.concatenate([np.full(w, np.sqrt(2048 / (IPA_WIDTH if n == 'ipa' else w)))
                        for n, w in widths])
 return np.concatenate(parts, 1), gain


def fit_and_predict(train_x, train_y, test_x, gain, alpha):
 w = np.full(len(train_x), 1.0 / len(train_x))
 mean, scale, intercept, coefs = weighted_fit(train_x, train_y, w, [alpha], gain)
 z = (test_x - mean) / scale * gain
 return z @ coefs[alpha] + intercept


def check_constructs_without_ipa(predictions):
 """Fluency and prosody read no reference phone, so they cannot move.

 `reproduce.train.FIXED` gives fluency and prosody the blocks xeus and xlsr.
 Neither depends on the reference, so a version that changes only the phones of
 a missing word has to leave those two predictions bitwise unchanged. If it does
 not, a substitution has reached a design matrix it has no business in, and
 every figure of this run is suspect rather than merely wrong in one cell.
 """
 for construct in CONSTRUCTS:
  if 'ipa' in FIXED[construct]:
   continue
  reference = predictions['R0'][construct]
  for version in VERSIONS[1:]:
   other = predictions[version][construct]
   if not np.array_equal(reference, other):
    worst = float(np.max(np.abs(np.asarray(other) - np.asarray(reference))))
    raise ValueError(
        f'{construct} reads {FIXED[construct]}, which no reference phone '
        f'touches, and {version} moved it against R0 by up to {worst:.3e}. A '
        f'version of this module may only change the ipa block, so this is a '
        f'leak and not a result')
 return True


# A correlation needs two rows. The affected subset of the development partition
# has one, because 21 of the 22 affected references of the training store are in
# the training split, so the subset analysis the protocol asks for is a reading
# of the test partition, where there are 17. A subset too small to correlate is
# reported as that and not as a NaN: `reproduce.train.save` and this file both
# write json with allow_nan false, so a NaN here is a crash at the end of the
# run, and the first version of this file crashed exactly there.
MINIMUM_ROWS = 2


def rates_of(predicted, truth, subset):
 """Pearson and Spearman on every row and on the affected rows alone."""
 out = {}
 for label, index in (('all', np.arange(len(truth))), ('affected', np.asarray(subset, int))):
  if len(index) < MINIMUM_ROWS:
   out[label] = {'rows': int(len(index)),
                 'not_computable': f'a correlation needs {MINIMUM_ROWS} rows'}
   continue
  out[label] = {'rows': int(len(index)),
                'pearson': pearson(predicted[index], truth[index]),
                'spearman': spearman(predicted[index], truth[index])}
 return out


def gain_interval(a, b, truth, draws, index, statistic):
 """The paired bootstrap of one version's gain over another, on the same draws."""
 values = []
 keep = set(int(i) for i in index)
 for draw in draws:
  rows = np.asarray([i for i in draw if int(i) in keep], int)
  if len(rows) < 2:
   values.append(float('nan')); continue
  values.append(statistic(a[rows], truth[rows]) - statistic(b[rows], truth[rows]))
 return interval(values)


def self_check():
 """Properties, each one a defect this file could have had."""
 # 0. A column against a row is the defect that cost this module two runs. The
 # release fit returns (n, 1) and the human scores are (n,), and the product of
 # those broadcasts to (n, n). Flattened the pair correlates at 0.9947 and
 # unflattened the first version of this file returned 8.11e-17.
 column = np.array([[1.0], [2.0], [3.0], [4.0]])
 row = np.array([1.0, 2.0, 3.0, 4.5])
 got = pearson(column, row)
 if abs(got - pearson(column.ravel(), row)) > 1e-12:
  raise AssertionError(f'a column against a row gave {got}, so it is not flattened')
 if got < 0.9:
  raise AssertionError(f'a near-perfect pair correlated at {got}')
 if abs(spearman(column, row) - 1.0) > 1e-12:
  raise AssertionError('spearman did not flatten its inputs')
 # Two lengths are refused and not broadcast.
 try:
  pearson(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
 except ValueError as e:
  if 'is not a correlation' not in str(e):
   raise AssertionError(f'refused for the wrong reason: {e}')
 else:
  raise AssertionError('a correlation of three values against two was computed')
 # 1. The rank form handles ties the way a mid-rank should.
 got = ranks([3.0, 1.0, 1.0, 2.0]).tolist()
 if got != [4.0, 1.5, 1.5, 3.0]:
  raise AssertionError(f'ranks gave {got}')
 # 2. Spearman of a monotone but non-linear pair is exactly one.
 if abs(spearman([1, 2, 3, 4], [1, 8, 27, 64]) - 1.0) > 1e-12:
  raise AssertionError('spearman is not one on a monotone pair')
 # 3. Pearson of the same pair is not one, so the two are not the same function.
 if abs(pearson([1, 2, 3, 4], [1, 8, 27, 64]) - 1.0) < 1e-6:
  raise AssertionError('pearson agreed with spearman on a non-linear pair')
 # 4. A disagreement between the store and the recomputed unknown words is
 # refused, because every version rests on agreeing which words are missing.
 rows = [{'recording_id': 'a', 'reference_text': 'WE CALL IT BEAR',
          'unknown_words': ['bear']}]
 try:
  affected_rows(rows, {'we': ['W', 'IY'], 'call': ['K'], 'it': ['IH'], 'bear': ['B']})
 except ValueError as e:
  if 'different dictionary' not in str(e):
   raise AssertionError(f'refused for the wrong reason: {e}')
 else:
  raise AssertionError('a store that claims an unknown word the dictionary has '
                       'was accepted')
 # 5. The same rows with an honest store pass and report the missing word.
 found = affected_rows([{'recording_id': 'a', 'reference_text': 'WE CALL IT BEAR',
                         'unknown_words': ['bear']}],
                       {'we': ['W'], 'call': ['K'], 'it': ['IH']})
 if found != {0: ['bear']}:
  raise AssertionError(f'affected_rows gave {found}')
 # 6. A version with no phones for a missing word is refused rather than
 # falling back to the placeholder, which would make it a copy of R0.
 row = {'recording_id': 'a', 'reference_text': 'WE CALL IT BEAR'}
 dictionary = {'we': ['W'], 'call': ['K'], 'it': ['IH']}
 try:
  phones_for(row, 'R1', dictionary, {}, {})
 except ValueError as e:
  if 'no phones in' not in str(e):
   raise AssertionError(f'refused for the wrong reason: {e}')
 else:
  raise AssertionError('R1 accepted a missing word it had no pronunciation for')
 # 7. R0 keeps the placeholder and R1 replaces exactly it, leaving the covered
 # words as the release produced them.
 r0, _ = phones_for(row, 'R0', dictionary, {'bear': ['B', 'EH', 'R']}, {})
 r1, _ = phones_for(row, 'R1', dictionary, {'bear': ['B', 'EH', 'R']}, {})
 if '<UNKNOWN:bear>' not in r0:
  raise AssertionError(f'R0 lost the placeholder: {r0}')
 if r1 != ['W', 'K', 'IH', 'B', 'EH', 'R']:
  raise AssertionError(f'R1 gave {r1}')
 if r0[:3] != r1[:3]:
  raise AssertionError('R1 changed a word the dictionary covers')
 # 8. R2 reads the corpus by occurrence and not the G1 table, so the upper
 # bound is not silently the candidate.
 corpus = {'a': {3: ['B_B', 'EY_I', 'R_E']}}
 r2, _ = phones_for(row, 'R2', dictionary, {'bear': ['B', 'EH', 'R']}, corpus)
 if r2[-3:] != ['B', 'EY', 'R']:
  raise AssertionError(f'R2 gave {r2}, so it read the G1 table or kept markers')
 # 8b. The occurrence is what R2 reads, not the word. Two recordings of the
 # same spelling with different corpus phones have to give different references,
 # which is the henny case and five of the fifteen phone edits of the other half.
 two = {'a': {3: ['B_B', 'EY_E']}, 'b': {3: ['B_B', 'IH_E']}}
 first, _ = phones_for(row, 'R2', dictionary, {}, two)
 second, _ = phones_for(dict(row, recording_id='b'), 'R2', dictionary, {}, two)
 if first[-1] == second[-1]:
  raise AssertionError('R2 gave the same phones for two occurrences the corpus '
                       'transcribes differently, so it is substituting by word')
 # 8c. Two missing words in one reference, at different indices, each with its
 # own corpus phones. A single-entry table cannot tell a lookup by index from
 # taking the recording's first value, and the form of this property before
 # 4 December could not: it had one index per recording, so a substitution that
 # read the first value of the recording passed it.
 pair_row = {'recording_id': 'c', 'reference_text': 'BEAR AND LIYA'}
 pair_dict = {'and': ['AE', 'N', 'D']}
 pair_corpus = {'c': {0: ['B_B', 'EH_I', 'R_E'], 2: ['L_B', 'IY_I', 'AH_E']}}
 got, _ = phones_for(pair_row, 'R2', pair_dict, {}, pair_corpus)
 if got != ['B', 'EH', 'R', 'AE', 'N', 'D', 'L', 'IY', 'AH']:
  raise AssertionError(f'R2 gave {got} for two missing words at indices 0 and 2, '
                       f'so it is not reading the corpus by word index')
 # 8d. The same shape for R1, which substitutes by word and not by position. A
 # table of one entry could not tell that apart from taking its first value
 # either, so this one carries two words and the wrong one is detectable.
 pair_g1 = {'bear': ['B', 'IY', 'R'], 'liya': ['L', 'AY', 'AH']}
 got, _ = phones_for(pair_row, 'R1', pair_dict, pair_g1, {})
 if got != ['B', 'IY', 'R', 'AE', 'N', 'D', 'L', 'AY', 'AH']:
  raise AssertionError(f'R1 gave {got} for two missing words, so it is not '
                       f'looking each one up by its spelling')
 # 9. The leak check passes when the two constructs without ipa are identical
 # and refuses when one of them moves by a single value.
 quiet = {v: {'accuracy': np.array([1.0, 2.0]), 'fluency': np.array([3.0, 4.0]),
              'prosody': np.array([5.0, 6.0])} for v in VERSIONS}
 quiet['R1']['accuracy'] = np.array([9.0, 9.0])
 check_constructs_without_ipa(quiet)
 quiet['R2']['fluency'] = np.array([3.0, 4.0 + 1e-9])
 try:
  check_constructs_without_ipa(quiet)
 except ValueError as e:
  if 'leak and not a result' not in str(e):
   raise AssertionError(f'refused for the wrong reason: {e}')
 else:
  raise AssertionError('a version that moved fluency was accepted, and fluency '
                       'reads no reference phone')
 # 10. The draws are reproducible and cover the speakers, and two seeds differ.
 speakers = ['s1'] * 3 + ['s2'] * 2 + ['s3']
 first = speaker_draws(speakers, reps=4)
 if [d.tolist() for d in first] != [d.tolist() for d in speaker_draws(speakers, reps=4)]:
  raise AssertionError('the draws are not reproducible under a fixed seed')
 if all(len(d) == len(speakers) for d in first) is False:
  pass  # a cluster bootstrap need not preserve the row count
 if [d.tolist() for d in first] == [d.tolist() for d in speaker_draws(speakers, reps=4, seed=43)]:
  raise AssertionError('two seeds gave the same draws')
 # 11. The interval reports exclusion of zero only when it holds.
 if interval([0.1, 0.2, 0.3])['excludes_zero'] is not True:
  raise AssertionError('an interval above zero did not say so')
 if interval([-0.1, 0.0, 0.1])['excludes_zero'] is not False:
  raise AssertionError('an interval straddling zero said it excludes zero')
 # 12. The G1 table is read from the key the report really carries, and a word
 # the reading needs but the report lacks is refused by name. The key this file
 # first used, g1_corpus_words, has never existed in any report.
 report = {'corpus_words': {'per_word': [
     {'word': 'henny', 'G1': ['HH', 'EH', 'N', 'IY']},
     {'word': 'liya', 'G1': ['L', 'IY', 'AH']}]}}
 if g1_table(report, {'henny'}) != {'henny': ['HH', 'EH', 'N', 'IY'],
                                    'liya': ['L', 'IY', 'AH']}:
  raise AssertionError('g1_table did not read corpus_words.per_word')
 try:
  g1_table(report, {'henny', 'birdbath'})
 except ValueError as e:
  if 'birdbath' not in str(e):
   raise AssertionError(f'refused without naming the missing word: {e}')
 else:
  raise AssertionError('a report missing a word the reading needs was accepted, '
                       'and R1 would have been built from an incomplete table')
 if g1_table({'corpus_words': {'per_word': []}}, set()) != {}:
  raise AssertionError('an empty table should be empty and not an error when '
                       'nothing is needed')
 # 13. A subset too small to correlate is reported and not returned as a NaN,
 # because this file writes json with allow_nan false and the first version of
 # it computed every figure and then crashed on the write.
 small = rates_of(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]), [1])
 if 'not_computable' not in small['affected']:
  raise AssertionError(f'a one-row subset gave {small["affected"]}')
 if small['affected'].get('rows') != 1:
  raise AssertionError('the row count of a subset too small was lost')
 if abs(small['all']['pearson'] - 1.0) > 1e-12:
  raise AssertionError('the full set should still be computed')
 for value in small['affected'].values():
  if isinstance(value, float) and np.isnan(value):
   raise AssertionError('a NaN reached the report, which cannot be written')
 json.dumps(small, allow_nan=False)
 # 14. The duration is the length of the audio and not the frame grid, which
 # is the defect that made two of the seventeen diagnostics wrong in every
 # version of the first run. A synthetic wav of 48,640 samples at 16 kHz is
 # 3.04 s, and the store's own duration_s for the recording this was found on
 # is 3.02, so a reader of that field gets a different number.
 import tempfile
 with tempfile.TemporaryDirectory() as where:
  path = Path(where) / 'probe.wav'
  with wave.open(str(path), 'wb') as f:
   f.setnchannels(1); f.setsampwidth(2); f.setframerate(SAMPLE_RATE)
   f.writeframes(b'\x00\x00' * 48640)
  got = duration_of(path)
  if abs(got - 3.04) > 1e-12:
   raise AssertionError(f'duration_of gave {got} for 48,640 samples at 16 kHz')
  if abs(got - 151 * 0.02) < 1e-12:
   raise AssertionError('duration_of returned the frame grid and not the audio')
  # A file at another rate is refused rather than divided by 16,000 anyway.
  other = Path(where) / 'wrong-rate.wav'
  with wave.open(str(other), 'wb') as f:
   f.setnchannels(1); f.setsampwidth(2); f.setframerate(8000)
   f.writeframes(b'\x00\x00' * 8000)
  try:
   duration_of(other)
  except ValueError as e:
   if '8000 Hz' not in str(e):
    raise AssertionError(f'refused for the wrong reason: {e}')
  else:
   raise AssertionError('a file at 8 kHz was divided by 16,000')
 # 15. The store is indexed by position everywhere, so its order has to be
 # shown and not assumed. A store whose ids are the right ids in the wrong
 # order is refused, one without ids at all is refused, and the matching case
 # passes, because a guard that refuses everything is not a guard.
 with tempfile.TemporaryDirectory() as where:
  three = [{'recording_id': 'aaa'}, {'recording_id': 'bbb'},
           {'recording_id': 'ccc'}]
  right = Path(where) / 'right.npz'
  np.savez(right, ipa=np.zeros((3, IPA_WIDTH)),
           recording_ids=np.array(['aaa', 'bbb', 'ccc']))
  if 'recording_ids' not in aligned_store(right, three):
   raise AssertionError('a store in the right order was not returned whole')
  moved = Path(where) / 'permuted.npz'
  np.savez(moved, ipa=np.zeros((3, IPA_WIDTH)),
           recording_ids=np.array(['aaa', 'ccc', 'bbb']))
  try:
   aligned_store(moved, three)
  except ValueError as e:
   if "row 1 is 'ccc'" not in str(e) or '2 of 3' not in str(e):
    raise AssertionError(f'refused without naming the row or the count: {e}')
  else:
   raise AssertionError('a store holding the right recordings in the wrong '
                        'order was accepted, and every figure of the run '
                        'would be about the wrong rows')
  bare = Path(where) / 'no-ids.npz'
  np.savez(bare, ipa=np.zeros((3, IPA_WIDTH)))
  try:
   aligned_store(bare, three)
  except ValueError as e:
   if 'no recording_ids' not in str(e):
    raise AssertionError(f'refused for the wrong reason: {e}')
  else:
   raise AssertionError('a store that cannot be checked for order was '
                        'accepted as though it had been checked')
  short = Path(where) / 'short.npz'
  np.savez(short, ipa=np.zeros((2, IPA_WIDTH)),
           recording_ids=np.array(['aaa', 'bbb']))
  try:
   aligned_store(short, three)
  except ValueError as e:
   if '2 rows' not in str(e):
    raise AssertionError(f'refused for the wrong reason: {e}')
  else:
   raise AssertionError('a store with fewer rows than the manifest passed')
 print(f'self-check ok: 19 cases')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--self-check', action='store_true')
 ap.add_argument('--store', type=Path, help='the X4 feature store of train and validation')
 ap.add_argument('--dictionary', type=Path)
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--pronunciations', type=Path,
                 help='the json written by pronounce.py, for the G1 table')
 ap.add_argument('--alpha', type=float, default=None,
                 help='one release penalty. Omitted, every penalty of ALPHAS is reported')
 ap.add_argument('--output', type=Path)
 a = ap.parse_args()
 if a.self_check:
  self_check(); return 0
 for name in ('store', 'dictionary', 'corpus', 'pronunciations', 'output'):
  if getattr(a, name) is None:
   ap.error(f'--{name.replace("_", "-")} is required unless --self-check')
 self_check()

 # THE INVOCATION, into the log, so the log says which inputs were read.
 print('argv: %s' % cleaned_argv(sys.argv[1:]), flush=True)
 manifest = json.loads((a.store / 'manifest.json').read_text())
 rows = manifest['rows']
 dictionary = load_dictionary(a.dictionary)
 affected = affected_rows(rows, dictionary)
 same = check_r0_reproduces_store(rows, a.store, manifest, dictionary, affected)
 print(f'R0 reproduces the stored ipa block on all {same["rows"]} affected rows, '
       f'largest difference {same["largest_difference"]:.3e}', flush=True)
 print(f'{len(rows)} rows, {len(affected)} with a word outside the dictionary of '
       f'{len(dictionary)} entries', flush=True)
 by_split = Counter(rows[i]['split'] for i in affected)
 print(f'  affected by split: {dict(by_split)}', flush=True)

 g1 = g1_table(json.loads(a.pronunciations.read_text()), set(
     w for words in affected.values() for w in words))
 corpus = pronounce.corpus_canonical(a.corpus)

 store = aligned_store(a.store / manifest['features'], rows)
 truth = np.asarray([r['targets'] for r in rows], float)
 speakers = [r['speaker_id'] for r in rows]
 split = np.asarray([r['split'] for r in rows])
 train = np.flatnonzero(split == 'train')
 evaluate = np.flatnonzero(split == 'validation')
 if not len(train) or not len(evaluate):
  raise SystemExit(f'the store has {len(train)} train and {len(evaluate)} '
                   f'validation rows and this reading needs both')
 subset = [int(np.flatnonzero(evaluate == i)[0]) for i in sorted(affected)
           if i in set(evaluate.tolist())]
 print(f'  fitting on {len(train)} train rows, reading {len(evaluate)} validation '
       f'rows of which {len(subset)} are affected', flush=True)

 alphas = [a.alpha] if a.alpha is not None else list(ALPHAS)
 draws = speaker_draws([speakers[i] for i in evaluate])
 out = {'schema_version': 'x9-agreement-v1', 'store': store_identity(a.store),
        'rows': len(rows), 'affected': {int(k): v for k, v in affected.items()},
        'affected_by_split': dict(by_split), 'alphas': alphas,
        'resamples': RESAMPLES, 'seed': SEED, 'versions': {}}

 for alpha in alphas:
  predictions = {}
  for version in VERSIONS:
   ipa, touched = ipa_matrix(rows, a.store, manifest, version, dictionary,
                             g1, corpus, affected)
   if len(touched) != len(affected):
    raise SystemExit(f'{version} recomputed {len(touched)} rows of {len(affected)}')
   predictions[version] = {}
   for j, construct in enumerate(CONSTRUCTS):
    x, gain = design_of(store, FIXED[construct], ipa)
    predictions[version][construct] = fit_and_predict(
        x[train], truth[train, j], x[evaluate], gain, alpha)
   print(f'  alpha {alpha}: {version} fitted on {len(touched)} recomputed rows',
         flush=True)
  check_constructs_without_ipa(predictions)
  entry = {}
  for version in VERSIONS:
   entry[version] = {c: rates_of(predictions[version][c], truth[evaluate, j], subset)
                     for j, c in enumerate(CONSTRUCTS)}
  entry['gains'] = {}
  for j, construct in enumerate(CONSTRUCTS):
   for pair in (('R1', 'R0'), ('R2', 'R0'), ('R2', 'R1')):
    for name, statistic in (('spearman', spearman), ('pearson', pearson)):
     for label, index in (('all', np.arange(len(evaluate))),
                          ('affected', np.asarray(subset, int))):
      if len(index) < MINIMUM_ROWS:
       continue
      key = f'{construct}/{pair[0]}-{pair[1]}/{name}/{label}'
      entry['gains'][key] = gain_interval(
          predictions[pair[0]][construct], predictions[pair[1]][construct],
          truth[evaluate, j], draws, index, statistic)
  out['versions'][str(alpha)] = entry
  acc = {v: entry[v]['accuracy']['all']['spearman'] for v in VERSIONS}
  print(f'  alpha {alpha}: accuracy Spearman on all validation rows '
        + '  '.join(f'{v} {acc[v]:.4f}' for v in VERSIONS), flush=True)

 a.output.parent.mkdir(parents=True, exist_ok=True)
 a.output.write_text(json.dumps(out, indent=1, allow_nan=False) + '\n')
 print('written: %s' % cleaned_argv([str(a.output)]), flush=True)
 return 0


if __name__ == '__main__':
 raise SystemExit(main())
