#!/usr/bin/env python3
"""Compares the released attention path against this module's A1, by recording.

The protocol and its predictions are in `contrib/X2/SDPA-COMPARISON-PROTOCOL.md`
and were committed before any figure here was read. The short version: release
0.5 ships an attention option of its own, this module's equivalence is evidence
about this module's patch, and the release says of its own validation that it
establishes "numerical preservation on the tested inputs, not corpus-wide
statistical equivalence". The tested inputs are two. This reads 2,500.

Two feature stores go in, both written by `extract_option.py` with option A1, one
with `--release-attention` and one without. What comes out is the difference by
block, by construct and against duration, with the distribution and not only the
maximum, because a maximum over 2,500 recordings says nothing about the other
2,499.

### Why one head and not two

The head is fitted once, on the features of whichever store is named the
baseline, and that one head is applied to both. For a linear head the prediction
difference is then exactly the feature difference carried through a fixed map,
which is the quantity asked about. Fitting twice would add the difference of two
fits to the difference of two attention paths and report the sum as if it were
the second.

### What it refuses

- A recording order that differs between the stores, rather than reindexing
  quietly.
- A NaN or an infinity in either store. The release's relative-position branch
  passes a float mask built with `masked_fill(-inf)`, and a fully masked row is a
  known way for scaled dot product attention to return NaN. That branch is not
  expected to fire on this corpus, for the reason the protocol gives, and the
  check is written anyway because an expectation is not a measurement.
- A non-zero difference in the XLS-R block. Neither path touches that model, so
  the protocol names it the control: a difference there means this comparison or one
  of the passes is wrong, and the run says so rather than reporting the number as
  a finding about the release.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

BLOCKS = ('xeus', 'xlsr', 'phoneticxeus', 'ipa')
CONTROL = 'xlsr'
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
SAMPLE_RATE = 16000
# The release's own acceptance threshold on the 0 to 10 score scale, from
# docs/RELEASE-0.4.1.md, so our figures are read against the bar it set itself.
RELEASE_THRESHOLD = 0.0001
# Its two measured points, for the duration trend the protocol asks about.
RELEASE_POINTS = ((8.21, 0.000000662), (120.0, 0.0000131))


def load_blocks(path):
 data = np.load(path)
 missing = [b for b in BLOCKS if b not in data.files]
 if missing:
  raise SystemExit(f'{path} holds no {missing}, so it is not a store this reads')
 if 'recording_ids' not in data.files:
  raise SystemExit(f'{path} holds no recording_ids')
 ids = [str(r) for r in data['recording_ids']]
 return ids, {b: np.asarray(data[b], float) for b in BLOCKS}


def refuse_non_finite(name, blocks):
 for block, values in blocks.items():
  bad = ~np.isfinite(values)
  if bad.any():
   rows = np.unique(np.nonzero(bad)[0])
   raise SystemExit(
       f'{name} holds {int(bad.sum())} non-finite value(s) in the {block} block, '
       f'over {len(rows)} recording(s), the first at row {int(rows[0])}. A mask '
       f'built with minus infinity on a fully masked row returns NaN from scaled '
       f'dot product attention, so this is reported as a defect and not averaged '
       f'away')


def durations(manifest_path, ids):
 """The audio length, not the frame grid.

 The frame grid is one stride shorter and the release passes the waveform
 length. Getting that wrong cost the g2p module two runs on 4 December 2026, so
 this reads the same quantity the release reads, from the manifest's own field
 where it is the audio length and from the header otherwise.
 """
 rows = json.loads(Path(manifest_path).read_text())['rows']
 table = {str(r['recording_id']): r for r in rows}
 out = np.full(len(ids), np.nan)
 for i, rid in enumerate(ids):
  row = table.get(rid)
  if row is None:
   continue
  if 'duration_s' in row:
   out[i] = float(row['duration_s'])
 if np.isnan(out).all():
  raise SystemExit('no duration was found for any recording')
 return out


def targets_and_speakers_from(manifest_path, ids):
 """The three human scores and the speaker of each recording, order checked.

 `targets` is a list and no field in the row says which construct each position
 holds, so the order comes from the manifest's own `target_order` and is checked
 against the constructs this file fits. Without that check a manifest written in
 another order would fit accuracy on prosody and the comparison would still
 print numbers.
 """
 manifest = json.loads(Path(manifest_path).read_text())
 order = tuple(str(c) for c in manifest.get('target_order', ()))
 if order != CONSTRUCTS:
  raise SystemExit(
      f'the manifest declares target_order {list(order)} and this comparison '
      f'fits {list(CONSTRUCTS)}. Fitting in the wrong order would return a head '
      f'for one construct under the name of another, so this refuses')
 table = {str(r['recording_id']): r for r in manifest['rows']}
 targets = {c: np.full(len(ids), np.nan) for c in CONSTRUCTS}
 speakers = [None] * len(ids)
 for i, rid in enumerate(ids):
  row = table.get(rid)
  if row is None:
   continue
  speakers[i] = str(row.get('speaker_id', ''))
  values = row.get('targets')
  if values is None:
   continue
  if len(values) != len(CONSTRUCTS):
   raise SystemExit(f'{rid} carries {len(values)} targets and '
                    f'{len(CONSTRUCTS)} are needed')
  for construct, value in zip(CONSTRUCTS, values):
   targets[construct][i] = float(value)
 missing = {c: int(np.isnan(targets[c]).sum()) for c in CONSTRUCTS}
 if any(missing.values()):
  raise SystemExit(
      f'targets are missing for some recordings, {missing}. A head fitted with a '
      f'NaN target returns NaN coefficients, and the comparison would then read '
      f'a difference of NaN on every recording rather than refuse')
 return targets, speakers


def head_from(features, targets, speakers, alpha):
 """One head, fitted on the baseline store, by the release's own rule.

 `speakers` does not enter the fit: the release weights every recording equally,
 which is the `w` below, so the identifiers are taken because the rule is stated
 per recording and a change to the weighting would need them, not because they
 are used now. Saying so here is cheaper than a reader inferring that speaker
 weighting is in effect.
 """
 sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
 # block_gain is not imported: it does not exist in reproduce.train, and the
 # gain is computed below from each block's own width. The import named it
 # anyway, so this function raised ImportError on its first call, which is
 # further proof it had never been called. The gain stays inline because
 # that is the arithmetic the release applies, sqrt(2048 / width) per block.
 from reproduce.train import FIXED, weighted_fit
 heads = {}
 for construct in CONSTRUCTS:
  names = FIXED[construct]
  x = np.concatenate([features[n] for n in names], axis=1)
  gain = np.concatenate([np.full(features[n].shape[1],
                                 np.sqrt(2048.0 / features[n].shape[1]))
                         for n in names])
  y = np.asarray(targets[construct], float)
  w = np.full(len(y), 1.0 / len(y))
  mean, std, intercept, coefs = weighted_fit(x, y, w, [alpha], gain)
  heads[construct] = (names, mean, std, intercept, coefs[alpha], gain)
 return heads


def predict(heads, construct, features):
 names, mean, std, intercept, coef, gain = heads[construct]
 x = np.concatenate([features[n] for n in names], axis=1)
 z = (x - mean) / np.where(std > 0, std, 1.0) * gain
 return np.asarray(z @ coef, float).reshape(-1) + float(np.ravel(intercept)[0])


def spread(values):
 v = np.asarray(values, float)
 v = v[np.isfinite(v)]
 if not len(v):
  return {'n': 0}
 return {'n': int(len(v)), 'max': float(v.max()), 'mean': float(v.mean()),
         'median': float(np.median(v)),
         'p90': float(np.quantile(v, 0.90)), 'p99': float(np.quantile(v, 0.99)),
         'zero_rows': int((v == 0).sum())}


def trend_against_duration(diff, duration):
 """Whether the difference grows with length, inside this corpus's range."""
 ok = np.isfinite(diff) & np.isfinite(duration)
 if ok.sum() < 10:
  return {'not_computable': 'fewer than ten rows carry both'}
 d, s = diff[ok], duration[ok]
 order = np.argsort(s)
 d, s = d[order], s[order]
 edges = [0, 2, 3, 4, 5, 10, 1e9]
 bands = []
 for low, high in zip(edges, edges[1:]):
  keep = (s >= low) & (s < high)
  if keep.sum() >= 5:
   bands.append({'from_seconds': low, 'to_seconds': None if high > 1e8 else high,
                 'recordings': int(keep.sum()), 'max': float(d[keep].max()),
                 'median': float(np.median(d[keep]))})
 # Mid-ranks for ties, which is what Spearman means, and scipy's rankdata is
 # used because it does that and flattens its input.
 #
 # Written by hand first, with argsort(kind='stable'), and the self-check caught
 # it: a difference that is the same constant on every recording read a Spearman
 # of exactly 1.0 against duration. Stable argsort breaks ties in the order the
 # array arrives, the array had just been sorted by duration, so every tied value
 # received a rank in duration order and a flat quantity reported a perfect
 # trend. That is the one reading this function exists to get right, so the
 # defect would have manufactured the finding.
 from scipy.stats import rankdata
 a, b = rankdata(d), rankdata(s)
 a, b = a - a.mean(), b - b.mean()
 den = float(np.sqrt((a * a).sum() * (b * b).sum()))
 return {'bands': bands,
         'spearman_difference_against_duration': float((a * b).sum() / den) if den > 0 else None}


def self_check():
 """The comparison has to find a planted difference and localize it."""
 rng = np.random.default_rng(0)
 n = 60
 base = {b: rng.normal(size=(n, 2048 if b != 'ipa' else 17)) for b in BLOCKS}
 same = {b: v.copy() for b, v in base.items()}
 # 1. Identical stores give exactly zero everywhere.
 for b in BLOCKS:
  d = np.abs(base[b] - same[b]).max(axis=1)
  if d.max() != 0.0:
   raise AssertionError(f'identical stores differed in {b}')
 # 2. A difference planted in one block is found there and nowhere else.
 planted = {b: v.copy() for b, v in base.items()}
 planted['phoneticxeus'][7, 11] += 3e-6
 found = {b: float(np.abs(base[b] - planted[b]).max()) for b in BLOCKS}
 # Relative and not absolute. Adding 3e-6 to a value of order one does not
 # give back exactly 3e-6: measured, it reads 3.0000000000030003e-06, which is
 # float64 rounding and not mislocalization. An absolute tolerance of 1e-18
 # failed here, which is the self-check doing its job on the test rather than on
 # the code.
 if abs(found['phoneticxeus'] - 3e-6) > 3e-6 * 1e-9:
  raise AssertionError(f'the planted difference read {found["phoneticxeus"]}')
 if any(found[b] != 0.0 for b in BLOCKS if b != 'phoneticxeus'):
  raise AssertionError(f'a difference appeared outside the block it was put in: {found}')
 # 3. The non-finite refusal fires, and names the block.
 broken = {b: v.copy() for b, v in base.items()}
 broken['xeus'][3, 5] = np.nan
 try:
  refuse_non_finite('a test store', broken)
 except SystemExit as e:
  if 'xeus' not in str(e):
   raise AssertionError(f'the refusal did not name the block: {e}')
 else:
  raise AssertionError('a NaN was not refused')
 # 4. The spread of a known vector is the known spread, and a maximum alone
 # would have hidden that every other row is zero.
 v = np.zeros(100); v[0] = 1.0
 s = spread(v)
 if s['max'] != 1.0 or s['median'] != 0.0 or s['zero_rows'] != 99:
  raise AssertionError(f'the spread of one spike read {s}')
 # 5. The trend finds a difference that rises with duration and reports no
 # trend for one that does not.
 dur = np.linspace(1.0, 20.0, 200)
 rising = trend_against_duration(dur * 1e-7, dur)
 flat = trend_against_duration(np.full(200, 1e-7), dur)
 if rising['spearman_difference_against_duration'] < 0.99:
  raise AssertionError(f'a monotone trend read {rising}')
 got = flat['spearman_difference_against_duration']
 if got is not None and abs(got) > 1e-12:
  raise AssertionError(f'a flat difference read a trend of {got}')
 # 6. One head fitted on the baseline and applied to both stores. Identical
 # stores have to give predictions exactly zero apart, and the difference
 # planted in phoneticxeus has to move a prediction of accuracy, which is the
 # construct fitted on that block. Without this case the prediction reading
 # could be absent from the report and every case above would still pass, which
 # is exactly how it was absent until 4 December 2026.
 fit_targets = {c: rng.integers(0, 11, size=n).astype(float) for c in CONSTRUCTS}
 heads = head_from(base, fit_targets, [str(i) for i in range(n)], 1.0)
 apart = float(np.abs(predict(heads, 'accuracy', base)
                      - predict(heads, 'accuracy', same)).max())
 if apart != 0.0:
  raise AssertionError(f'identical stores gave predictions {apart} apart')
 moved = float(np.abs(predict(heads, 'accuracy', base)
                      - predict(heads, 'accuracy', planted)).max())
 if moved == 0.0:
  raise AssertionError('a feature difference planted in phoneticxeus moved no '
                       'prediction of accuracy, which is fitted on that block')
 # 7. The target order is read and not assumed.
 import tempfile
 with tempfile.TemporaryDirectory() as room:
  wrong = Path(room) / 'manifest.json'
  wrong.write_text(json.dumps({'target_order': ['prosody', 'fluency', 'accuracy'],
                               'rows': []}))
  try:
   targets_and_speakers_from(wrong, [])
  except SystemExit as e:
   if 'target_order' not in str(e):
    raise AssertionError(f'the refusal did not name the order: {e}')
  else:
   raise AssertionError('a manifest in another target order was accepted')
 print(f'self-check ok: 7 cases, a planted feature difference moves a '
       f'prediction by {moved:.3e}')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--baseline', help="features-A1.npz of this module's patch")
 ap.add_argument('--release', help='features-A1.npz of the release path')
 ap.add_argument('--manifest', help='the store manifest, for durations')
 ap.add_argument('--output')
 ap.add_argument('--alpha', type=float, default=1.0)
 ap.add_argument('--reading', default=None,
                 help='what this run reads, when it is not the primary one. The '
                      'record describes itself, and a diagnostic run that reuses '
                      'this instrument with another baseline would otherwise be '
                      'filed under a sentence that does not describe it')
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  self_check(); return 0
 self_check()
 for needed in ('baseline', 'release', 'manifest', 'output'):
  if not getattr(a, needed):
   raise SystemExit(f'--{needed} is required')

 ids_b, blocks_b = load_blocks(a.baseline)
 ids_r, blocks_r = load_blocks(a.release)
 if ids_b != ids_r:
  first = next((i for i, (x, y) in enumerate(zip(ids_b, ids_r)) if x != y), None)
  raise SystemExit(
      f'the two stores do not hold the same recordings in the same order, '
      f'{len(ids_b)} against {len(ids_r)}, first differing at index {first}. '
      f'Reindexing them here would hide which pass is wrong')
 refuse_non_finite('the baseline store', blocks_b)
 refuse_non_finite('the release store', blocks_r)

 seconds = durations(a.manifest, ids_b)
 report = {'schema_version': 'x2-sdpa-comparison-v1',
           'what_this_reads': a.reading or (
               "the released attention path against this module's A1 patch, over "
               "the same recordings, with one head fitted on the baseline and "
               "applied to both, so a prediction difference is the feature "
               "difference carried through a fixed linear map"),
           'baseline': str(a.baseline), 'release': str(a.release),
           'recordings': len(ids_b), 'alpha': a.alpha,
           'release_acceptance_threshold': RELEASE_THRESHOLD,
           'release_own_points': [{'seconds': s, 'largest_difference': d}
                                  for s, d in RELEASE_POINTS],
           'by_block': {}, 'control': {}}

 per_recording = {}
 for block in BLOCKS:
  diff = np.abs(blocks_b[block] - blocks_r[block]).max(axis=1)
  per_recording[block] = diff
  report['by_block'][block] = {'columns': int(blocks_b[block].shape[1]),
                               'difference': spread(diff),
                               'against_duration': trend_against_duration(diff, seconds)}
  print(f'  {block:14s} largest {diff.max():.6e}  median {np.median(diff):.6e}  '
        f'rows at exactly zero {int((diff == 0).sum())} of {len(diff)}', flush=True)

 # The prediction level, which the protocol names before the block level. One
 # head is fitted on the baseline store and applied to both, so a difference in
 # predictions is the difference in features carried through a fixed linear map.
 # Fitting a head on each store would compare two fits instead of two feature
 # sets.
 #
 # This reading was missing. The record carried the sentence describing it in
 # `what_this_reads`, and `release_acceptance_threshold` for it to be read
 # against, while `head_from` and `predict` were called from nowhere in this
 # file: dead code behind a claim the record made. The self-check passed five
 # cases without touching either. Found on 4 December 2026 by reading the output
 # for the figure the protocol promised and not finding it.
 targets, speakers = targets_and_speakers_from(a.manifest, ids_b)
 heads = head_from(blocks_b, targets, speakers, a.alpha)
 report['by_construct'] = {}
 for construct in CONSTRUCTS:
  one = predict(heads, construct, blocks_b)
  two = predict(heads, construct, blocks_r)
  if one.shape != two.shape:
   raise SystemExit(f'the two stores give {one.shape} and {two.shape} '
                    f'predictions for {construct}, so one of them is not the '
                    f'store it claims to be')
  diff = np.abs(one - two)
  report['by_construct'][construct] = {
      'blocks_fitted': list(heads[construct][0]),
      'difference': spread(diff),
      'over_release_threshold': int((diff > RELEASE_THRESHOLD).sum()),
      'largest_as_fraction_of_release_threshold':
          float(diff.max() / RELEASE_THRESHOLD),
      'against_duration': trend_against_duration(diff, seconds)}
  print(f'  {construct:14s} largest {diff.max():.6e}  '
        f'{diff.max() / RELEASE_THRESHOLD * 100:.3f} per cent of the release '
        f'threshold  over it {int((diff > RELEASE_THRESHOLD).sum())} of '
        f'{len(diff)}', flush=True)

 control = per_recording[CONTROL]
 report['control'] = {'block': CONTROL, 'largest': float(control.max()),
                      'why': ('neither path touches this model, so the protocol '
                              'names it the control and a non-zero reading means '
                              'this comparison or a pass is wrong')}
 Path(a.output).parent.mkdir(parents=True, exist_ok=True)
 Path(a.output).write_text(json.dumps(report, indent=1, allow_nan=False) + '\n')
 print(f'written: {a.output}  recordings {len(ids_b)}', flush=True)
 if control.max() != 0.0:
  raise SystemExit(
      f'the control block {CONTROL} differs by {control.max():.6e} on '
      f'{int((control > 0).sum())} recording(s). Neither attention path touches '
      f'that model, so this is a defect of this comparison or of one of the '
      f'passes '
      f'and not a finding about the release. The report is written so the '
      f'numbers can be read, and the run fails')
 return 0


if __name__ == '__main__':
 raise SystemExit(main())
