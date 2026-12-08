#!/usr/bin/env python3
"""X7: the seven fluency arms, fitted and read on development, with no selection.

The protocol lists seven arms and selects among them on the development
utterances under the project promotion rule. This file produces their figures
and **selects nothing**, because that rule is not fully evaluable here: it is
decided per corpus, as the release records in `docs/EXPERIMENTS.md` and
`docs/VALIDATION.md`, and this reading covers one of the three corpora.
Amendment 2 of this module fixes the rows, and the selection waits.

What it produces, four sets of seven arms:

 - the pause block from detector D1, which the amendment calls P_ref, with the
   release per-block gain, and the same with the gain set to 1, which line 49 of
   the protocol asks for as a sensitivity.
 - the same two with the pause block from detector D2, P_px, which amendment 1
   makes the secondary version.

Rows, fixed by amendment 2 and not chosen here: 1,979 covered training
utterances for the fits and 499 covered development utterances for the reading,
leaving out 21 and 1 whose references hold a word outside the pinned dictionary.
Every arm is on those rows, including the two that use no pause block, because
they are in the comparison.

Two things this file refuses to do, each because it would be a quiet error.

It never matches the two pause blocks by column name. The two detectors name
their first two columns in a different word order, `p1_pauses_per_total_second`
against `p1_pauses_per_second_total`, while columns three to seven agree, so a
match by name fails on two of seven and a careless fix would silently pair the
wrong ones. The blocks are matched by position and the self-check asserts that
the agreeing names still agree, so a future reordering is caught.

And it never keeps a row whose pause block is not a number. The D2 block is all
seven columns of not-a-number on the rows it could not align, which are exactly
the rows amendment 2 leaves out, so after that exclusion nothing should remain.
The run stops if anything does.

 python contrib/X7/fit_arms.py --self-check
 python contrib/X7/fit_arms.py --features <X4 store> --d1 <pauses_d1.json.gz> \\
     --d2 <pause_block_d2.npz> --output <dir>
"""
import gzip, argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech'), str(HERE)]
from reproduce.train import ALPHAS, CONSTRUCTS, weighted_fit               # noqa: E402

SCHEMA = 'x7-arms-v1'
SEED = 42
RESAMPLES = 2000
FOLDS = 5
PRIMARY_SETTING = '35dB_250ms'
# The seven arms of PROTOCOL.md lines 52 to 58. P is the pause block, in
# whichever version the run was given.
ARMS = {
 'F0': ('xeus', 'xlsr'),
 'F1': ('xeus', 'xlsr', 'P'),
 'F2': ('xeus', 'xlsr', 'ipa'),
 'F3': ('xeus', 'xlsr', 'ipa', 'P'),
 'F4': ('xeus', 'P'),
 'F5': ('P',),
 'F6': ('ipa', 'P'),
}
WITHOUT_P = tuple(name for name, blocks in ARMS.items() if 'P' not in blocks)


def fold_of(speakers, folds=FOLDS):
 import hashlib
 return np.array([int(hashlib.sha256(str(s).encode()).hexdigest(), 16) % folds
                  for s in speakers])


def spearman(a, b):
 from scipy.stats import rankdata
 x, y = rankdata(a), rankdata(b)
 x, y = x - x.mean(), y - y.mean()
 denominator = np.sqrt((x * x).sum() * (y * y).sum())
 return float((x * y).sum() / denominator) if denominator else float('nan')


def design(blocks, sources, rows, release_gain):
 """Columns and the per-block gain, in the fixed block order of the arm."""
 parts, gains, widths = [], [], []
 for name in blocks:
  columns = np.asarray(sources[name][rows], float)
  parts.append(columns)
  width = columns.shape[1]
  gains.append(np.full(width, np.sqrt(2048.0 / width) if release_gain else 1.0))
  widths.append(f'{name}:{width}')
 return np.concatenate(parts, 1), np.concatenate(gains), widths


def fit_and_read(x_train, y_train, x_read, speakers_train, gain, construct):
 """The penalty by speaker-grouped folds inside the training rows, then read."""
 j = CONSTRUCTS.index(construct)
 inner = fold_of(speakers_train)
 scores = {alpha: [] for alpha in ALPHAS}
 for g in range(FOLDS):
  hold = inner == g
  if hold.sum() < 3 or (~hold).sum() < 3:
   continue
  w = np.full(int((~hold).sum()), 1.0 / int((~hold).sum()))
  mean, scale, intercept, coefs = weighted_fit(x_train[~hold], y_train[~hold], w,
                                               list(ALPHAS), gain)
  z = (x_train[hold] - mean) / scale * gain
  for alpha in ALPHAS:
   scores[alpha].append(spearman(y_train[hold][:, j], (z @ coefs[alpha] + intercept)[:, j]))
 usable = {alpha: float(np.mean(v)) for alpha, v in scores.items() if v}
 if not usable:
  raise ValueError('no inner fold was large enough to choose a penalty')
 best = max(usable, key=lambda alpha: usable[alpha])
 w = np.full(len(x_train), 1.0 / len(x_train))
 mean, scale, intercept, coefs = weighted_fit(x_train, y_train, w, [best], gain)
 z = (x_read - mean) / scale * gain
 return best, (z @ coefs[best] + intercept)[:, j]


def interval(values, level=0.95):
 low = (1.0 - level) / 2.0 * 100.0
 return [float(np.percentile(values, low)), float(np.percentile(values, 100.0 - low))]


def paired_against(per_draw, points, base):
 """Every arm minus the base, on the same resampled speakers in every draw.

 The arms differ only by which blocks enter the design and are read on one
 set of draws, so the resampled vectors are paired by construction and the
 difference costs a subtraction. Keeping only the marginal interval of each
 arm left them comparable by two intervals that overlap, which says nothing
 about a difference measured on the same speakers.
 """
 out = {}
 for arm in sorted(per_draw):
  if arm == base:
   continue
  out[arm] = {}
  for construct in sorted(per_draw[arm]):
   change = np.asarray(per_draw[arm][construct]) - np.asarray(
       per_draw[base][construct])
   low, high = interval(change)
   out[arm][construct] = {
       'difference': points[arm][construct] - points[base][construct],
       'low': low, 'high': high, 'draws': int(len(change)),
       'share_of_draws_at_or_above_zero': float(np.mean(change >= 0.0)),
       'what_it_is': 'this arm minus %s, Spearman against the human score, on '
                     'the same resampled speakers in every draw' % base,
   }
 return out


def self_check():
 """The arms, the two refusals and the invariant that F0 and F2 ignore P."""
 ok = True
 print('the seven arms of the protocol')
 for name in ('F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6'):
  print('  %-3s %s' % (name, '+'.join(ARMS[name])))
 if len(ARMS) != 7:
  print('  FAILED: %d arms' % len(ARMS)); ok = False
 if ARMS['F1'] != ARMS['F0'] + ('P',) or ARMS['F3'] != ARMS['F2'] + ('P',):
  print('  FAILED: F1 is not F0 plus P, or F3 is not F2 plus P'); ok = False
 if WITHOUT_P != ('F0', 'F2'):
  print('  FAILED: the arms without P are %r' % (WITHOUT_P,)); ok = False
 else:
  print('  the two arms that use no pause block are F0 and F2, so their figures'
        ' must not move between the two versions of it')

 print('the two blocks are matched by position and the agreeing names are checked')
 d1 = ['p1_pauses_per_total_second', 'p2_pauses_per_phonation_second',
       'p3_mean_log_pause_duration', 'p3_no_pause_indicator',
       'p4_phonation_time_ratio', 'p5_articulation_rate', 'p6_mean_length_of_run']
 d2 = ['p1_pauses_per_second_total', 'p2_pauses_per_second_phonation',
       'p3_mean_log_pause_duration', 'p3_no_pause_indicator',
       'p4_phonation_time_ratio', 'p5_articulation_rate', 'p6_mean_length_of_run']
 if not columns_agree(d1, d2):
  print('  FAILED: the samples of the two column lists do not agree where they should')
  ok = False
 else:
  print('  positions 2 to 6 agree by name and 0 and 1 differ in word order only')
 if columns_agree(d1, d2[:-1]):
  print('  FAILED: a shorter list passed'); ok = False
 if columns_agree(d1, d2[:2] + d2[:1] + d2[3:]):
  print('  FAILED: a reordered list passed'); ok = False
 else:
  print('  a shorter list and a reordered one are both refused')

 print('the gain of a block')
 x, gain, widths = design(('a', 'b'), {'a': np.zeros((3, 8)), 'b': np.zeros((3, 2048))},
                          np.array([0, 1, 2]), True)
 if not (abs(gain[0] - np.sqrt(2048 / 8)) < 1e-12 and abs(gain[-1] - 1.0) < 1e-12):
  print('  FAILED: the release gain is not the square root of 2048 over the width')
  ok = False
 else:
  print('  a block of 8 columns gets %.3f and one of 2048 gets 1.000' % gain[0])
 _, flat, _ = design(('a',), {'a': np.zeros((3, 8))}, np.array([0, 1, 2]), False)
 if not np.allclose(flat, 1.0):
  print('  FAILED: the sensitivity gain is not 1'); ok = False
 else:
  print('  the sensitivity sets every gain to 1')
 # THE PAIRED DIFFERENCE SAYS WHAT TWO MARGINAL INTERVALS DO NOT. Two arms
 # are planted on the same draws, one a little better, with enough
 # speaker-level noise that their marginal intervals overlap. The paired
 # interval has to exclude zero: overlapping marginals were the only thing
 # the record offered for comparing an arm against the base.
 print('the paired difference against the base')
 rng = np.random.default_rng(7)
 shared = rng.normal(0.0, 0.040, 2000)
 base_draws = 0.8831 + shared
 better_draws = base_draws + 0.012 + rng.normal(0.0, 0.004, 2000)
 per_draw = {'F0': {'fluency': base_draws}, 'FX': {'fluency': better_draws}}
 points = {'F0': {'fluency': 0.8831}, 'FX': {'fluency': 0.8951}}
 marginal_base = interval(base_draws)
 marginal_better = interval(better_draws)
 if not marginal_base[1] > marginal_better[0]:
  print('  FAILED: the planted marginals do not overlap, %.4f against %.4f, '
        'so this case does not test what pairing adds'
        % (marginal_base[1], marginal_better[0]))
  ok = False
 got = paired_against(per_draw, points, 'F0')['FX']['fluency']
 if not got['low'] > 0:
  print('  FAILED: the marginals overlap and the paired interval is '
        '[%+.4f, %+.4f], which holds zero, on data built for it to find '
        'something' % (got['low'], got['high']))
  ok = False
 else:
  print('  reads %+.4f [%+.4f, %+.4f] where the marginals overlap, '
        '[%.4f, %.4f] against [%.4f, %.4f]'
        % (got['difference'], got['low'], got['high'],
           marginal_base[0], marginal_base[1],
           marginal_better[0], marginal_better[1]))
 same = paired_against({'F0': {'fluency': base_draws},
                        'FX': {'fluency': base_draws}}, points, 'F0')
 if same['FX']['fluency']['low'] != 0.0 or same['FX']['fluency']['high'] != 0.0:
  print('  FAILED: an arm against itself has a spread: %r'
        % same['FX']['fluency'])
  ok = False
 if 'F0' in same:
  print('  FAILED: the base appears in its own paired output')
  ok = False

 print('self-check ' + ('ok' if ok else 'FAILED'))
 return ok


def columns_agree(d1, d2):
 """Same length, and every column but the first two named the same."""
 return len(d1) == len(d2) and list(d1[2:]) == list(d2[2:])


def read_json(path):
 """A report, compressed or not.

 The row tables of this module are 8.1 MiB and 543 KiB uncompressed and 523
 KiB and 30 KiB gzipped, so they are committed compressed. A reader that
 insisted on one form would break whichever copy it was not given, so both
 forms are read.
 """
 path = Path(path)
 if path.suffix == '.gz':
  with gzip.open(path, 'rt') as handle:
   return json.loads(handle.read())
 if not path.exists() and Path(str(path) + '.gz').exists():
  with gzip.open(str(path) + '.gz', 'rt') as handle:
   return json.loads(handle.read())
 return json.loads(path.read_text())


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--features', type=Path)
 ap.add_argument('--d1', type=Path,
                 help='pauses_d1.json.gz of detector D1, or the plain JSON')
 ap.add_argument('--d2', type=Path, help='pause_block_d2.npz of detector D2')
 ap.add_argument('--output', type=Path)
 ap.add_argument('--resamples', type=int, default=RESAMPLES)
 ap.add_argument('--setting', default=PRIMARY_SETTING,
                 help='the D1 setting to build P_ref from. The protocol fixes '
                      'six and makes %s primary. Amendment 4 asks for the '
                      'arms at 35dB_300ms as well, and the D2 block of the '
                      'same minimum has to be the one passed to --d2.'
                      % PRIMARY_SETTING)
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  raise SystemExit(0 if self_check() else 1)
 for needed in ('features', 'd1', 'd2', 'output'):
  if getattr(a, needed) is None:
   ap.error('--%s is needed unless --self-check is passed' % needed)

 manifest = json.loads((a.features / 'manifest.json').read_text())
 rows_all = manifest['rows']
 if list(manifest['target_order']) != list(CONSTRUCTS):
  raise ValueError('the store orders targets differently from the release')

 # Amendment 2: the covered rows only, and the same rows for every arm.
 covered = [i for i, r in enumerate(rows_all) if r.get('reference_complete', True)]
 train = np.array([i for i in covered if rows_all[i].get('split') == 'train'])
 read = np.array([i for i in covered if rows_all[i].get('split') == 'validation'])
 left_out = {
  'train': int(sum(1 for r in rows_all if r.get('split') == 'train'
                   and not r.get('reference_complete', True))),
  'development': int(sum(1 for r in rows_all if r.get('split') == 'validation'
                         and not r.get('reference_complete', True))),
 }
 if len(train) != 1979 or len(read) != 499:
  raise ValueError('amendment 2 names 1,979 and 499 covered rows and this store '
                   'gives %d and %d' % (len(train), len(read)))

 y = np.array([r['targets'] for r in rows_all], float)
 speakers = np.array([r['speaker_id'] for r in rows_all])
 if set(speakers[train]) & set(speakers[read]):
  raise ValueError('a speaker appears in both the fitting and the reading rows')

 with np.load(a.features / 'features.npz') as f:
  store = {k: f[k] for k in f.files if k != 'recording_ids'}

 ids = [r['recording_id'] for r in rows_all]
 d1_report = read_json(a.d1)
 d1_columns = d1_report['columns']
 known = sorted(d1_report['rows'][0]['by_setting'])
 if a.setting not in known:
  raise ValueError('the D1 record holds no setting %r, only %s'
                   % (a.setting, ', '.join(known)))
 by_id = {r['recording_id']: r['by_setting'][a.setting] for r in d1_report['rows']}
 # A ROW THE D1 RECORD DOES NOT CARRY IS ONLY A PROBLEM IF THIS FIT USES IT.
 # The restricted block of amendment 4 sets aside the 22 recordings the D2
 # alignment never reached, because a speech interval cannot be invented for
 # them, and none of those 22 is a covered training or development row. Taking
 # the whole manifest here raised on the first of them and the run could not
 # start. What this fit uses is train and read, and a row missing from either
 # is still a refusal.
 used = set(int(i) for i in train) | set(int(i) for i in read)
 absent = sorted({ids[i] for i in used} - set(by_id))
 if absent:
  raise ValueError('%d row(s) this fit uses are not in the D1 record, the '
                   'first being %s' % (len(absent), absent[0]))
 blank = [0.0] * len(d1_columns)
 p_ref = np.array([[by_id[i][c] for c in d1_columns] if i in by_id else blank
                   for i in ids], float)

 held = np.load(a.d2, allow_pickle=True)
 d2_columns = list(np.asarray(held['columns']).astype(str))
 if not columns_agree(d1_columns, d2_columns):
  raise ValueError('the two pause blocks do not agree on the columns that name '
                   'the same quantity, so matching them by position is unsafe: '
                   '%r against %r' % (d1_columns, d2_columns))
 where = {str(v): k for k, v in enumerate(np.asarray(held['recording_ids']).astype(str))}
 missing = [i for i in ids if i not in where]
 if missing:
  raise ValueError('%d recordings of the manifest are not in the D2 block, for '
                   'example %s' % (len(missing), missing[:3]))
 p_px = np.asarray(held['block'], float)[[where[i] for i in ids]]

 for name, block in (('P_ref', p_ref), ('P_px', p_px)):
  bad = [ids[i] for i in list(train) + list(read) if not np.isfinite(block[i]).all()]
  if bad:
   raise ValueError('%s is not a number on %d kept rows, for example %s. The '
                    'rows amendment 2 leaves out should have taken all of them.'
                    % (name, len(bad), bad[:3]))

 draws = np.array([np.random.default_rng(SEED + k).choice(sorted(set(speakers[read])),
                                                          size=len(set(speakers[read])),
                                                          replace=True)
                   for k in range(a.resamples)])

 report = {'schema_version': SCHEMA, 'selects_nothing': True,
           'why_no_selection': 'the project promotion rule is decided per corpus '
                               'and this reading covers one of the three',
           'rows': {'fitted_on': int(len(train)), 'read_on': int(len(read)),
                    'left_out': left_out},
           'seed': SEED, 'resamples': int(a.resamples),
           'primary_setting_of_d1': PRIMARY_SETTING,
           'setting_of_d1_this_run_used': a.setting,
           'columns_matched_by': 'position, never by name',
           'by_run': {}}

 for version, block in (('P_ref', p_ref), ('P_px', p_px)):
  sources = dict(store); sources['P'] = block
  for release_gain in (True, False):
   label = '%s, %s' % (version, 'release gain' if release_gain else 'gain 1')
   report['by_run'][label] = {'version': version,
                              'gain': 'release' if release_gain else 'one',
                              'is_a_sensitivity': (version == 'P_px') or not release_gain,
                              'arms': {}}
   per_draw = {}
   for arm, blocks in ARMS.items():
    cell = {'blocks': None, 'by_construct': {}}
    x_train, gain, widths = design(blocks, sources, train, release_gain)
    x_read, _, _ = design(blocks, sources, read, release_gain)
    cell['blocks'] = widths
    for construct in ('fluency', 'prosody'):
     alpha, prediction = fit_and_read(x_train, y[train], x_read, speakers[train],
                                      gain, construct)
     j = CONSTRUCTS.index(construct)
     point = spearman(y[read][:, j], prediction)
     per_speaker = {s: np.flatnonzero(speakers[read] == s) for s in set(speakers[read])}
     resampled = []
     for drawn in draws:
      take = np.concatenate([per_speaker[s] for s in drawn])
      resampled.append(spearman(y[read][take][:, j], prediction[take]))
     cell['by_construct'][construct] = {'alpha': float(alpha), 'spearman': point,
                                        'interval_95': interval(np.array(resampled))}
     # KEPT FOR THE PAIRED DIFFERENCE. Every arm is read on the same draws
     # already, so the vectors are paired and the difference against the base
     # costs one subtraction. Throwing them away left the arms comparable
     # only by two marginal intervals, which say nothing about a difference
     # measured on the same speakers.
     per_draw.setdefault(arm, {})[construct] = np.array(resampled)
    report['by_run'][label]['arms'][arm] = cell
    print('%-24s %-3s %-46s fluency %.4f  prosody %.4f'
          % (label, arm, '+'.join(widths),
             cell['by_construct']['fluency']['spearman'],
             cell['by_construct']['prosody']['spearman']), flush=True)

   # THE PAIRED DIFFERENCE AGAINST THE BASE, on the same resampled speakers in
   # every draw. Two marginal intervals that overlap say nothing about a
   # difference measured on the same speakers, and the arms differ only by
   # which blocks enter the design, so the draws are shared by construction.
   points = dict((arm, dict(
       (construct, report['by_run'][label]['arms'][arm]['by_construct']
        [construct]['spearman'])
       for construct in ('fluency', 'prosody'))) for arm in ARMS)
   paired = paired_against(per_draw, points, 'F0')
   report['by_run'][label]['paired_against_F0'] = paired
   for arm in sorted(paired):
    one = paired[arm]['fluency']
    print('%-24s %-3s paired against F0, fluency %+.4f [%+.4f, %+.4f]'
          % (label, arm, one['difference'], one['low'], one['high']),
          flush=True)

 # The invariant: an arm that uses no pause block cannot move between the two
 # versions of it. Checked rather than trusted, because a mistake in building
 # the design would show up here and nowhere else.
 moved = []
 for gain_label in ('release gain', 'gain 1'):
  left = report['by_run']['P_ref, %s' % gain_label]['arms']
  right = report['by_run']['P_px, %s' % gain_label]['arms']
  for arm in WITHOUT_P:
   for construct in ('fluency', 'prosody'):
    if left[arm]['by_construct'][construct]['spearman'] != \
       right[arm]['by_construct'][construct]['spearman']:
     moved.append((gain_label, arm, construct))
 report['arms_without_p_are_identical_across_versions'] = not moved
 if moved:
  raise ValueError('an arm that uses no pause block moved between the two '
                   'versions of the block, which is impossible unless the design '
                   'is wrong: %r' % moved)
 print('\nthe arms without a pause block are identical across the two versions, '
       'as they must be')

 # A FILE PATH OR A DIRECTORY, and the path printed is the one written. Given
 # a file path this joined arms.json onto it and printed a path that does not
 # exist, which is what the log of the 300 ms reading records: the record was
 # written under its own name and the line names a path inside it.
 if a.output.suffix == '.json':
  where = a.output
  where.parent.mkdir(parents=True, exist_ok=True)
 else:
  a.output.mkdir(parents=True, exist_ok=True)
  where = a.output / 'arms.json'
 where.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
 print('written: %s' % where)


if __name__ == '__main__':
 main()
