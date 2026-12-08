#!/usr/bin/env python3
"""The equivalence test of amendment 3, for one option against the baseline.

Amendment 3 fixes two one-sided tests at alpha = .05 for each option, construct,
group and measure, read off the 90 per cent interval of the paired difference
from A0. An option is equivalent only when every measure passes in every group
and construct, which is an intersection of tests, so no multiplicity adjustment
applies and the joint claim is conservative. An interval that crosses a margin is
reported as not shown, never as harm, unless it also excludes zero.

The margins and the test itself live in `metrics.py`, which amendment 3 wrote and
which checks its own fairness measures against an external implementation. This
file is only the driver: it reads two prediction stores, pairs them, and reports.

Two things it refuses to do, because each has already cost a day somewhere.

 - It never pairs rows by position. The two stores are aligned by recording
   identifier and the run stops if their identifier sets differ.
 - It never takes the baseline from another module. A fold-wise correlation and
   a correlation over pooled held-out predictions are different quantities, and
   the gap between them on this corpus is larger than the margin being applied.

    python contrib/X2/equivalence.py --self-check
    python contrib/X2/equivalence.py --baseline .../refit-a0 \\
        --option .../refit-a5-5 --label "A5 window 5 s" \\
        --corpus .../speechocean762 --output .../equivalence-a5-5
"""
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics

CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
POINT_MEASURES = ('spearman', 'pearson', 'mae', 'signed_error', 'smd')

# The rule of amendment 3 counts 81 cells per option: fifteen over everybody,
# five measures by three constructs, and 66 by group, which is three constructs
# by two groupings by two groups by five measures plus one csd per grouping.
CELLS_PER_OPTION = 81


def two_sided_p(point, drawn):
 """The exact two-sided bootstrap p of a change, beside its interval.

 WHY THIS IS RECORDED. The family correction of amendment 2 is a Holm step
 down over thirteen cells per construct at level 0.1, so its smallest
 threshold is 0.1/13, about 0.0077. An interval at the equivalence level of
 0.9 can certify no more than p at or below 0.1, so while a cell held zero the
 bound 'above 0.1' was enough to stop the step down, and once a cell excludes
 zero the bound says nothing about a threshold of 0.0077. Fixing the reference
 group made cells exclude zero, and the family then could not be adjudicated
 from these records at all: csd_family refused rather than guess a rank. The p
 is cheap, since the draws are already computed for the interval.
 """
 usable = [one for one in drawn if one == one]
 if not usable:
  return {'p': None, 'p_usable': 0,
          'p_why': 'every resample was unusable, so no p can be formed'}
 if point == 0:
  value = 1.0
 else:
  against = sum(1 for one in usable
                if (one <= 0 if point > 0 else one >= 0))
  value = min(1.0, 2.0 * (against + 1) / float(len(usable) + 1))
 return {'p': value, 'p_usable': len(usable),
         'p_is': ('twice the share of resamples on the far side of zero, with '
                  'the usual plus one on both parts, capped at 1, and exactly '
                  '1 when the point is 0')}


def every_cell(construct, body):
 """Every cell of the rule for one construct, the ones over everybody included.

 This driver used to collect its failures from `by_group` alone, so an option
 that failed 56 of the 81 was reported as failing 48, which reads as the whole
 rule and undercounts it. The cells are enumerated in one place now, and the
 census below refuses a run that does not reach 81, so the printed verdict and
 the rule cannot drift apart again.
 """
 for measure, found in body['overall']['measures'].items():
  yield 'overall', f'{construct}/overall/{measure}', found
 for grouping, members in body['by_group'].items():
  for name, found in members.items():
   if name == 'csd_change':
    yield 'group', f'{construct}/{grouping}/csd', found
   else:
    for measure, cell_verdict in found['measures'].items():
     yield 'group', f'{construct}/{grouping}/{name}/{measure}', cell_verdict


def load(directory, construct):
 store = np.load(Path(directory) / 'refit_predictions.npz')
 names = [n for n in store.files if n.endswith('|' + construct)]
 if len(names) != 1:
  raise ValueError(f'{directory} holds {names} for {construct}, and this driver '
                   f'needs exactly one option per store')
 option = names[0].split('|')[0]
 return {'option': option,
         'ids': np.asarray(store['recording_ids']).astype(str),
         'speakers': np.asarray(store['speakers']).astype(str),
         'targets': np.asarray(store['targets'], float),
         'prediction': np.asarray(store[names[0]], float)}


def paired(baseline, option):
 """Align two stores by identifier, refusing anything but a clean match."""
 if set(baseline['ids']) != set(option['ids']):
  only_base = sorted(set(baseline['ids']) - set(option['ids']))[:3]
  only_option = sorted(set(option['ids']) - set(baseline['ids']))[:3]
  raise ValueError(
   f'the two stores hold different recordings, for example {only_base} only in '
   f'the baseline and {only_option} only in the option. Pairing them by '
   f'position would compare one recording against another')
 order = {rid: i for i, rid in enumerate(option['ids'])}
 take = np.array([order[rid] for rid in baseline['ids']])
 return baseline['prediction'], option['prediction'][take]


def speaker_table(corpus, name, cast=str):
 """One speaker table of the corpus, read from every partition it has.

 The first form of this read only the training partition, because that is where
 the option it was written for lives. None of the 125 speakers of the official
 test partition is in that file, so the test reading would have been refused for
 having no group at all, which is the right refusal and the wrong reason.

 The partitions are read in sorted order and merged, and a speaker that appears
 in two of them with two values is refused rather than resolved by order, since
 which file wins would then decide a group silently.
 """
 table, where = {}, {}
 for partition in sorted(p for p in Path(corpus).iterdir() if p.is_dir()):
  path = partition / name
  if not path.exists():
   continue
  for line in path.read_text().splitlines():
   if not line.strip():
    continue
   speaker, value = line.split(None, 1)
   value = cast(value.strip())
   if speaker in table and table[speaker] != value:
    raise ValueError(f'speaker {speaker} is {table[speaker]!r} in '
                     f'{where[speaker]}/{name} and {value!r} in '
                     f'{partition.name}/{name}, so which file wins would decide '
                     f'a group of the test silently')
   table[speaker], where[speaker] = value, partition.name
 if not table:
  raise ValueError(f'no partition of {corpus} holds a {name}, so no group can '
                   f'be assigned')
 return table


def groups_of(corpus, speakers):
 age = speaker_table(corpus, 'spk2age', int)
 gender = speaker_table(corpus, 'spk2gender')
 missing = sorted({s for s in speakers if s not in age or s not in gender})
 if missing:
  raise ValueError(f'{len(missing)} speakers have no age or gender, for example '
                   f'{missing[:3]}, so a group cannot be assigned')
 under = np.array([age[s] < 18 for s in speakers])
 female = np.array([gender[s] == 'f' for s in speakers])
 return {'age': {'under 18': under, '18 and over': ~under},
         'gender': {'f': female, 'm': ~female}}


def csd_draws(y, left, right, labels, reference, draws, coefficient_of):
 """The ΔCSD of every draw, and how many draws lost the reference group.

 ONLY the one failure a resample can legitimately cause is caught: a draw that
 holds no row of the reference group, which metrics.fairness reports as a
 ValueError naming the group. A bare `except Exception` here turned every
 programming error into a nan, and a nan counts as an unusable draw, so a
 refusal the code was changed to raise would have been swallowed and the
 interval built from whatever draws happened to survive.
 """
 changes = []
 lost_the_reference = 0
 for rows in draws:
  try:
   drawn_base = metrics.fairness(y[rows], left[rows], labels[rows], reference)
   drawn_opt = metrics.fairness(y[rows], right[rows], labels[rows], reference)
  except ValueError as why:
   if 'reference group' not in str(why):
    raise
   lost_the_reference += 1
   changes.append(float('nan'))
   continue
  changes.append(coefficient_of(drawn_opt) - coefficient_of(drawn_base))
 if lost_the_reference > len(draws) // 2:
  raise SystemExit('%d of %d draws held no row of the reference group %r, so '
                   'more than half of this interval would come from fewer '
                   'draws than it claims. With groups this unbalanced a '
                   'speaker bootstrap cannot carry the coefficient'
                   % (lost_the_reference, len(draws), reference))
 return changes, lost_the_reference


def single_coefficient(fair, grouping, expected=None):
 """The one CSD group coefficient, read BY ITS KEY.

 The docstring here used to say it was read by name and that a change in which
 group is larger could not swap the sign. That was false. The body took
 next(iter(coefficients.values())), which is the only value WITHOUT looking at
 the key it is under, and with two groups there is always exactly one value,
 so the length check could never catch the swap. The docstring asserted the
 protection it did not provide, which is worse than having none, because it
 is why nobody looked.

 Now the caller says which group the coefficient must be for, and a
 coefficient for the other group is an error rather than a sign flip.
 """
 coefficients = fair['csd']['coefficients']
 if len(coefficients) != 1:
  raise ValueError(f'{grouping} gave {sorted(coefficients)} CSD coefficients '
                   f'and this driver expects one, from two groups')
 name, value = next(iter(coefficients.items()))
 if expected is not None and name != expected:
  raise ValueError(f'{grouping} gave the CSD coefficient for {name!r} where '
                   f'{expected!r} was expected, so the reference group moved '
                   f'and this number is the other comparison with the sign '
                   f'reversed')
 return float(value)


def cell(y, base, opt, speakers, resamples, seed):
 """The paired difference of every point measure, with its 90 per cent interval."""
 point_base = metrics.point_metrics(y, base)
 point_opt = metrics.point_metrics(y, opt)
 _, draws = metrics.paired_speaker_draws(speakers, resamples, seed)
 collected = {measure: [] for measure in POINT_MEASURES}
 for rows in draws:
  drawn_base = metrics.point_metrics(y[rows], base[rows])
  drawn_opt = metrics.point_metrics(y[rows], opt[rows])
  for measure in POINT_MEASURES:
   collected[measure].append(drawn_opt[measure] - drawn_base[measure])
 out = {'n': int(len(y)), 'baseline': point_base, 'option': point_opt,
        'measures': {}}
 for measure in POINT_MEASURES:
  spread = metrics.interval(collected[measure], metrics.EQUIVALENCE_LEVEL)
  verdict = metrics.equivalence(measure,
                                point_opt[measure] - point_base[measure],
                                spread['low'], spread['high'])
  out['measures'][measure] = {**asdict(verdict),
                              'nan_resamples': spread['nan_resamples']}
 return out


def self_check():
 """The two refusals and the verdict boundary, each able to fail."""
 ids = np.array(['a', 'b', 'c'])
 base = {'ids': ids, 'prediction': np.array([1.0, 2.0, 3.0])}
 # Pairing follows the identifier even when the order differs.
 option = {'ids': np.array(['c', 'a', 'b']),
           'prediction': np.array([30.0, 10.0, 20.0])}
 left, right = paired(base, option)
 assert list(right) == [10.0, 20.0, 30.0], right
 # A different identifier set is refused rather than silently truncated.
 try:
  paired(base, {'ids': np.array(['a', 'b', 'd']),
                'prediction': np.array([1.0, 2.0, 3.0])})
  raise AssertionError('a mismatched store was not refused')
 except ValueError as problem:
  assert 'different recordings' in str(problem), problem
 # The verdict boundary of the fixed margin, which is 0.01 for a correlation.
 assert metrics.equivalence('spearman', 0.0, -0.009, 0.009).verdict == 'equivalent'
 assert metrics.equivalence('spearman', 0.0, -0.011, 0.009).verdict == 'not shown'
 far = metrics.equivalence('spearman', 0.02, 0.015, 0.025)
 assert far.verdict == 'not shown, and excludes zero', far
 # An interval exactly on the margin is not inside it.
 assert metrics.equivalence('spearman', 0.0, -0.01, 0.01).verdict == 'not shown'
 # The coefficient reader refuses anything but the one coefficient two groups
 # give, because a silent pick from several would compare different things.
 assert single_coefficient({'csd': {'coefficients': {'b': -0.18}}}, 'age') == -0.18
 try:
  single_coefficient({'csd': {'coefficients': {'b': 1.0, 'c': 2.0}}}, 'age')
  raise AssertionError('two coefficients were not refused')
 except ValueError:
  pass
 # The speaker tables are read from every partition, because the test
 # partition's speakers are in its own file and in no other, and a speaker with
 # two values in two files is refused rather than resolved by order.
 import tempfile
 with tempfile.TemporaryDirectory() as box:
  corpus = Path(box)
  for partition, rows in (('train', [('1027', '37'), ('1029', '31')]),
                          ('test', [('0003', '12'), ('0005', '9')])):
   (corpus / partition).mkdir()
   (corpus / partition / 'spk2age').write_text(
    ''.join(f'{s}\t{v}\n' for s, v in rows))
   (corpus / partition / 'spk2gender').write_text(
    ''.join(f'{s}\tf\n' for s, _ in rows))
  age = speaker_table(corpus, 'spk2age', int)
  assert age == {'1027': 37, '1029': 31, '0003': 12, '0005': 9}, age
  groups = groups_of(corpus, np.array(['0003', '1027']))
  assert list(groups['age']['under 18']) == [True, False], groups['age']
  (corpus / 'train' / 'spk2age').write_text('1027\t37\n0003\t44\n')
  try:
   speaker_table(corpus, 'spk2age', int)
   raise AssertionError('a speaker with two ages in two files was not refused')
  except ValueError as problem:
   assert 'silently' in str(problem), problem
 # The census of the rule, which is the property this driver got wrong once.
 # A body of the shape main builds is made here, every cell marked equivalent
 # but one over everybody, and the two ways of counting are shown apart: the
 # whole rule finds the failure and the by_group half does not.
 def passing(measure):
  return {'measure': measure, 'verdict': 'equivalent', 'excludes_zero': False}
 body = {'overall': {'measures': {m: passing(m) for m in POINT_MEASURES}},
         'by_group': {}}
 body['overall']['measures']['mae'] = {'measure': 'mae', 'verdict': 'not shown',
                                       'excludes_zero': True}
 for grouping, names in (('age', ('under 18', '18 and over')),
                         ('gender', ('f', 'm'))):
  body['by_group'][grouping] = {
   name: {'measures': {m: passing(m) for m in POINT_MEASURES}} for name in names}
  body['by_group'][grouping]['csd_change'] = passing('csd')
 per_construct = list(every_cell('accuracy', body))
 assert len(per_construct) * len(CONSTRUCTS) == CELLS_PER_OPTION, len(per_construct)
 overall = [c for c in per_construct if c[0] == 'overall']
 group = [c for c in per_construct if c[0] == 'group']
 assert len(overall) == 5 and len(group) == 22, (len(overall), len(group))
 whole = [c for c in per_construct if c[2]['verdict'] != 'equivalent']
 by_group_half = [c for c in group if c[2]['verdict'] != 'equivalent']
 assert len(whole) == 1 and not by_group_half, (whole, by_group_half)
 print('self-check: the rule reads %d cells per option, %d over everybody and %d '
       'by group, and a failure over everybody is found by the whole rule and '
       'missed by the by_group half, which is how 56 was once reported as 48'
       % (CELLS_PER_OPTION, len(overall) * len(CONSTRUCTS),
          len(group) * len(CONSTRUCTS)))
 # THE REFERENCE GROUP, which is the fault this module shipped. Two groups of
 # nearly equal size and a real effect. Worked out from each draw's own rows,
 # the reference changes in a large share of draws and the single coefficient
 # changes sign with it, so the interval straddles zero. Fixed on the whole
 # sample it does not. The simulation that found the fault is kept here so it
 # cannot come back without a self-check failing.
 rng = np.random.default_rng(20261206)
 count_a, count_b = 510, 490
 labels = np.array(['wide'] * count_a + ['narrow'] * count_b, dtype=object)
 speakers = np.array(['s%03d' % (i // 4) for i in range(count_a + count_b)])
 # INTEGER human scores, because the CSD design carries one category per
 # distinct human score. Continuous ones give a category per row, the model
 # saturates and the identity check inside fairness refuses the fit, which is
 # the identity check doing its job on a badly planted case.
 human = rng.integers(2, 11, count_a + count_b).astype(float)
 option = human + rng.normal(0, 0.4, count_a + count_b)
 option[labels == 'narrow'] += 0.5
 baseline = human + rng.normal(0, 0.4, count_a + count_b)
 reference = metrics.largest_group(labels)
 assert reference == 'wide', reference
 other = 'narrow'
 # The exact p: zero gives exactly 1, a point with every draw on its own side
 # gives the floor, and that floor has to sit BELOW the smallest Holm
 # threshold of this family, 0.1/13, or recording the p buys nothing.
 assert two_sided_p(0.0, [0.1, -0.1])['p'] == 1.0
 floor = two_sided_p(0.5, [0.4] * 2000)['p']
 assert abs(floor - 2.0 / 2001.0) < 1e-12, floor
 assert floor < 0.1 / 13.0, (floor, 0.1 / 13.0)
 assert two_sided_p(0.1, [-0.2, 0.3, 0.1, -0.1, 0.2])['p'] == 1.0
 assert two_sided_p(-0.5, [-0.4] * 2000)['p'] == floor
 assert two_sided_p(0.3, [float('nan')] * 4)['p'] is None
 _, draws = metrics.paired_speaker_draws(speakers, 400, metrics.SEED)

 def interval_of(fix):
  """The interval with the reference fixed, and with it chosen per draw.

  fix=False reproduces the defect by choosing the reference INSIDE each draw,
  as the group with more rows there, which is what metrics.fairness used to do
  for a caller that passed none. It is reproduced here rather than reached
  through a default, because the default is gone: the fault is about where the
  choice is made, not about which argument is optional, and a self-check that
  needed the old default would have stopped testing the moment it was removed.
  """
  changes, flipped = [], 0
  for rows in draws:
   if fix:
    chosen = reference
   else:
    here_labels = labels[rows]
    counts = dict((g, int((here_labels == g).sum()))
                  for g in sorted(set(here_labels.tolist())))
    chosen = max(counts, key=lambda g: (counts[g], g))
   here = metrics.fairness(human[rows], baseline[rows], labels[rows], chosen)
   there = metrics.fairness(human[rows], option[rows], labels[rows], chosen)
   if here['reference_group'] != reference:
    flipped += 1
   changes.append(single_coefficient(there, 'planted',
                                     other if fix else None)
                  - single_coefficient(here, 'planted',
                                       other if fix else None))
  changes.sort()
  return (changes[int(0.05 * len(changes))],
          changes[int(0.95 * len(changes))], flipped)

 fixed_low, fixed_high, fixed_flips = interval_of(True)
 loose_low, loose_high, loose_flips = interval_of(False)
 assert fixed_flips == 0, fixed_flips
 assert loose_flips > 50, ('the planted groups are too far apart for the '
                           'reference to move, so this case does not test '
                           'the fault: %d flip(s)' % loose_flips)
 assert fixed_low > 0 or fixed_high < 0, (
     'the fixed reference did not find the planted effect: [%.4f, %.4f]'
     % (fixed_low, fixed_high))
 assert loose_low < 0 < loose_high, (
     'the loose reference did NOT straddle zero, so this case no longer shows '
     'what the fault did: [%.4f, %.4f]' % (loose_low, loose_high))
 assert (loose_high - loose_low) > 2 * (fixed_high - fixed_low)
 swapped = metrics.fairness(human, option, labels, other)
 try:
  single_coefficient(swapped, 'planted', other)
  raise AssertionError('a coefficient for the reference group was accepted')
 except ValueError:
  pass
 print('self-check ok: the reference group is fixed on the whole sample. With '
       'two groups of 510 against 490 and a planted effect, working the '
       'reference out from each draw moved it in %d of 400 draws and gave '
       '[%.4f, %.4f], which straddles zero, while fixing it moved it in none '
       'and gave [%.4f, %.4f]. A coefficient for the wrong group is refused.'
       % (loose_flips, loose_low, loose_high, fixed_low, fixed_high))
 # csd_draws CATCHES ONE FAILURE AND NOT EVERY FAILURE. A ValueError that
 # names the reference group becomes a nan, because a resample really can
 # lose a group. Anything else has to come out, or a mistake in the code
 # reads as draws that happened not to work.
 import numpy as _np
 rows_of = [_np.arange(6)] * 4
 kept = metrics.fairness

 def lost(y, p, labels, reference):
  raise ValueError('the reference group %r is not among these rows' % reference)

 seen = []

 def lost_once(y, p, labels, reference):
  seen.append(1)
  if len(seen) <= 1:
   raise ValueError('the reference group %r is not among these rows'
                    % reference)
  return kept(y, p, labels, reference)

 def broken(y, p, labels, reference):
  raise KeyError('a field name that does not exist')

 try:
  # One draw of four loses it: that is one nan and no refusal. Each draw
  # calls fairness twice, so the first draw is the one that loses it.
  metrics.fairness = lost_once
  changes, missing = csd_draws(_np.zeros(6), _np.zeros(6), _np.zeros(6),
                               _np.array(['a'] * 6), 'a', rows_of,
                               lambda fair: 0.0)
  assert missing == 1 and len(changes) == 4 and changes[0] != changes[0], (
   'a draw that lost the reference group was not counted as exactly one nan '
   'among four: %r, %r' % (changes, missing))
  metrics.fairness = broken
  try:
   csd_draws(_np.zeros(6), _np.zeros(6), _np.zeros(6), _np.array(['a'] * 6),
             'a', rows_of[:1], lambda fair: 0.0)
  except KeyError:
   pass
  else:
   raise AssertionError('a KeyError inside the draw loop was swallowed, so a '
                        'mistake in the code would be reported as a draw '
                        'that did not work')
  # And more than half the draws losing the group is a refusal.
  metrics.fairness = lost
  try:
   csd_draws(_np.zeros(6), _np.zeros(6), _np.zeros(6), _np.array(['a'] * 6),
             'a', rows_of, lambda fair: 0.0)
  except SystemExit:
   pass
  else:
   raise AssertionError('every draw losing the reference group was accepted')
 finally:
  metrics.fairness = kept

 print('self-check ok: a draw that loses the reference group is one nan, a '
       'KeyError in the same place comes out, and losing it in more than half '
       'the draws is refused')
 print('self-check ok: pairing follows the recording identifier and refuses a '
       'different set, the verdict is equivalent only when the whole interval '
       'lies inside the margin with the margin itself outside, and the speaker '
       'tables are read from every partition and refuse a speaker who carries '
       'two values')


def main():
 ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
 ap.add_argument('--baseline', type=Path)
 ap.add_argument('--option', type=Path)
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--output', type=Path)
 ap.add_argument('--label', default=None)
 ap.add_argument('--resamples', type=int, default=metrics.RESAMPLES)
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  self_check()
  return
 for needed in ('baseline', 'option', 'corpus', 'output'):
  if getattr(a, needed) is None:
   ap.error(f'--{needed} is needed unless --self-check is passed')

 report = {'schema_version': 'x2-equivalence-v1',
           'label': a.label, 'baseline': str(a.baseline),
           'option': str(a.option), 'resamples': a.resamples,
           'seed': metrics.SEED, 'level': metrics.EQUIVALENCE_LEVEL,
           'margins': dict(metrics.MARGINS),
           'rule': 'amendment 3: equivalent only when every measure passes in '
                   'every group and construct, an intersection of tests, so no '
                   'multiplicity adjustment applies',
           'by_construct': {}}
 failures = []
 for construct in CONSTRUCTS:
  base = load(a.baseline, construct)
  opt = load(a.option, construct)
  report.setdefault('baseline_option', base['option'])
  report.setdefault('option_name', opt['option'])
  left, right = paired(base, opt)
  y = base['targets'][:, CONSTRUCTS.index(construct)]
  groups = groups_of(a.corpus, base['speakers'])
  body = {'overall': cell(y, left, right, base['speakers'], a.resamples,
                          metrics.SEED), 'by_group': {}}
  for grouping, members in groups.items():
   body['by_group'][grouping] = {}
   for name, mask in members.items():
    if mask.sum() == 0:
     continue
    body['by_group'][grouping][name] = cell(
     y[mask], left[mask], right[mask], base['speakers'][mask], a.resamples,
     metrics.SEED)
   # CSD is already a difference between groups, so the test applies to the
   # change of its coefficient, once per grouping.
   #
   # THE REFERENCE GROUP IS FIXED ON THE WHOLE SAMPLE HERE AND PASSED INTO
   # EVERY DRAW. It used to be worked out inside fairness from the rows it was
   # handed, which in a draw is that draw's rows. The groups are nearly the
   # same size, so the reference changed in a large share of draws and the one
   # coefficient changed sign with it, which widened these intervals across
   # zero for a reason that has nothing to do with the effect.
   labels = np.empty(len(y), dtype=object)
   for name, mask in members.items():
    labels[mask] = name
   reference = metrics.largest_group(labels)
   expected = [one for one in sorted(set(labels.tolist()))
               if one != reference]
   if len(expected) != 1:
    raise SystemExit('%s has %d non-reference group(s) and this driver '
                     'expects one' % (grouping, len(expected)))
   expected = expected[0]
   base_fair = metrics.fairness(y, left, labels, reference)
   opt_fair = metrics.fairness(y, right, labels, reference)
   coefficient_of = lambda fair: single_coefficient(fair, grouping, expected)
   _, draws = metrics.paired_speaker_draws(base['speakers'], a.resamples,
                                           metrics.SEED)
   changes, lost_the_reference = csd_draws(
    y, left, right, labels, reference, draws, coefficient_of)
   spread = metrics.interval(changes, metrics.EQUIVALENCE_LEVEL)
   verdict = metrics.equivalence(
    'csd', coefficient_of(opt_fair) - coefficient_of(base_fair),
    spread['low'], spread['high'])
   point = coefficient_of(opt_fair) - coefficient_of(base_fair)
   # THE TWO LEVELS, not only their difference. A positive change was read as
   # the option WIDENING a gap, and that reading needs the baseline's own
   # coefficient: a positive change on a negative baseline moves the
   # coefficient towards zero, which is the opposite of widening. Only the
   # difference was recorded, so the direction could not be checked against
   # anything.
   body['by_group'][grouping]['csd_change'] = {
    **asdict(verdict), 'nan_resamples': spread['nan_resamples'],
    'reference_group': base_fair['reference_group'],
    'coefficient_group': sorted(base_fair['csd']['coefficients'])[0],
    'baseline_coefficient': coefficient_of(base_fair),
    'option_coefficient': coefficient_of(opt_fair),
    'what_a_positive_change_means': (
        'the option scores the coefficient group further above its human '
        'score, relative to the reference group, than the baseline does. '
        'Whether that WIDENS a gap or closes one depends on the sign of '
        'baseline_coefficient, which is recorded beside it'),
    **two_sided_p(point, changes)}
  report['by_construct'][construct] = body

 census = {'overall': 0, 'group': 0}
 excluding_zero = {'overall': 0, 'group': 0}
 for construct, body in report['by_construct'].items():
  for half, name, found in every_cell(construct, body):
   census[half] += 1
   if found['verdict'] != 'equivalent':
    failures.append(f'{name}: {found["verdict"]}')
    if found.get('excludes_zero'):
     excluding_zero[half] += 1
 total = census['overall'] + census['group']
 if total != CELLS_PER_OPTION:
  raise ValueError(f'the rule of amendment 3 has {CELLS_PER_OPTION} cells per '
                   f'option and this run read {total} of them ({census}), so the '
                   f'verdict would be over a different rule than the one written')
 report['cells'] = {**census, 'total': total}
 report['failures'] = failures
 report['failures_by_half'] = {
  'overall': sum(1 for f in failures if '/overall/' in f),
  'group': sum(1 for f in failures if '/overall/' not in f)}
 report['failures_excluding_zero_by_half'] = excluding_zero
 report['equivalent'] = not failures
 a.output.mkdir(parents=True, exist_ok=True)
 (a.output / 'equivalence.json').write_text(json.dumps(report, indent=1) + '\n')
 half = report['failures_by_half']
 print(f'{a.label or report["option_name"]}: '
       f'{"equivalent" if report["equivalent"] else "not shown to be equivalent"}'
       f', {len(failures)} of the {total} cells not equivalent'
       f' ({half["overall"]} over everybody, {half["group"]} by group),'
       f' of which {sum(excluding_zero.values())} also exclude zero')
 for line in failures[:12]:
  print(f'    {line}')
 print(f'written: {a.output / "equivalence.json"}')


if __name__ == '__main__':
 main()
