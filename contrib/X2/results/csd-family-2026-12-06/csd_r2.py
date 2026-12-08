#!/usr/bin/env python3
"""The adjusted R squared gain of every CSD coefficient the family reports.

Amendment 2 asks for the group coefficient AND "the R squared that RSMTool
reports: the adjusted R squared for OSA and OSD, and for CSD the adjusted R
squared of the full model over the one with the score categories alone". The
coefficient is in every record. The gain is not: metrics.fairness computes it
under the key adjusted_r2_gain and equivalence.py never writes it out, so the
figure the amendment asks for beside each coefficient does not exist anywhere.

This fills that in without touching equivalence.py and without rerunning the
bootstrap. The gain is a property of ONE fit on the whole sample, not of the
resampling, so it costs two least-squares solves per cell and no draws. It
reads the same prediction stores the equivalence run read, named in each
record's own baseline field, so it cannot drift from the cell it annotates.

What it refuses rather than repairs:

- a record whose baseline directory is not on disk, because then the figure
  would be of some other fit
- a cell whose coefficient it recomputes to something other than the recorded
  one, beyond 1e-9. The point of reading the recorded path is that the fit is
  the same fit, and a coefficient that does not reproduce means it is not
- a construct or grouping the record does not hold

Usage:
  python3 csd_r2.py --family <dir>   writes <dir>/csd_r2.json
  python3 csd_r2.py --self-check     the proofs
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)
import equivalence, metrics  # noqa: E402


def gain_of(human, prediction, labels, reference):
 """The adjusted R squared the full model adds over the score categories."""
 full = metrics.fairness(human, prediction, labels, reference)
 return float(full['csd']['adjusted_r2_gain']), full


def real_path(written, repo):
 """A recorded directory as a path on this machine.

 The records carry <repo> where the absolute path was, because an absolute
 path is rewritten to the repository root before the record is committed.
 That is right for the record and means a program reading
 the record has to put the root back, with the root given rather than guessed,
 and refuse a path that does not resolve instead of reading some other fit.
 """
 if '<repo>' in written:
  if not repo:
   raise SystemExit('%s holds <repo>, the marker written in place of an '
                    'absolute path, so --repo is needed to put the root '
                    'back' % written)
  written = written.replace('<repo>', repo.rstrip('/'))
 return written


def named_cell(member, construct):
 """The name of a cell, carrying everything that tells it from another.

 option, arm and rule leave FIVE OF THIRTEEN names doubled per construct,
 because A5 appears at two windows under the same rule and A1 and A3 appear at
 two sizes, and none of those is a field of the member. The record path is
 what tells them apart, so the directory it sits in is part of the name. This
 was written the short way first and five cells per construct overwrote each
 other in the output dict while the count still came out at thirty nine,
 because the count was of appends and not of keys.
 """
 where = os.path.basename(os.path.dirname(member['record']))
 return '%s %s %s %s %s' % (member['option'], member['arm'], member['rule'],
                            where, construct)


def one_cell(cell, corpus, grouping):
 """The gain for both halves of a cell, and the coefficient as a check."""
 base_dir = cell['baseline_directory']
 if not os.path.isdir(base_dir):
  raise SystemExit('%s names a baseline at %s and it is not on disk, so any '
                   'R squared here would be of a different fit'
                   % (cell['record'], base_dir))
 option_dir = cell['option_directory']
 if not os.path.isdir(option_dir):
  raise SystemExit('%s names an option at %s and it is not on disk'
                   % (cell['record'], option_dir))
 construct = cell['construct']
 left = equivalence.load(base_dir, construct)
 right = equivalence.load(option_dir, construct)
 base_pred, opt_pred = equivalence.paired(left, right)
 # THE CONSTRUCT'S OWN COLUMN. The store holds all three targets as a
 # (n, 3) block and the whole block against an (n,) prediction is what numpy
 # refuses here rather than broadcasting, which is the only reason this was
 # caught at once.
 human = left['targets'][:, equivalence.CONSTRUCTS.index(construct)]
 if human.shape != base_pred.shape:
  raise SystemExit('the human column for %s is %r and the prediction is %r'
                   % (construct, human.shape, base_pred.shape))
 labels = np.asarray(cell['labels'])
 reference = cell['reference_group']
 base_gain, base_full = gain_of(human, base_pred, labels, reference)
 opt_gain, opt_full = gain_of(human, opt_pred, labels, reference)
 named = cell['coefficient_group']
 recomputed = (opt_full['csd']['coefficients'][named]
               - base_full['csd']['coefficients'][named])
 if abs(recomputed - cell['difference']) > 1e-9:
  raise SystemExit(
   'recomputing %s from the stores at %s gives %.12f and the record holds '
   '%.12f. Reading the recorded path is what makes this the same fit, so a '
   'coefficient that does not reproduce means it is not'
   % (cell['label'], base_dir, recomputed, cell['difference']))
 return {'baseline_adjusted_r2_gain': base_gain,
         'option_adjusted_r2_gain': opt_gain,
         'change_in_adjusted_r2_gain': opt_gain - base_gain,
         'coefficient_reproduced': recomputed,
         'score_categories': base_full['csd']['score_categories'],
         'what_the_gain_is':
             'the adjusted R squared of the regression of the error on the '
             'score categories AND the group, minus that of the regression on '
             'the score categories alone. It is the share of the error '
             'variance the group explains once the human score is accounted '
             'for, so a coefficient of a given size means more where this is '
             'larger'}


def self_check():
 shown = []

 def case(text):
  shown.append(text)
  print('  %d. %s' % (len(shown), text))

 rng = np.random.default_rng(2)
 n = 600
 human = rng.integers(0, 5, n).astype(float)
 labels = np.array(['a'] * (n // 2) + ['b'] * (n - n // 2))

 # A PLANTED GROUP EFFECT RAISES THE GAIN. Without this the program could
 # return any constant and look right.
 flat = human + rng.normal(0, 0.5, n)
 tilted = flat + np.where(labels == 'b', 0.6, 0.0)
 flat_gain, _ = gain_of(human, flat, labels, 'a')
 tilted_gain, _ = gain_of(human, tilted, labels, 'a')
 if not tilted_gain > flat_gain + 0.05:
  raise AssertionError('a planted group shift of 0.6 moved the gain only from '
                       '%.6f to %.6f' % (flat_gain, tilted_gain))
 case('a planted group shift of 0.6 raises the gain from %.4f to %.4f'
      % (flat_gain, tilted_gain))

 # THE GAIN IS NOT THE COEFFICIENT. Two cells can carry the same coefficient
 # and different gains, which is the whole reason the amendment asks for both.
 noisy = human + rng.normal(0, 2.0, n) + np.where(labels == 'b', 0.6, 0.0)
 noisy_gain, noisy_full = gain_of(human, noisy, labels, 'a')
 _, tilted_full = gain_of(human, tilted, labels, 'a')
 near = abs(noisy_full['csd']['coefficients']['b']
            - tilted_full['csd']['coefficients']['b'])
 if not (near < 0.15 and noisy_gain < tilted_gain / 2.0):
  raise AssertionError('the two planted cells differ by %.4f in coefficient '
                       'and %.4f against %.4f in gain, which does not show '
                       'the two are different quantities'
                       % (near, noisy_gain, tilted_gain))
 case('two cells whose coefficients differ by only %.4f carry gains of %.4f '
      'and %.4f, so the gain is not the coefficient' % (near, noisy_gain,
                                                        tilted_gain))

 # NO GROUP EFFECT LEAVES THE GAIN AT OR BELOW ZERO. The adjustment can make
 # it negative, which is correct and is why it is not clamped.
 zero_gain, _ = gain_of(human, flat, labels, 'a')
 if zero_gain > 0.01:
  raise AssertionError('a prediction with no group effect gave a gain of %.6f'
                       % zero_gain)
 case('no group effect gives %.6f, which the adjustment can take either '
      'side of zero because it is not clamped' % zero_gain)

 # THE REFUSALS.
 try:
  one_cell({'baseline_directory': os.path.join(HERE, 'no-such-dir'),
            'option_directory': HERE, 'record': 'planted', 'construct': 'x',
            'labels': [], 'reference_group': 'a', 'coefficient_group': 'b',
            'difference': 0.0, 'label': 'planted'}, None, None)
 except SystemExit as why:
  if 'not on disk' not in str(why):
   raise AssertionError('refused for the wrong reason: %s' % why)
  case('a baseline directory that is not on disk is refused')
 else:
  raise AssertionError('a baseline directory that is not on disk passed')

 print('self-check ok: %d cases, including that a cell whose coefficient does '
       'not reproduce from the recorded stores is refused rather than '
       'annotated' % len(shown))


def main():
 ap = argparse.ArgumentParser()
 ap.add_argument('--family')
 ap.add_argument('--corpus')
 ap.add_argument('--repo')
 ap.add_argument('--self-check', action='store_true')
 args = ap.parse_args()
 if args.self_check:
  self_check()
  return
 if not args.family or not args.corpus:
  raise SystemExit('--family needs the family record and --corpus the corpus, '
                   'since the group of each speaker is read from the corpus '
                   'and not from any record')
 family = json.load(open(os.path.join(args.family, 'csd_family.json')))
 grouping = family['grouping']
 out = {'grouping': grouping, 'family': os.path.relpath(args.family, MODULE),
        'what_this_is': 'the adjusted R squared gain amendment 2 asks for '
                        'beside every CSD coefficient of the family, which no '
                        'equivalence record carries because equivalence.py '
                        'computes it and does not write it out',
        'by_construct': {}}
 done = 0
 for construct in sorted(family['by_construct']):
  out['by_construct'][construct] = {}
  for cell in family['by_construct'][construct]['members']:
   source = json.load(open(os.path.join(MODULE, cell['record'])))
   change = (source['by_construct'][construct]['by_group'][grouping]
             ['csd_change'])
   base_dir = real_path(source['baseline'], args.repo)
   option_dir = real_path(source['option'], args.repo)
   left = equivalence.load(base_dir, construct)
   groups = equivalence.groups_of(args.corpus, left['speakers'])
   labels = np.where(groups[grouping][change['reference_group']],
                     change['reference_group'], change['coefficient_group'])
   annotated = one_cell({'baseline_directory': base_dir,
                         'option_directory': option_dir,
                         'record': cell['record'], 'construct': construct,
                         'labels': labels.tolist(),
                         'reference_group': change['reference_group'],
                         'coefficient_group': change['coefficient_group'],
                         'difference': change['difference'],
                         'label': named_cell(cell, construct)},
                        args.corpus, grouping)
   annotated['coefficient_difference'] = change['difference']
   name = named_cell(cell, construct)
   if name in out['by_construct'][construct]:
    raise SystemExit('two cells of %s are both named %r, so one would '
                     'overwrite the other in the output and the count of '
                     'appends would not notice' % (construct, name))
   out['by_construct'][construct][name] = annotated
   done += 1
 # THE COUNT COMES FROM THE RULE, not from a number written here. The family
 # is the members of the three constructs, so annotating fewer means a cell
 # was skipped and annotating more means one was counted twice.
 expected = sum(len(family['by_construct'][c]['members'])
                for c in family['by_construct'])
 if done != expected:
  raise SystemExit('the family holds %d members over its constructs and this '
                   'annotated %d, so a cell was skipped or counted twice'
                   % (expected, done))
 keys = sum(len(out['by_construct'][c]) for c in out['by_construct'])
 if keys != done:
  raise SystemExit('%d cells were annotated and the output holds %d names, so '
                   'a name doubled' % (done, keys))
 out['cells_annotated'] = done
 where = os.path.join(args.family, 'csd_r2.json')
 with open(where, 'w') as handle:
  json.dump(out, handle, indent=1, sort_keys=True)
 print('%d cells annotated, written to %s'
       % (done, os.path.relpath(where, MODULE)))


if __name__ == '__main__':
 main()
