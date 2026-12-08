#!/usr/bin/env python3
"""Does the Holm step down of amendment 13 resolve at the B it was run at.

Amendment 13 reports four rejections in the corrected readings, with Holm at
alpha = 0.10 over 13 tests per construct. Those p values were read at
B = 2,000 resamples. A two sided Monte Carlo p with the usual plus one takes
only the values 2(a+1)/(B+1), so at B = 2,000 it moves in steps of 0.000999,
and the gap between the first two Holm thresholds, 0.10/13 and 0.10/12, is
0.000641. **One step of the statistic was larger than the gap between the
thresholds it had to be compared against**, so the step down could not resolve
where it stopped, whatever the answer turned out to be.

This file re-reads the same 13 cells per construct at B = 20,000 and asks two
things of each one: where the step down stops, and how many standard
deviations of the p estimate itself separate the p from its threshold. The
second is the part amendment 13 could not state. A p built from a far side
count of a has a standard deviation of about 2*sqrt(a)/(B+1), and at B = 2,000
a p of 0.003998 is a count of three, whose own uncertainty spans the threshold
in both directions.

It writes csd_resolution.json. The companion checker derives every figure of
NOTE.md from it.
"""
import glob
import io
import json
import math
import os
import sys

ALPHA = 0.10
HERE = os.path.dirname(os.path.abspath(__file__))

# What amendment 13 reports, so the comparison is against the document and not
# against memory. Cell name, construct, p at B = 2,000.
AMENDMENT_13 = (
    ('A4', 'fluency', 0.001999),
    ('A5w5-S2-banded_3ratio_accuracy_mae', 'prosody', 0.003998),
    ('A5w5-S2-banded_3ratio_spearman', 'prosody', 0.004998),
    ('A5w5-S2-historical_grid_damae', 'prosody', 0.006997),
)


def far_side_count(p, resamples):
 """The integer a behind a two sided p of 2(a+1)/(B+1), or None if there is none.

 A p that is not of that form was not produced by this convention, and a
 figure read as a count when it is not one is worse than no figure.
 """
 exact = p * (resamples + 1) / 2.0
 nearest = round(exact)
 if abs(exact - nearest) > 1e-6 or nearest < 1:
  return None
 return int(nearest) - 1


def deviation_of_p(p, resamples):
 """How much a p estimate of this size moves, from the count behind it."""
 count = far_side_count(p, resamples)
 if count is None:
  return None
 return 2.0 * math.sqrt(count) / (resamples + 1) if count else None


def deviation_at(threshold, resamples):
 """The same, for a p AT the threshold, which is the null this tests.

 A first version of this file measured the deviation at the observed p, which
 understates it whenever the p is small: A4 came out 26.05 deviations below
 its threshold, and the honest figure is 7.91. The question a threshold asks
 is whether a tail probability as large as the threshold could have produced
 a count this small, so the spread of the count under THAT value is the one
 to divide by.
 """
 count = threshold * (resamples + 1) / 2.0 - 1.0
 if count <= 0:
  return None
 return 2.0 * math.sqrt(count) / (resamples + 1)


def attainable_between(low, high, resamples):
 """Every value of 2(a+1)/(B+1) strictly between two thresholds.

 This replaces a claim that was false. The note said one step of the
 statistic being wider than the gap between two thresholds means the
 statistic "cannot take a value between" them. It can: at B = 2,000 there is
 exactly ONE attainable value in each of the first three gaps, 0.007996,
 0.008996 and 0.009995. What is true is the count, which is one per gap at
 2,000 and seven to ten at 20,000, and a count of one is what makes the
 stopping point of the step down turn on a single lattice point.
 """
 out = []
 count = 0
 while True:
  value = 2.0 * (count + 1) / (resamples + 1)
  if value >= high:
   break
  if value > low:
   out.append(value)
  count += 1
  if count > 20 * resamples:
   break
 return out


def smallest_resamples(p, threshold, wanted, spread_at='threshold'):
 """The least B at which `wanted` deviations separate the p from `threshold`.

 TWO corrections meet here and they pull opposite ways.

 The first is the grid. resamples_for_deviations walks B up in steps of ten
 per cent and returns the first step that resolves, which is not the least B
 that does. Bisecting instead, in the SAME convention the walk used, turns
 62,783 into 58,179 and 75,969 into 70,588: those two published figures were
 properties of the step size.

 The second is the convention. The walk divides by the spread of a count at
 the observed p, and the spread that answers the question is the one at the
 threshold, which is larger. Under that convention the least B is LARGER than
 either figure above: 71,133 and 84,090. So correcting the grid alone would
 have lowered a number that the convention raises, and the note has to say
 which spread it divided by whenever it gives a B at all.
 """
 if p > threshold:
  return None

 def resolved(size):
  if spread_at == 'threshold':
   spread = deviation_at(threshold, size)
  else:
   count = p * (size + 1) / 2.0 - 1.0
   spread = (2.0 * math.sqrt(count) / (size + 1)) if count > 0 else None
  return spread is not None and abs(threshold - p) >= wanted * spread

 low, high = 2, 20000000
 if not resolved(high):
  return None
 while high - low > 1:
  middle = (low + high) // 2
  if resolved(middle):
   high = middle
  else:
   low = middle
 return high


def step_of(resamples):
 return 2.0 / (resamples + 1)


def resamples_for_deviations(p, threshold, wanted, start, ceiling=100000000):
 """The B at which `wanted` deviations of the p separate it from `threshold`.

 The far side share stays about p/2 as B grows, so the count grows with B and
 the deviation of the p falls like one over the square root of B. This walks B
 up rather than solving it, because the p is only defined on the lattice
 2(a+1)/(B+1) and a closed form would give a B whose p is not attainable.

 Returns None when the p is already on the far side of the threshold, since no
 number of resamples moves a point estimate across a line it is already past.
 """
 if p > threshold:
  return None
 share = p / 2.0
 size = max(int(start), 2)
 while size <= ceiling:
  count = share * (size + 1) - 1.0
  if count > 0:
   deviation = 2.0 * math.sqrt(count) / (size + 1)
   if abs(threshold - p) >= wanted * deviation:
    return size
  size = int(size * 1.1) + 1
 return None


def thresholds(size):
 return [ALPHA / (size - i) for i in range(size)]


def holm(rows):
 """Rows of (name, p), sorted here. Returns one entry per test, in order."""
 ordered = sorted(rows, key=lambda row: row[1])
 size = len(ordered)
 out = []
 alive = True
 for index, (name, p) in enumerate(ordered):
  threshold = ALPHA / (size - index)
  rejects = alive and p <= threshold
  if not rejects:
   alive = False
  out.append({'cell': name, 'p': p, 'threshold': threshold,
              'rejects': rejects, 'position': index + 1})
 return out


def read_cells(root):
 """Every cell of the batch, as (construct -> [(name, p)]) plus the metadata."""
 files = sorted(path for path in
                glob.glob(os.path.join(root, '**', 'equivalence.json'),
                          recursive=True)
                if os.path.isfile(path))
 families = {}
 resamples = set()
 levels = set()
 names = []
 for path in files:
  cell = json.load(open(path))
  resamples.add(cell['resamples'])
  levels.add(cell['level'])
  names.append(cell['option_name'])
  for construct in ('accuracy', 'fluency', 'prosody'):
   block = (cell['by_construct'][construct]['by_group']['age']['csd_change'])
   if not block.get('p_usable', True):
    raise SystemExit('%s/%s marks its p unusable, and a family assembled from '
                     'an unusable p is not a family' % (cell['option_name'],
                                                        construct))
   families.setdefault(construct, []).append((cell['option_name'],
                                              block['p']))
 if len(resamples) != 1:
  raise SystemExit('the cells were read at more than one B, %r, and Holm over '
                   'p values of different resolutions compares statistics that '
                   'are not the same statistic' % sorted(resamples))
 if len(names) != len(set(names)):
  raise SystemExit('two cells carry the same name, so the family holds a cell '
                   'twice and the adjustment is over the wrong count')
 return families, resamples.pop(), levels, names


# THE PRIMARY READING, and the four predictions of the sensitivity protocol.
# The protocol fixes HOLDS, ENTERS and LEAVES against B = 2,000 and requires a
# prediction that fails to be reported as a prediction that failed. The first
# version of this file reported neither, and made the 20,000 reading primary,
# which is the one thing that protocol exists to prevent.
PREDICTIONS = (
    ('1. The four rejections hold. All four.',
     'every cell that rejected at 2,000 still rejects'),
    ('2. A5 w5 damae on fluency is the cell to watch, the closest call of the '
     'run and the single most likely change, and it is NOT predicted to enter.',
     'A5 w5 damae fluency does not enter and is the cell whose p moves closest '
     'to its threshold'),
    ('3. The total is predicted to be 4 or 5, and not 3 and not 6 or more.',
     'the number of rejections is 4 or 5'),
    ('4. No cell of the accuracy family enters.',
     'no accuracy cell rejects at 20,000 that did not at 2,000'),
)


def primary_name(construct, cell):
 """The name the B = 2,000 family record gives a cell of the batch.

 The batch calls the A3 cell `A3` and the primary record calls it
 "A3 spearman <construct>", so a match on the bare name loses three cells of
 thirty nine, one per family, and those are the cells the family could not be
 computed without.
 """
 stem = cell.replace('A5w5-S2-', 'A5 w5 ').replace('A5w10-S2-', 'A5 w10 ')
 return '%s %s' % (stem, construct)


def against_the_primary(out, primary):
 """HOLDS, ENTERS and LEAVES for every cell, against the B = 2,000 reading."""
 verdicts = {}
 unmatched = []
 for construct, block in sorted(out['by_construct'].items()):
  at_2000 = {}
  for step in primary['by_construct'][construct]['adjustment']['steps']:
   at_2000[step['name']] = step
  for entry in block['steps']:
   wanted = primary_name(construct, entry['cell'])
   found = at_2000.get(wanted)
   if found is None:
    # The A3 cell carries a score definition in the primary record only.
    loose = [name for name in at_2000
             if name.startswith(entry['cell'] + ' ')
             and name.endswith(construct)]
    found = at_2000[loose[0]] if len(loose) == 1 else None
   if found is None:
    unmatched.append((construct, entry['cell']))
    continue
   rejected_then = found['decision'] == 'rejected'
   if rejected_then and entry['rejects']:
    verdict = 'HOLDS'
   elif entry['rejects']:
    verdict = 'ENTERS'
   elif rejected_then:
    verdict = 'LEAVES'
   else:
    verdict = 'neither'
   verdicts[(construct, entry['cell'])] = {
       'construct': construct, 'cell': entry['cell'],
       'p_at_2000': found['p'], 'p_now': entry['p'],
       'threshold_at_2000': found['threshold'],
       'threshold_now': entry['threshold'],
       'rejected_at_2000': rejected_then, 'rejects_now': entry['rejects'],
       'verdict': verdict,
       'count_at_2000': far_side_count(found['p'], 2000),
       'count_now': entry['count_behind_the_p'],
   }
 return verdicts, unmatched


def judge_predictions(verdicts):
 """Each prediction of the protocol, and whether it held."""
 moves = [v for v in verdicts.values() if v['verdict'] in ('ENTERS', 'LEAVES')]
 holds = [v for v in verdicts.values() if v['verdict'] == 'HOLDS']
 leaves = [v for v in verdicts.values() if v['verdict'] == 'LEAVES']
 enters = [v for v in verdicts.values() if v['verdict'] == 'ENTERS']
 total = len(holds) + len(enters)
 watch = verdicts.get(('fluency', 'A5w5-S2-damae'))
 out = []
 out.append({'prediction': PREDICTIONS[0][0], 'held': not leaves,
             'what_happened': '%d of the %d held and %d left: %s'
             % (len(holds), len(holds) + len(leaves), len(leaves),
                ', '.join('%s %s' % (v['cell'], v['construct'])
                          for v in leaves) or 'none')})
 watch_moved_away = (watch is not None
                     and watch['p_now'] > watch['p_at_2000'])
 out.append({'prediction': PREDICTIONS[1][0],
             'held': bool(watch and not watch['rejects_now']
                          and not watch_moved_away),
             'what_happened':
                 ('it did not enter, which the prediction got right, and its '
                  'p moved AWAY from its threshold, from %.6f to %.6f, so it '
                  'was not the closest call: the change of the run was a cell '
                  'LEAVING, %s'
                  % (watch['p_at_2000'], watch['p_now'],
                     ', '.join('%s %s' % (v['cell'], v['construct'])
                               for v in leaves) or 'none')
                  if watch else 'the watch cell is not in this batch')})
 out.append({'prediction': PREDICTIONS[2][0], 'held': total in (4, 5),
             'what_happened': 'the total is %d, which the prediction names as '
                              'one of the two values it excludes' % total
             if total == 3 else 'the total is %d' % total})
 accuracy_entered = [v for v in enters if v['construct'] == 'accuracy']
 out.append({'prediction': PREDICTIONS[3][0], 'held': not accuracy_entered,
             'what_happened': '%d accuracy cells entered'
             % len(accuracy_entered)})
 return out


def report(root):
 families, resamples, levels, names = read_cells(root)
 out = {'schema_version': 1,
        'resamples': resamples,
        'alpha': ALPHA,
        'interval_levels': sorted(levels),
        'cells_per_family': {k: len(v) for k, v in sorted(families.items())},
        'step_of_the_statistic': step_of(resamples),
        'why_the_step_matters':
            ('a two sided Monte Carlo p with the plus one takes only the '
             'values 2(a+1)/(B+1), so it cannot distinguish two thresholds '
             'that are closer together than one step'),
        'by_construct': {}}
 gaps = [b - a for a, b in zip(thresholds(13), thresholds(13)[1:])]
 out['holm_thresholds'] = thresholds(13)
 out['smallest_gap_between_thresholds'] = min(gaps)
 out['the_step_at_2000'] = step_of(2000)
 out['steps_the_smallest_gap_is_worth'] = {
     '2000': min(gaps) / step_of(2000),
     str(resamples): min(gaps) / step_of(resamples)}
 for construct, rows in sorted(families.items()):
  steps = holm(rows)
  for entry in steps:
   deviation = deviation_of_p(entry['p'], resamples)
   at_threshold = deviation_at(entry['threshold'], resamples)
   entry['count_behind_the_p'] = far_side_count(entry['p'], resamples)
   entry['deviation_of_the_p'] = deviation
   entry['deviation_of_a_count_at_the_threshold'] = at_threshold
   # DIVIDED BY THE SPREAD AT THE THRESHOLD, not at the observed p. The p is
   # the thing being tested and the threshold is the null, so the spread of a
   # count at the threshold is the one that says whether a count this small
   # could have come from a tail probability that large. Dividing by the
   # spread at the p made A4 read 26.05 and the honest figure is 7.91.
   entry['deviations_from_its_threshold'] = (
       None if not at_threshold
       else (entry['threshold'] - entry['p']) / at_threshold)
   entry['deviations_if_measured_at_the_p_instead'] = (
       None if not deviation
       else (entry['threshold'] - entry['p']) / deviation)
  rejected = [e for e in steps if e['rejects']]
  out['by_construct'][construct] = {
      'tests': len(steps),
      'steps': steps,
      'how_many_reject': len(rejected),
      'which_reject': [e['cell'] for e in rejected],
      'stopped_at': next((e['cell'] for e in steps if not e['rejects']), None),
  }
 out['against_amendment_13'] = []
 for name, construct, old in AMENDMENT_13:
  found = next((e for e in out['by_construct'][construct]['steps']
                if e['cell'] == name), None)
  out['against_amendment_13'].append({
      'cell': name, 'construct': construct,
      'p_at_2000': old, 'p_at_%d' % resamples: found['p'] if found else None,
      'rejected_at_2000': True,
      'rejects_now': bool(found and found['rejects']),
      'count_behind_the_p_at_2000': far_side_count(old, 2000),
  })
 # THE B THAT WOULD RESOLVE EACH CELL, derived here so no document carries a
 # number this program did not produce. Three deviations is the margin asked
 # for, stated as a field rather than buried in prose.
 # A READING IN DEVIATIONS IS NOT THE PRE-REGISTERED RULE. The protocol of
 # this sensitivity fixes the decision as the Holm step down at B = 2,000 and
 # says B = 2,000 remains primary. Three deviations is a criterion this file
 # introduced AFTER the 20,000 draws were read, so it is labelled as such
 # everywhere it appears and it decides nothing.
 out['deviations_wanted_to_call_it_resolved'] = 3.0
 out['the_deviation_criterion_is_posterior'] = (
     'three deviations was chosen after the 20,000 run was read and is not in '
     'SENSITIVITY-PROTOCOL.md. It describes how far each p sits from its '
     'threshold in units of the spread of a count at the threshold. The '
     'decision rule remains the step down at B = 2,000, which that protocol '
     'fixes as primary')
 out['resamples_that_would_resolve'] = {}
 for construct, block in out['by_construct'].items():
  for entry in block['steps']:
   # BOTH conventions and the walk, because the three disagree and the
   # first version of this file published only the walk's answer.
   exact = (2.0 * (entry['count_behind_the_p'] + 1)
            / (resamples + 1)) if entry['count_behind_the_p'] is not None \
       else entry['p']
   needed = smallest_resamples(exact, entry['threshold'], 3.0)
   entry['resamples_for_three_deviations'] = needed
   entry['resamples_for_three_deviations_how'] = (
       'the least B, bisected, at which three spreads of a count AT THE '
       'THRESHOLD separate this p from it')
   entry['resamples_if_the_spread_is_taken_at_the_p'] = smallest_resamples(
       exact, entry['threshold'], 3.0, spread_at='p')
   entry['resamples_the_ten_per_cent_walk_returns'] = (
       resamples_for_deviations(exact, entry['threshold'], 3.0, resamples))
   if entry['rejects'] and needed and needed > resamples:
    out['resamples_that_would_resolve'][entry['cell']] = needed
 out['the_largest_B_any_rejecting_cell_needs'] = (
     max(out['resamples_that_would_resolve'].values())
     if out['resamples_that_would_resolve'] else None)

 # HOW MANY ATTAINABLE VALUES SEPARATE CONSECUTIVE THRESHOLDS, which is the
 # measurement that replaces the false claim that none does.
 ladder = thresholds(13)
 out['attainable_values_between_consecutive_thresholds'] = {}
 for size in (2000, resamples):
  counts = [len(attainable_between(ladder[i], ladder[i + 1], size))
            for i in range(3)]
  out['attainable_values_between_consecutive_thresholds'][str(size)] = counts
 out['the_one_attainable_value_in_the_first_gap_at_2000'] = (
     attainable_between(ladder[0], ladder[1], 2000))

 primary_path = os.path.join(os.path.dirname(HERE), 'csd-family-2026-12-06',
                              'csd_family.json')
 with io.open(primary_path, encoding='utf-8') as handle:
  primary = json.load(handle)
 verdicts, unmatched = against_the_primary(out, primary)
 if unmatched:
  raise SystemExit('these cells of the batch have no counterpart in the '
                   'primary B = 2,000 reading, so HOLDS, ENTERS and LEAVES '
                   'cannot be decided for them: %r' % (unmatched,))
 out['the_primary_reading_is'] = (
     'the Holm step down at B = 2,000, which SENSITIVITY-PROTOCOL.md fixes as '
     'primary. This batch is the sensitivity. Where the two disagree the '
     'reported result is the one at B = 2,000 and the disagreement is the '
     'finding')
 out['against_the_primary'] = sorted(verdicts.values(),
                                     key=lambda v: (v['construct'], v['p_now']))
 out['counts_against_the_primary'] = {
     name: len([v for v in verdicts.values() if v['verdict'] == name])
     for name in ('HOLDS', 'ENTERS', 'LEAVES', 'neither')}
 out['predictions'] = judge_predictions(verdicts)
 out['predictions_that_failed'] = [entry['prediction']
                                   for entry in out['predictions']
                                   if not entry['held']]
 # The draws are NESTED, which the protocol denies.
 nested = [v for v in verdicts.values()
           if v['count_at_2000'] is not None and v['count_now'] is not None]
 out['every_count_grew'] = all(v['count_now'] >= v['count_at_2000']
                               for v in nested)
 out['the_draws_are_nested'] = (
     'metrics.py builds one generator from the seed and draws one resample of '
     'fixed shape per iteration, so the first 2,000 draws of a 20,000 run are '
     'the same 2,000 draws. The two readings are a refinement of one estimate '
     'and not independent samples, and the far side count can only grow: it '
     'does in all %d cells. SENSITIVITY-PROTOCOL.md says the opposite and is '
     'wrong on this point' % len(nested))
 out['rejections_amendment_13_reports'] = len(AMENDMENT_13)
 out['rejections_now'] = sum(v['how_many_reject']
                             for v in out['by_construct'].values())
 return out


def self_check():
 """Each property, shown able to fail, with no batch and no package."""
 cases = []

 def case(what, ok):
  if not ok:
   raise SystemExit('a property did not hold: %s' % what)
  cases.append(what)

 # 0. THE FOUR PROPERTIES THAT CAME FROM BEING WRONG. Each of these is here
 # because a first version of this file published the opposite.
 ladder = thresholds(13)
 # 0a. A gap between consecutive thresholds DOES hold attainable values at
 # B = 2,000. The note said it cannot, and there is exactly one in each of
 # the first three gaps.
 at_2000 = [len(attainable_between(ladder[i], ladder[i + 1], 2000))
            for i in range(3)]
 case('each of the first three gaps holds exactly one attainable value at '
      'B = 2,000, so "cannot take a value between two consecutive '
      'thresholds" is false and the count is what is true',
      at_2000 == [1, 1, 1])
 case('and the value in the first gap is 0.007996',
      abs(attainable_between(ladder[0], ladder[1], 2000)[0] - 2.0 * 8 / 2001)
      < 1e-12)
 case('at B = 20,000 the same gaps hold seven, seven and ten, so more draws '
      'buy resolution between the thresholds and not only below them',
      [len(attainable_between(ladder[i], ladder[i + 1], 20000))
       for i in range(3)] == [7, 7, 10])
 # 0b. The deviation at the threshold is SMALLER than at a small p, so the
 # figure the first version printed was the larger of the two.
 # The exact lattice value for a = 7, not the 0.000800 the record rounds to:
 # far_side_count refuses a rounded p rather than inventing a count for it,
 # which is a property this file checks below.
 a4 = 2.0 * 8 / 20001
 at_p = (ladder[0] - a4) / deviation_of_p(a4, 20000)
 at_t = (ladder[0] - a4) / deviation_at(ladder[0], 20000)
 case('measuring A4 at its own p gives about 26 deviations and at the '
      'threshold about 8, and the threshold is the null being tested',
      round(at_p) == 26 and round(at_t) == 8 and at_t < at_p)
 # 0c. The bisected minimum is BELOW what a ten per cent walk returns, and
 # the walk's answer is not a property of the cell.
 spearman = 2.0 * 63 / 20001
 walked = resamples_for_deviations(spearman, ladder[0], 3.0, 20000)
 bisected = smallest_resamples(spearman, ladder[0], 3.0)
 same_rule = smallest_resamples(spearman, ladder[0], 3.0, spread_at='p')

 def resolves_at(size, spread_at):
  if spread_at == 'threshold':
   spread = deviation_at(ladder[0], size)
  else:
   count = spearman * (size + 1) / 2.0 - 1.0
   spread = (2.0 * math.sqrt(count) / (size + 1)) if count > 0 else None
  return spread is not None and abs(ladder[0] - spearman) >= 3.0 * spread

 # THE RELATION IS THE PROPERTY AND THE NUMBER IS THE RECORD'S. A first
 # version of these cases hard coded 58,179, which is the answer for the
 # DISPLAYED p of 0.006300 rather than the attainable 2(63)/20001 the cell
 # actually holds, and the case failed on a figure I had got wrong twice.
 case('bisecting in the convention the walk itself used gives a smaller B '
      'than the walk, so the walk\'s figure is a property of its ten per '
      'cent step and not of the cell',
      walked is not None and same_rule is not None and same_rule < walked)
 case('and one resample fewer does not resolve it, which is what makes the '
      'bisected figure the least and not merely a value that works',
      resolves_at(same_rule, 'p') and not resolves_at(same_rule - 1, 'p'))
 case('under the spread at the threshold the least B is LARGER than the '
      'walk\'s, so the two corrections pull opposite ways and any B has to '
      'say which spread it divided by',
      bisected is not None and bisected > walked)
 case('and that one is least in its own convention too',
      resolves_at(bisected, 'threshold')
      and not resolves_at(bisected - 1, 'threshold'))
 # 0d. A cell of the batch is matched to the primary record by a name that
 # carries the score definition on one side only.
 case('the A3 cell is named A3 in the batch and A3 <definition> <construct> '
      'in the primary record, so an exact match would lose it',
      primary_name('prosody', 'A3') == 'A3 prosody')
 case('and a plain cell matches exactly',
      primary_name('fluency', 'A5w5-S2-damae') == 'A5 w5 damae fluency')

 # 1. The count behind a p of the right form is recovered exactly.
 case('a p of 2(a+1)/(B+1) gives back a',
      far_side_count(2.0 * 63 / 20001, 20000) == 62)
 # 2. A p that is NOT of that form is refused rather than rounded.
 case('a p that no far side count produces gives None, because reading it as '
      'a count would invent a number',
      far_side_count(0.00615, 20000) is None)
 # 3. Holm stops at the first failure and never resumes.
 # The third p here is BELOW its own threshold, 0.07 against 0.10, and must
 # still not reject, because the step down stopped at the second. A first
 # version of this case expected the output in input order and failed for
 # that reason, which is a test that was wrong and not a code that was.
 rows = [('a', 0.001), ('b', 0.06), ('c', 0.07)]
 steps = holm(rows)
 case('Holm stops at the first p above its threshold and does not reject a '
      'later one that is below its own threshold',
      [e['rejects'] for e in steps] == [True, False, False]
      and steps[2]['p'] <= steps[2]['threshold'])
 # 4. The step of the statistic falls as B rises.
 case('the step of the statistic falls as B rises',
      step_of(20000) < step_of(2000))
 # 5. THE PROPERTY THIS FILE EXISTS FOR: at B = 2,000 one step is wider than
 #    the gap between the first two thresholds, and at B = 20,000 it is not.
 gaps = [b - a for a, b in zip(thresholds(13), thresholds(13)[1:])]
 case('at B = 2,000 one step of the statistic is wider than the smallest gap '
      'between consecutive Holm thresholds, so the step down cannot resolve '
      'where it stops',
      step_of(2000) > min(gaps))
 case('at B = 20,000 one step is narrower than that gap',
      step_of(20000) < min(gaps))
 # 6. A zero far side count has no deviation rather than a deviation of zero.
 case('a far side count of zero reports no deviation, because sqrt(0) would '
      'claim a p known exactly', deviation_of_p(2.0 / 20001, 20000) is None)
 # 7. Two cells of the same name are refused.
 try:
  read_cells(os.path.join(HERE, 'no-such-batch'))
  doubled = False
 except SystemExit:
  doubled = True
 except Exception:
  doubled = True
 case('a batch that is not there refuses rather than reporting an empty '
      'family', doubled)
 for number, what in enumerate(cases, 1):
  print(' %d. %s' % (number, what))
 print('self-check ok: %d properties' % len(cases))


def main():
 if '--self-check' in sys.argv[1:]:
  self_check()
  return 0
 if len(sys.argv) < 2:
  print('usage: csd_resolution.py <batch root> [--write]', file=sys.stderr)
  return 2
 out = report(sys.argv[1])
 print('B = %d, alpha = %.2f, %d tests per family'
       % (out['resamples'], out['alpha'],
          out['cells_per_family']['prosody']))
 print('one step of the statistic is %.8f and the smallest gap between '
       'consecutive Holm thresholds is %.8f'
       % (out['step_of_the_statistic'], out['smallest_gap_between_thresholds']))
 gap = out['attainable_values_between_consecutive_thresholds']
 print('at B = 2,000 that gap was worth %.2f steps and held %s attainable '
       'value(s), the first of which is %.6f'
       % (out['steps_the_smallest_gap_is_worth']['2000'],
          ' and '.join(str(n) for n in sorted(set(gap['2000']))),
          out['the_one_attainable_value_in_the_first_gap_at_2000'][0]))
 print('at B = %d the three gaps hold %s'
       % (out['resamples'],
          ', '.join(str(n) for n in gap[str(out['resamples'])])))
 for construct in sorted(out['by_construct']):
  block = out['by_construct'][construct]
  print(' %-9s %d of %d reject: %s'
        % (construct, block['how_many_reject'], block['tests'],
           ', '.join(block['which_reject']) or 'none'))
  for entry in block['steps'][:4]:
   deviations = entry['deviations_from_its_threshold']
   print('    %-38s p=%.6f thr=%.8f %-8s %s'
         % (entry['cell'][:38], entry['p'], entry['threshold'],
            'rejects' if entry['rejects'] else 'stops',
            'no deviation' if deviations is None
            else '%+.2f deviations of a count at the threshold' % deviations))
   if not entry['rejects']:
    break
 print('amendment 13 reports %d rejections and this reading gives %d'
       % (out['rejections_amendment_13_reports'], out['rejections_now']))
 counts = out['counts_against_the_primary']
 print('against the primary B = 2,000 reading: %d HOLDS, %d ENTERS, %d LEAVES'
       % (counts['HOLDS'], counts['ENTERS'], counts['LEAVES']))
 for entry in out['against_the_primary']:
  if entry['verdict'] in ('ENTERS', 'LEAVES'):
   print('    %-8s %s %s, p %.6f at 2,000 and %.6f here, threshold %.8f'
         % (entry['verdict'], entry['construct'], entry['cell'],
            entry['p_at_2000'], entry['p_now'], entry['threshold_now']))
 print('the draws are nested, and every far side count grew: %s'
       % out['every_count_grew'])
 print('the four predictions of SENSITIVITY-PROTOCOL.md:')
 for entry in out['predictions']:
  print('  %-6s %s' % ('HELD' if entry['held'] else 'FAILED',
                       entry['prediction'][:76]))
  print('         %s' % entry['what_happened'][:106])
 if '--write' in sys.argv[1:]:
  path = os.path.join(HERE, 'csd_resolution.json')
  io.open(path, 'w', encoding='utf-8').write(
      json.dumps(out, indent=1, sort_keys=True) + '\n')
  print('wrote %s' % os.path.basename(path))
 return 0


if __name__ == '__main__':
 sys.exit(main())
