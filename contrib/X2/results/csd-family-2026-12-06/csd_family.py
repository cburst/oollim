"""The Holm adjustment of amendment 2, over the family amendment 13 fixes.

The method is in `PROTOCOL.md`, committed before this ran. In short: the age CSD
change against A0 on the official test partition is amendment 2's confirmatory
statistic, amendment 13 fixes its family at 13 primary cells per construct, and
the family may be computed only once the last member is read, which A3 was on
5 December 2026.

This reads committed records and computes nothing new. It runs no model, reads
no corpus and takes no figure of time or of memory.

What it refuses rather than repairs:

- a family that is not the size amendment 13 fixes, per construct
- a released-heads cell inside a family, which amendment 7 declares a
  sensitivity and never the headline
- a construct whose members are not the same options as another construct's
- a record with no usable exact p, in the corrected mode. This used to read
  that the records hold intervals and not draws and that the bridge from an
  interval to a p value reaches only a cell holding zero, and that was true of
  the records as they were. They now carry the exact two-sided Monte Carlo p
  of the same draws, so the bridge is not used where a p exists, and a record
  that still has none is refused rather than bounded: a 0.9 interval bounds p
  only at 0.10, the smallest Holm threshold over thirteen cells is
  0.00769231, so a bounded cell could only ever come out as not rejected
  whatever it measured. Three uncorrected A3 cells sat in the corrected family
  exactly that way

Usage:
  python3 csd_family.py --out <dir>   writes <dir>/csd_family.json
  python3 csd_family.py --self-check  the proofs, including that it can reject
"""
import argparse, glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
MODULE = os.path.dirname(RESULTS)
GROUPING = 'age'
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
# A 90 per cent interval is two one sided tests at .05, so the two sided test of
# whether it excludes zero is at 0.10. This is `metrics.EQUIVALENCE_LEVEL` read
# as a level rather than written here as a preference.
LEVEL = 0.90
ALPHA = round(1.0 - LEVEL, 10)
# The rule the module reports as its headline, which is the rule A2's and A4's
# single cells are under. The other four enter the robustness sweep.
HEADLINE_RULE = 'spearman'
# What a cell's rule is called when its record names none. The refit path of
# `test_reading.py` is the only reading in this family that names no selection
# rule, and calling it the headline rule would be an inference rather than a
# reading.
NOT_NAMED = 'not named in the record'


def level_from_metrics():
 """The level the records were computed at, read from the code that made them.

 Written as a literal here it would be a second copy of a number that lives in
 `metrics.py`, and the lemma of the protocol is only true at the level the
 intervals actually carry.
 """
 path = os.path.join(MODULE, 'metrics.py')
 with open(path, encoding='utf-8') as handle:
  for line in handle:
   if line.startswith('EQUIVALENCE_LEVEL'):
    return float(line.split('=')[1].split('#')[0].strip())
 raise SystemExit('%s carries no EQUIVALENCE_LEVEL, so the level of the '
                  'intervals cannot be read and the lemma cannot be applied'
                  % os.path.relpath(path, MODULE))


# Where the readings come from. The reference-group fault of 6 December moved
# every A2, A4 and A5 interval, so a corrected set of records lives in its own
# dated directory and the dated originals are untouched. READINGS names which
# set is read, and the result records it, so a figure can never be read without
# knowing which set produced it.
ORIGINAL = {
 'a1a3': ('test-equivalence-a1-a3-2026-12-05', 'equivalence-*.json'),
 'what': 'the dated readings as first written, with the reference group chosen '
         'inside each bootstrap draw',
 'a2a4': ('test-reading-2026-12-04', 'equivalence-%s.json'),
 'a5': ('a5-test-equivalence', '*', 'equivalence.json'),
}
CORRECTED = {
 'a1a3': ('reference-fixed-2026-12-06/a1a3-test-equivalence', '*',
          'equivalence.json'),
 'what': 'the readings recomputed with the reference group fixed on the whole '
         'sample, which is the only correct one',
 'a2a4': ('reference-fixed-2026-12-06/test-reading', 'equivalence-%s.json'),
 'a5': ('reference-fixed-2026-12-06/a5-test-equivalence', '*',
        'equivalence.json'),
}
READINGS = CORRECTED


def selection_rules():
 """The five selection rules of the module, from the directories of a reading.

 Not listed here. The A5 test equivalence ran every rule and named each run's
 directory after it, so the set is read from those names. A rule that exists and
 is missing from this set would have to be missing from that reading too.
 """
 found = set()
 for path in sorted(glob.glob(os.path.join(RESULTS, *READINGS['a5']))):
  name = os.path.basename(os.path.dirname(path))
  pieces = name.split('-', 2)
  if len(pieces) != 3:
   raise SystemExit('the directory %r of the A5 test equivalence is not named '
                    'window, arm and rule, so the rules cannot be read from it'
                    % name)
  found.add(pieces[2])
 if not found:
  raise SystemExit('no A5 test equivalence directory was found, so the set of '
                   'selection rules cannot be derived and would have to be '
                   'written here as a literal')
 if HEADLINE_RULE not in found:
  raise SystemExit('the rule this program calls the headline, %r, is not among '
                   'the rules the readings carry, %s'
                   % (HEADLINE_RULE, sorted(found)))
 return found


def arm_and_rule(report, path, rules):
 """The arm and the selection rule of one record, from its store path and label.

 Both are read, and they have to agree. The store path is what the test actually
 opened and the label is what the record calls itself, and this module has
 already published one table under the wrong arm because a name was inferred
 from its neighbours instead of being read. Where the label says nothing, the
 path decides. Where neither names a rule but an arm is present, the rule is the
 headline, which is the layout of the first pairing run: one store per arm, no
 rule level.
 """
 def tokens(text):
  out = set()
  for piece in str(text).replace('\\', '/').split('/'):
   for word in piece.replace(',', ' ').split():
    out.add(word)
    for part in word.split('-'):
     out.add(part)
  return out

 from_path = tokens(report['option'])
 from_label = tokens(report['label'])

 def one(found, what, known):
  hits = sorted(found & known)
  if len(hits) > 1:
   raise SystemExit('%s names %s %s and this needs one'
                    % (os.path.relpath(path, MODULE), what, hits))
  return hits[0] if hits else None

 arms = {'S1', 'S2'}
 arm_path = one(from_path, 'arms', arms)
 arm_label = one(from_label, 'arms', arms)
 if arm_path and arm_label and arm_path != arm_label:
  raise SystemExit('%s reads the store of arm %s and calls itself %s, so one of '
                   'the two is wrong and the arm decides whether the cell is '
                   'the primary reading or the declared sensitivity'
                   % (os.path.relpath(path, MODULE), arm_path, arm_label))
 # The refit path of test_reading.py names no arm anywhere, which is why a
 # missing arm is not an error here. It is a refit by construction: that step
 # fits the heads itself and has no released-heads arm to be confused with.
 arm = arm_path or arm_label or 'refit'
 rule_path = one(from_path, 'rules', rules)
 rule_label = one(from_label, 'rules', rules)
 if rule_path and rule_label and rule_path != rule_label:
  raise SystemExit('%s reads the store of rule %s and calls itself %s'
                   % (os.path.relpath(path, MODULE), rule_path, rule_label))
 rule = rule_path or rule_label
 if rule is None:
  rule = HEADLINE_RULE if arm != 'refit' else NOT_NAMED
 return arm, rule


def option_of(report, where):
 """The option this report measured, from its own option_name field.

 option_name is written by the program that ran the test and is the option it
 loaded, so it is the field to read. The option is its leading A and digits:
 'A1' stays 'A1' and 'A5w10-S1-banded_3ratio_accuracy_mae' gives 'A5'.
 """
 name = str(report.get('option_name') or '').strip()
 digits = 0
 while len(name) > 1 + digits and name[1 + digits].isdigit():
  digits += 1
 if not name.startswith('A') or not digits:
  raise SystemExit('%s has option_name %r, which does not begin with an '
                   'option, so which option it measured cannot be read off '
                   'the record' % (where, name))
 return name[:1 + digits]


def window_of(report):
 """The window this report measured, from option_name, or None.

 The A5 reports measure the same option under the same rule in two windows,
 w10 and w5, and the two can disagree: on prosody the w5 window rejects at
 p = 0.004 where w10 holds at p = 0.20. A cell name without the window gives
 both readings ONE name, which hid five pairs in a family of thirteen and
 made a rejected cell unreadable: nobody could tell which window it was. It
 comes from option_name, which the program that ran the test wrote, and not
 from the directory.
 """
 name = str(report.get('option_name') or '').strip()
 rest = name[len(option_of(report, 'option_name')):]
 first = rest.split('-')[0]
 if len(first) > 1 and first[0] == 'w' and first[1:].isdigit():
  return first
 return None


def records():
 """Every age CSD record of the test partition, with its option, arm and rule.

 The option comes from each report's own option_name FIELD and not from its
 directory or its label, so a report filed in the wrong place is still read as
 what it says it is. The label is prose and gets edited: the A5 reports label
 themselves by the window and the rule, with no option in the label at all,
 and parsing the label read 'w10' as the option and refused the whole family.
 The arm and the rule come from the store the test read, cross-checked against
 the label.
 """
 rules = selection_rules()
 where, leaf = READINGS['a2a4']
 paths = [os.path.join(RESULTS, where, leaf % 'A2'),
          os.path.join(RESULTS, where, leaf % 'A4')]
 paths += sorted(glob.glob(os.path.join(RESULTS, *READINGS['a5'])))
 # A1 AND A3 COME FROM READINGS TOO. This path was fixed here rather than in
 # READINGS, so --readings corrected redirected A2, A4 and A5 and left the 20
 # A1 and A3 records as the uncorrected ones. The corrected family therefore
 # held three A3 cells that were read with the reference group chosen inside
 # each draw, and the census mixed 66 corrected readings with 60 old ones.
 paths += sorted(glob.glob(os.path.join(RESULTS, *READINGS['a1a3'])))
 out = []
 for path in paths:
  if not os.path.exists(path):
   raise SystemExit('%s is not here, so the family cannot be assembled'
                    % os.path.relpath(path, MODULE))
  with open(path, encoding='utf-8') as handle:
   report = json.load(handle)
  label = report['label']
  option = option_of(report, os.path.relpath(path, MODULE))
  arm, rule = arm_and_rule(report, path, rules)
  for construct in CONSTRUCTS:
   body = report['by_construct'][construct]['by_group'][GROUPING]
   change = body.get('csd_change')
   if change is None:
    raise SystemExit('%s has no %s csd_change for %s'
                     % (os.path.relpath(path, MODULE), GROUPING, construct))
   exact = change.get('p') if change.get('p_usable') else None
   # A RECORD WITHOUT AN EXACT p IS REFUSED in the corrected mode. A 0.9
   # interval bounds p only at 0.10 and the smallest Holm threshold over
   # thirteen cells is 0.00769, so a record with no p can only ever enter as
   # not rejected, whatever it measures. Letting that pass is how three
   # uncorrected A3 cells sat in the corrected family.
   if exact is None and READINGS is CORRECTED:
    raise SystemExit('%s carries no usable exact p, so it cannot be placed in '
                     'the step down and would enter as not rejected whatever '
                     'it measures. Rerun that cell with the corrected '
                     'equivalence.py' % os.path.relpath(path, MODULE))
   out.append({'option': option, 'arm': arm, 'rule': rule, 'label': label,
               'window': window_of(report),
               'p': None if exact is None else float(exact),
               'p_is': change.get('p_is'),
               # THE TWO LEVELS, so the direction of a positive change can be
               # read. A positive difference on a negative baseline moves the
               # coefficient towards zero, which is not a widening, and with
               # only the difference stored nothing could tell the two apart.
               'baseline_coefficient': change.get('baseline_coefficient'),
               'option_coefficient': change.get('option_coefficient'),
               'construct': construct, 'record': os.path.relpath(path, MODULE),
               'difference': float(change['difference']),
               'low': float(change['low']), 'high': float(change['high']),
               'verdict': change['verdict'],
               'excludes_zero': not (float(change['low']) <= 0.0
                                     <= float(change['high']))})
 return out


def family(read, construct, a3_rule=HEADLINE_RULE):
 """The 13 cells of one construct's family, under amendment 13's rule.

 A2 and A4 contribute their single cell, A5 its ten primary cells and A3 the one
 cell of the rule the caller names. The released-heads arm of every option is
 out, and A1 and A6 are outside the family by amendment 2 line 31.
 """
 mine = [c for c in read if c['construct'] == construct and c['arm'] != 'S1']
 chosen = []
 for cell in mine:
  if cell['option'] == 'A1':
   continue
  if cell['option'] == 'A3' and cell['rule'] != a3_rule:
   continue
  chosen.append(cell)
 counts = {}
 for cell in chosen:
  counts[cell['option']] = counts.get(cell['option'], 0) + 1
 expected = {'A2': 1, 'A3': 1, 'A4': 1, 'A5': 10}
 if counts != expected:
  raise SystemExit('the %s family holds %r and amendment 13 fixes %r, so this '
                   'is not the family it fixes' % (construct, counts, expected))
 if any(c['arm'] == 'S1' for c in chosen):
  raise SystemExit('a released-heads cell reached the %s family, which '
                   'amendment 7 declares a sensitivity and never the headline'
                   % construct)
 return chosen


def p_at_least(cell, alpha):
 """The lower bound on a cell's two sided p value that its interval gives.

 The lemma of the protocol: if the percentile interval of the level the records
 carry holds zero, then at least `alpha / 2` of the draws fall at or below zero
 and at least `alpha / 2` at or above it, so the two sided percentile p value is
 at least `alpha`. A cell whose interval excludes zero has a p value below
 `alpha` and the records do not say how far below, so it gets no bound.
 """
 if cell['excludes_zero']:
  return None
 return alpha


def holm(cells, alpha):
 """Holm's step down over a family, with p values that may be lower bounds.

 Each cell carries `p` when its exact value is known and `p_at_least` when the
 records only bound it. A bound is enough whenever it is above the threshold the
 step would compare it against, because a p value above its threshold stops the
 procedure. It is not enough otherwise, and then this refuses instead of
 guessing a rank.
 """
 m = len(cells)

 def rank_key(cell):
  """Where a cell sits in the step down, with an unplaceable cell first.

  A cell with neither an exact p value nor a bound is one whose interval
  excludes zero, so its p value is below alpha and therefore below every bound
  this program can hold. It sorts ahead of all of them, which is where the
  refusal has to happen: at the rank with the smallest threshold.
  """
  exact = cell.get('p')
  if exact is not None:
   return (1, exact, cell['name'])
  bound = cell.get('p_at_least')
  if bound is None:
   return (0, 0.0, cell['name'])
  return (1, bound, cell['name'])

 ordered = sorted(cells, key=rank_key)
 out = []
 rejected = 0
 stopped = False
 for index, cell in enumerate(ordered):
  threshold = alpha / (m - index)
  exact = cell.get('p')
  bound = cell.get('p_at_least')
  if stopped:
   decision, why = 'not rejected', 'the step down stopped before this rank'
  elif exact is not None:
   if exact <= threshold:
    decision, why = 'rejected', 'p %.6g is at or below %.6g' % (exact, threshold)
    rejected += 1
   else:
    decision, why = 'not rejected', 'p %.6g is above %.6g' % (exact, threshold)
    stopped = True
  elif bound is not None and bound > threshold:
   decision, why = ('not rejected',
                    'p is at least %.6g, which is above %.6g' % (bound, threshold))
   stopped = True
  else:
   raise SystemExit('%s has no exact p value and no bound above its threshold '
                    'of %.6g, so its rank in the step down cannot be derived '
                    'from an interval. What is owed is a rerun of that cell in '
                    'equivalence.py with the bootstrap draws stored rather than '
                    'summarised' % (cell['name'], threshold))
  out.append({'name': cell['name'], 'rank': index + 1, 'threshold': threshold,
              'p': exact, 'p_at_least': bound, 'decision': decision,
              'why': why})
 return {'tests': m, 'alpha': alpha, 'first_threshold': alpha / m,
         'rejected': rejected, 'steps': out}


def adjust(read, a3_rule=HEADLINE_RULE):
 """The three families and their adjustments."""
 alpha = round(1.0 - level_from_metrics(), 10)
 out = {}
 members = {}
 for construct in CONSTRUCTS:
  cells = family(read, construct, a3_rule)
  members[construct] = sorted('%s/%s' % (c['option'], c['rule']) for c in cells)
  prepared = []
  for cell in cells:
   named = ('%s %s' % (cell['option'], cell['construct'])
            if cell['rule'] == NOT_NAMED
            else '%s %s %s' % (cell['option'], cell['rule'], cell['construct']))
   if cell.get('window'):
    named = '%s %s %s %s' % (cell['option'], cell['window'], cell['rule'],
                             cell['construct'])
   # The EXACT p, when the record carries it. A 0.9 level interval bounds p
   # only at 0.10 and the smallest Holm threshold over thirteen cells is
   # 0.00769, so a bound is almost never enough to place a cell: without the
   # exact p this refused the whole family. It was hardcoded to None here even
   # after equivalence.py began recording it.
   prepared.append({'name': named, 'p': cell['p'],
                    'p_at_least': p_at_least(cell, alpha)})
  # TWO CELLS MAY NOT SHARE A NAME. Without the window in the name, five of
  # the thirteen prosody cells were a second reading of a cell already there,
  # and the step down ranked two different measurements under one label.
  counted = {}
  for one in prepared:
   counted[one['name']] = counted.get(one['name'], 0) + 1
  doubled = sorted(name for name, many in counted.items() if many > 1)
  if doubled:
   raise SystemExit('%d cell name(s) of the %s family name more than one '
                    'measurement, %r, so a rejected cell could not be traced '
                    'to the reading it came from'
                    % (len(doubled), construct, doubled))
  verdicts = {}
  for cell in cells:
   verdicts[cell['verdict']] = verdicts.get(cell['verdict'], 0) + 1
  out[construct] = {'adjustment': holm(prepared, alpha), 'verdicts': verdicts,
                    'cells': sorted(cells, key=lambda c: (c['option'], c['rule'])),
                    'largest': max(cells, key=lambda c: abs(c['difference']))}
 if len({tuple(v) for v in members.values()}) != 1:
  raise SystemExit('the three constructs do not hold the same members: %r, and '
                   'amendment 13 fixes one rule for all three' % members)
 return out


def census(read):
 """Every age CSD cell of the test partition, and how many exclude zero.

 Amendment 13 rests on a census of 66 cells read before A3. This reports the
 census as it now stands, which is a superset, so the fact the amendment rests
 on can be re-read rather than taken on its date.
 """
 excluding = [c for c in read if c['excludes_zero']]
 return {'cells': len(read), 'excluding_zero': len(excluding),
         'by_option': {o: sum(1 for c in read if c['option'] == o)
                       for o in sorted({c['option'] for c in read})},
         'excluding': ['%s %s %s' % (c['option'], c['rule'], c['construct'])
                       for c in excluding]}


def self_check():
 """Four properties, each shown able to fail.

 Over the corrected readings this program rejects 4 cells of the 39, and
 over the uncorrected ones it rejected none. A program that reached either
 conclusion whatever it was given would be worth nothing. So the step down is shown rejecting, the refusal is
 shown biting, the lemma is tested on draws rather than asserted, and a family
 of the wrong shape is refused.
 """
 # 1. The step down can reject, and it rejects what Holm rejects and not what
 # Bonferroni would. Three cells, alpha 0.10, thresholds .10/3, .10/2, .10.
 cells = [{'name': 'a', 'p': 0.01}, {'name': 'b', 'p': 0.04},
          {'name': 'c', 'p': 0.5}]
 result = holm(cells, 0.10)
 assert result['rejected'] == 2, result
 assert [s['decision'] for s in result['steps']] == [
  'rejected', 'rejected', 'not rejected'], result['steps']
 # The second cell is rejected at .10/2 = .05 and Bonferroni at .10/3 = .0333
 # would not reject it, so the procedure is Holm and not Bonferroni.
 assert result['steps'][1]['threshold'] > 0.10 / 3, result['steps'][1]
 # 2. The step down stops, which is what makes it a step down rather than a
 # comparison per test. Two cells at alpha 0.10 have thresholds .05 and .10. The
 # first fails its own threshold, so the second is not rejected even though 0.07
 # is below the .10 it would have been compared against.
 stopping = holm([{'name': 'a', 'p': 0.06}, {'name': 'b', 'p': 0.07}], 0.10)
 assert stopping['rejected'] == 0, stopping
 assert stopping['steps'][1]['threshold'] > stopping['steps'][1]['p'], stopping
 assert 'stopped' in stopping['steps'][1]['why'], stopping['steps'][1]
 # The order the cells arrive in does not decide anything, because the procedure
 # sorts: the same two p values in the other order give the same result.
 assert holm([{'name': 'b', 'p': 0.07}, {'name': 'a', 'p': 0.06}],
             0.10)['rejected'] == 0, 'the arrival order changed the outcome'
 # 3. A bound that is not above its threshold is refused rather than ranked.
 try:
  holm([{'name': 'a', 'p_at_least': None}, {'name': 'b', 'p_at_least': 0.10}],
       0.10)
 except SystemExit as problem:
  assert 'draws stored' in str(problem), problem
 else:
  raise AssertionError('a cell with no bound above its threshold was ranked, so '
                       'a cell whose interval excludes zero would be placed by '
                       'guesswork')
 # A bound of exactly the threshold is not above it and is also refused, because
 # the lemma gives "at least" and an equality decides nothing.
 try:
  holm([{'name': 'a', 'p_at_least': 0.10}], 0.10)
 except SystemExit:
  pass
 else:
  raise AssertionError('a bound equal to its threshold was accepted as above it')
 # 4. The lemma, tested on draws instead of asserted. An interval of the level
 # that holds zero must give a two sided p value of at least alpha, and one that
 # excludes zero must give one below it.
 import numpy as np
 rng = np.random.default_rng(7)
 for shift, expect_holds in ((0.0, True), (3.0, False)):
  draws = rng.normal(shift, 1.0, 4000)
  low, high = np.percentile(draws, [100 * (1 - LEVEL) / 2,
                                    100 * (1 + LEVEL) / 2])
  holds = low <= 0.0 <= high
  below = float(np.mean(draws <= 0.0))
  above = float(np.mean(draws >= 0.0))
  p = 2 * min(below, above)
  assert holds == expect_holds, (shift, low, high)
  if holds:
   assert p >= ALPHA - 1e-12, (shift, p)
  else:
   assert p < ALPHA, (shift, p)
 # 5. A family of the wrong shape is refused, and so is a released-heads cell.
 def made(option, rule, arm='S2', construct='accuracy', low=-0.1, high=0.1):
  return {'option': option, 'arm': arm, 'rule': rule, 'label': option,
          'construct': construct, 'record': 'planted', 'difference': 0.0,
          'low': low, 'high': high, 'verdict': 'equivalent',
          'excludes_zero': not (low <= 0 <= high)}
 short = [made('A2', 'spearman'), made('A4', 'spearman')]
 try:
  family(short, 'accuracy')
 except SystemExit as problem:
  assert 'not the family it fixes' in str(problem), problem
 else:
  raise AssertionError('a family of two was accepted as the family of 13')
 full = ([made('A2', 'spearman'), made('A3', 'spearman'), made('A4', 'spearman')]
         + [made('A5', 'r%d' % i) for i in range(10)])
 assert len(family(full, 'accuracy')) == 13, 'the family of 13 was not assembled'
 assert len(family(full + [made('A5', 'r0', arm='S1')], 'accuracy')) == 13, (
  'a released-heads cell changed the family instead of being dropped')
 assert len(family(full + [made('A1', 'spearman')], 'accuracy')) == 13, (
  'A1 entered the family, and amendment 2 line 31 puts it outside')
 # And a second cell for one option is refused, so a rule taken twice cannot
 # inflate the family.
 try:
  family(full + [made('A3', 'spearman')], 'accuracy')
 except SystemExit:
  pass
 else:
  raise AssertionError('two cells for A3 were accepted')
 print('self-check ok: the step down rejects two of three and is Holm rather '
       'than Bonferroni, a p value above its threshold stops it, a cell with no '
       'usable bound is refused rather than ranked, the lemma holds on draws '
       'and fails where it should, and a family of the wrong shape, a '
       'released-heads cell and a doubled option are each refused')


def main():
 ap = argparse.ArgumentParser()
 ap.add_argument('--out', default=HERE)
 ap.add_argument('--readings', default='corrected',
                 choices=('corrected', 'original'),
                 help='which set of readings to assemble the family from. '
                      'corrected is the one with the reference group fixed on '
                      'the whole sample, which is the only correct one. '
                      'original is kept so that the superseded figures can be '
                      'reproduced rather than quoted from memory')
 ap.add_argument('--self-check', action='store_true')
 global READINGS
 a = ap.parse_args()
 READINGS = CORRECTED if a.readings == 'corrected' else ORIGINAL
 self_check()
 if a.self_check:
  return 0
 read = records()
 report = {'schema_version': 'x2-csd-family-v2',
           'what': 'the Holm adjustment of amendment 2 over the family '
                   'amendment 13 fixes, computed once after its last member '
                   'was read',
           'readings': a.readings,
           'readings_are': READINGS['what'],
           'why_this_field_exists': (
               'the reference group of the fairness measures was chosen '
               'inside each bootstrap draw, which moved every interval of '
               'this family. Both sets of readings are kept and a figure '
               'cannot be read without knowing which one produced it'),
           'grouping': GROUPING, 'level': level_from_metrics(),
           'alpha': round(1.0 - level_from_metrics(), 10),
           'headline_rule': HEADLINE_RULE,
           'census': census(read), 'by_construct': {}, 'robustness': {}}
 families = adjust(read)
 for construct, found in sorted(families.items()):
  report['by_construct'][construct] = {
   'adjustment': found['adjustment'],
   # EVERY FIELD A READER OF THE NOTE NEEDS. This projection dropped the two
   # coefficient levels, the exact p, the window and the label, and the note
   # states all of them, so eighteen of its figures came from a record that
   # does not hold them and no sweep could have found a wrong one. The
   # projection exists so the record is not the cells twice over, and it now
   # drops only what is reconstructible from what it keeps.
   'members': [{'option': c['option'], 'rule': c['rule'], 'arm': c['arm'],
                'record': c['record'], 'difference': c['difference'],
                'low': c['low'], 'high': c['high'],
                'excludes_zero': c['excludes_zero'],
                'label': c['label'], 'window': c['window'],
                'p': c['p'], 'p_is': c['p_is'],
                'baseline_coefficient': c['baseline_coefficient'],
                'option_coefficient': c['option_coefficient']}
               for c in found['cells']],
   'verdicts': found['verdicts'],
   'largest': {'option': found['largest']['option'],
               'rule': found['largest']['rule'],
               'difference': found['largest']['difference'],
               'low': found['largest']['low'],
               'high': found['largest']['high']}}
 rules = sorted({c['rule'] for c in read if c['option'] == 'A3'})
 for rule in rules:
  alternative = adjust(read, rule)
  report['robustness'][rule] = {
   construct: alternative[construct]['adjustment']['rejected']
   for construct in CONSTRUCTS}
 totals = {sum(v.values()) for v in report['robustness'].values()}
 if len(totals) != 1:
  raise SystemExit('the five rules of A3 give %r rejections in total, so the '
                   'choice of rule carries the result and amendment 13 cannot '
                   'leave it to this program' % sorted(totals))
 out = os.path.join(a.out, 'csd_family.json')
 with open(out, 'w', encoding='utf-8') as handle:
  json.dump(report, handle, indent=1, sort_keys=True)
  handle.write('\n')
 rejected = sum(report['by_construct'][c]['adjustment']['rejected']
                for c in CONSTRUCTS)
 print('%d age cell(s) read on the test partition, %d excluding zero'
       % (report['census']['cells'], report['census']['excluding_zero']))
 print('%d famil(ies) of %d test(s) at alpha %.2f, first threshold %.6g, '
       '%d rejection(s) in total'
       % (len(CONSTRUCTS),
          report['by_construct']['accuracy']['adjustment']['tests'],
          report['alpha'],
          report['by_construct']['accuracy']['adjustment']['first_threshold'],
          rejected))
 print('the same total with each of the %d rule(s) of A3 in its place: %s'
       % (len(rules), ', '.join(rules)))
 print('written to %s' % os.path.relpath(out, MODULE))
 return 0


if __name__ == '__main__':
 sys.exit(main())
