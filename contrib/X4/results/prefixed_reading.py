#!/usr/bin/env python3
"""The pre-fixed reading, and the exposure comparison, with no maximum over arms.

A table of "the best Pearson on T-all with these blocks and without them"
would be a maximum over fifteen block sets and five selection rules, read on
the partition that informs no choice. It would also hide the choice behind a
rule name: a label such as "S3 development-selected" names the rule, whose
penalty is chosen on development, and says nothing about the block set having
been picked by test Pearson.

So this computes two things that are not maxima.

  THE PRE-FIXED READING. The released heads as distributed, S1 with the
  spearman rule, on the block set the release ships for each construct, with a
  speaker bootstrap interval.

  THE EXPOSURE COMPARISON, on a pair fixed in advance rather than picked by
  the answer: the released block set for accuracy against the same set with
  the exposed blocks removed, with a PAIRED speaker bootstrap interval of the
  difference. Paired because the question is whether one beats the other on
  the same speakers, and two marginal intervals overlapping says nothing about
  that.

  python3 prefixed_reading.py --self-check
  python3 prefixed_reading.py
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(HERE)
DRAWS = 2000
SEED = 42
LEVEL = 0.05
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
# The rule the release distributes. Not a choice made here.
RULE = 'S1|spearman'
# The coverage the card reads, named once so the comparison against the
# record cannot drift to a different one.
COVERAGE = 'T-all'
# The exposed blocks, named in the card's "Upstream exposure" section.
EXPOSED = ('phoneticxeus', 'ipa')


def pearson(a, b):
 a = np.asarray(a, float).ravel()
 b = np.asarray(b, float).ravel()
 if a.shape != b.shape:
  raise ValueError('pearson was given %s and %s' % (a.shape, b.shape))
 if a.size < 3:
  return None
 a = a - a.mean()
 b = b - b.mean()
 under = np.sqrt((a * a).sum() * (b * b).sum())
 return float((a * b).sum() / under) if under > 0 else None


def speaker_draws(speakers, draws=DRAWS, seed=SEED):
 """Row indices per draw, speakers taken with all of their rows.

 THE SAME SCHEME AS evaluate.py, deliberately, because this program's figures
 sit in a table beside the record's: default_rng(seed).integers for the draws
 and nanquantile for the ends. Two generators, or two quantile methods, give
 two different intervals from the same rows, and both are bootstraps.
 """
 order = sorted(set(speakers.tolist()))
 where = [np.flatnonzero(speakers == name) for name in order]
 taken = np.random.default_rng(seed).integers(0, len(order), (draws, len(order)))
 for row in taken:
  yield np.concatenate([where[index] for index in row])


def interval(values, level=LEVEL):
 """The record's quantiles, not an index cut into the sorted values."""
 kept = np.array([one for one in values if one is not None], dtype=float)
 if len(kept) < 20:
  return None, None, len(kept)
 return (float(np.nanquantile(kept, level / 2)),
         float(np.nanquantile(kept, 1 - level / 2)),
         len(kept))


def released_blocks(files, construct, rule=RULE):
 """The block set the release ships for this construct, DERIVED not passed.

 Under the shipped rule the store holds exactly one block set per construct,
 which is the configuration the release distributes. Taking it as a command
 line default instead would let a wrong value be measured and reported as the
 released reading, and the three constructs do not share one set: accuracy
 ships xeus+phoneticxeus+ipa and fluency ships xeus+xlsr. More than one is
 refused rather than picked.
 """
 found = sorted(set(key.split('|')[2] for key in files
                    if key.startswith(rule + '|')
                    and key.endswith('|' + construct)))
 if len(found) != 1:
  raise SystemExit('the store holds %d block set(s) for %s under %s, %r, so '
                   'which one the release ships cannot be read off it'
                   % (len(found), construct, rule, found))
 return found[0]


def rule_holding_both(files, construct, with_blocks, without_blocks):
 """The one rule the store holds BOTH arms under, derived and not chosen.

 The released rule was run on the shipped block set only, so it cannot
 compare block sets. Exactly one rule in the store was run on all fifteen,
 and that is the only rule under which the pair exists. Deriving it means a
 rule cannot be picked for giving the larger difference.
 """
 holds = {}
 for key in files:
  parts = key.split('|')
  if len(parts) != 4 or parts[3] != construct:
   continue
  holds.setdefault(parts[0] + '|' + parts[1], set()).add(parts[2])
 both = sorted(rule for rule, sets in holds.items()
               if {with_blocks, without_blocks} <= sets)
 if len(both) != 1:
  raise SystemExit('%d rule(s) hold both %r and %r for %s, %r, so the rule '
                   'for the comparison would be a choice'
                   % (len(both), with_blocks, without_blocks, construct,
                      both))
 return both[0]


def without_exposed(blocks):
 kept = [one for one in blocks.split('+') if one not in EXPOSED]
 return '+'.join(kept) if kept else None


def self_check():
 # pearson reads its direction and refuses what cannot pair.
 assert abs(pearson([1, 2, 3, 5, 4], [1, 2, 3, 5, 4]) - 1.0) < 1e-12
 assert abs(pearson([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-12
 try:
  pearson(np.zeros((4, 2)), np.zeros(4))
  raise AssertionError('a matrix was paired against a row')
 except ValueError:
  pass
 # A draw of every speaker reproduces the point exactly, which is the
 # invariant that catches an index space mistake.
 speakers = np.array(['s%02d' % (i % 25) for i in range(200)])
 state = np.random.RandomState(1)
 # A SPEAKER LEVEL OFFSET, because clustering only widens an interval when
 # there is something shared within the cluster. With no within-speaker
 # correlation the two draws are the same width up to noise, so a case
 # without one does not test the reason for drawing by speaker.
 offset = dict((name, state.normal(0, 1.2))
               for name in sorted(set(speakers.tolist())))
 shared = np.array([offset[name] for name in speakers])
 truth = shared + state.normal(0, 0.5, 200)
 guess = truth + shared * 0.4 + state.normal(0, 0.5, 200)
 point = pearson(guess, truth)
 everything = np.arange(200)
 assert abs(pearson(guess[everything], truth[everything]) - point) < 1e-15
 # The speaker draw has to be wider than a row draw.
 by_speaker = [pearson(guess[rows], truth[rows])
               for rows in speaker_draws(speakers, 300)]
 by_row = [pearson(guess[rows], truth[rows])
           for rows in speaker_draws(np.array(['s%03d' % i
                                               for i in range(200)]), 300)]
 wide = interval(by_speaker)
 narrow = interval(by_row)
 assert (wide[1] - wide[0]) > (narrow[1] - narrow[0]), (wide, narrow)
 assert wide[0] <= point <= wide[1]
 # A PAIRED difference of an arm against itself is exactly zero, and a better
 # arm is positive with an interval that excludes zero.
 same = [pearson(guess[rows], truth[rows]) - pearson(guess[rows], truth[rows])
         for rows in speaker_draws(speakers, 100)]
 assert set(same) == {0.0}, 'a paired difference against itself is not zero'
 # A SMALL consistent improvement, not a large one. The point of pairing is
 # the case where the two marginal intervals overlap heavily and the paired
 # difference still excludes zero, which is exactly the exposure comparison
 # this program reports. An arm made much better fails the overlap assertion
 # below and would prove nothing about pairing.
 better = guess + 0.15 * (truth - guess)
 drawn = [pearson(better[rows], truth[rows]) - pearson(guess[rows],
                                                       truth[rows])
          for rows in speaker_draws(speakers, 400)]
 low, high, used = interval(drawn)
 assert used == 400 and low > 0, (low, high)
 # And the paired interval must be NARROWER than the gap between the two
 # marginal intervals would suggest, which is why the paired one is the test.
 one = interval([pearson(better[rows], truth[rows])
                 for rows in speaker_draws(speakers, 400)])
 two = interval([pearson(guess[rows], truth[rows])
                 for rows in speaker_draws(speakers, 400)])
 assert one[0] < two[1], ('the marginal intervals do not even overlap here, '
                          'so this case does not show why pairing matters')
 assert (high - low) < (one[1] - one[0]) + (two[1] - two[0])
 # Removing the exposed blocks leaves the rest, in order, and refuses to
 # return an empty set as though it were a block set.
 assert without_exposed('xeus+phoneticxeus+ipa') == 'xeus'
 assert without_exposed('xeus+xlsr+phoneticxeus+ipa') == 'xeus+xlsr'
 assert without_exposed('phoneticxeus+ipa') is None
 assert without_exposed('xeus+xlsr') == 'xeus+xlsr'
 # And the block set is derived from the keys, refusing a construct the store
 # holds two sets for, which is how a wrong released set would be reported.
 files = ['S1|spearman|xeus+phoneticxeus+ipa|accuracy',
          'S1|spearman|xeus+xlsr|fluency', 'S3|x|y|fluency']
 assert released_blocks(files, 'accuracy') == 'xeus+phoneticxeus+ipa'
 assert released_blocks(files, 'fluency') == 'xeus+xlsr'
 try:
  released_blocks(files + ['S1|spearman|xlsr|fluency'], 'fluency')
  raise AssertionError('two block sets for one construct were not refused')
 except SystemExit:
  pass
 try:
  released_blocks(files, 'prosody')
  raise AssertionError('a construct with no stored set was not refused')
 except SystemExit:
  pass
 # The comparison rule is derived, and a second rule holding both arms is
 # refused rather than picked, because picking would let the rule be chosen
 # for the answer it gives.
 pair = ['S3|dev|xeus|accuracy', 'S3|dev|xeus+phoneticxeus+ipa|accuracy',
         'S1|spearman|xeus+phoneticxeus+ipa|accuracy']
 assert rule_holding_both(pair, 'accuracy', 'xeus+phoneticxeus+ipa',
                          'xeus') == 'S3|dev'
 try:
  rule_holding_both(pair + ['S9|q|xeus|accuracy',
                            'S9|q|xeus+phoneticxeus+ipa|accuracy'],
                    'accuracy', 'xeus+phoneticxeus+ipa', 'xeus')
  raise AssertionError('two rules holding both arms were not refused')
 except SystemExit:
  pass
 try:
  rule_holding_both(pair, 'fluency', 'xeus+phoneticxeus+ipa', 'xeus')
  raise AssertionError('a construct with neither arm was not refused')
 except SystemExit:
  pass
 print('self-check ok: pearson reads its direction and refuses a matrix '
       'against a row, a draw of every speaker reproduces the point exactly, '
       'the speaker draw is wider than a row draw and contains its point, a '
       'paired difference of an arm against itself is exactly zero while a '
       'better arm excludes zero, the paired interval is narrower than the '
       'two marginal ones together on a case where they overlap, and '
       'removing the exposed blocks returns None rather than an empty set')


def main():
 parser = argparse.ArgumentParser()
 parser.add_argument('--self-check', action='store_true')
 parsed = parser.parse_args()
 self_check()
 if parsed.self_check:
  return 0

 store = np.load(os.path.join(HERE, 'predictions.npz'), allow_pickle=True)
 speakers = np.asarray([str(one) for one in store['speakers']])
 targets = np.asarray(store['targets'], float)
 order = list(CONSTRUCTS)
 draws = list(speaker_draws(speakers))

 shipped = dict((construct, released_blocks(store.files, construct))
                for construct in order)
 out = {
  'schema_version': 'x4-prefixed-reading-v1',
  'what': ('the released heads as distributed, with intervals, and an '
           'exposure comparison on a pair fixed in advance'),
  'why': ('the pair is fixed by what the release ships, not by the size of '
          'the difference'),
  'rule': RULE,
  'released_blocks': shipped,
  'exposed_blocks': list(EXPOSED),
  'metric': 'pearson on T-all',
  'bootstrap_unit': 'speaker', 'resamples': DRAWS, 'seed': SEED,
  'rows': int(len(speakers)),
  'speakers': len(set(speakers.tolist())),
  'block_sets_in_the_store': len(set(
      key.split('|')[2] for key in store.files if '|' in key)),
  'released': {},
  'exposure': {},
 }
 for index, construct in enumerate(order):
  blocks = shipped[construct]
  key = '%s|%s|%s' % (RULE, blocks, construct)
  if key not in store.files:
   raise SystemExit('the store holds no %r' % key)
  guess = np.asarray(store[key], float)
  truth = targets[:, index]
  point = pearson(guess, truth)
  low, high, used = interval([pearson(guess[rows], truth[rows])
                              for rows in draws])
  out['released'][construct] = {'pearson': point, 'low': low, 'high': high,
                                'draws_usable': used, 'blocks': blocks}

  plain = without_exposed(blocks)
  if plain is None:
   out['exposure'][construct] = {
    'why': 'the released set %r is nothing but exposed blocks' % blocks}
   continue
  if plain == blocks:
   out['exposure'][construct] = {
    'blocks': blocks,
    'why': ('the released set %r holds no exposed block, so there is no '
            'exposure to remove and no comparison to make for this '
            'construct' % blocks)}
   continue
  # The released rule was run on the shipped set only, so the comparison
  # uses the one rule the store holds both arms under, derived from the keys.
  pair_rule = rule_holding_both(store.files, construct, blocks, plain)
  here_key = '%s|%s|%s' % (pair_rule, blocks, construct)
  other = '%s|%s|%s' % (pair_rule, plain, construct)
  mine = np.asarray(store[here_key], float)
  bare = np.asarray(store[other], float)
  gap = pearson(mine, truth) - pearson(bare, truth)
  drawn = []
  for rows in draws:
   here = pearson(mine[rows], truth[rows])
   there = pearson(bare[rows], truth[rows])
   if here is not None and there is not None:
    drawn.append(here - there)
  low, high, used = interval(drawn)
  if gap == 0:
   p = 1.0
  else:
   against = sum(1 for one in drawn
                 if (one <= 0 if gap > 0 else one >= 0))
   p = min(1.0, 2.0 * (against + 1) / float(used + 1))
  out['exposure'][construct] = {
   'rule': pair_rule,
   'why_this_rule': ('the only rule in the store holding both arms, derived '
                     'from the keys, because the released rule was run on '
                     'the shipped block set alone'),
   'with_exposed': blocks, 'without_exposed': plain,
   'with_pearson': pearson(mine, truth),
   'without_pearson': pearson(bare, truth),
   'difference': gap, 'low': low, 'high': high, 'p': p,
   'draws_usable': used,
   'paired': ('the same resampled rows go to both arms in every draw, so '
              'this is the difference and not two marginal intervals'),
  }

 # THE RELEASED HEADS HAVE TO AGREE WITH THE RECORD, to the four decimals the
 # card states, because the card says every figure and every interval is in
 # metrics.json. The test is on the ROUNDED values and not a tolerance,
 # because the rounded value is what a reader compares. The two paths still
 # differ by about 5e-9 in float, which the rounding absorbs and a tolerance
 # would have hidden the shape of.
 written = json.load(open(os.path.join(HERE, 'metrics.json'), encoding='utf-8'))
 by_key = dict((one['key'], one) for one in written['records'])
 out['released_match_the_record'] = {}
 for construct in order:
  found = out['released'][construct]
  key = '%s|%s|%s' % (RULE, found['blocks'], construct)
  kept = by_key.get(key)
  if kept is None:
   raise SystemExit('metrics.json holds no record under %r, so the released '
                    'head of %s cannot be checked against it'
                    % (key, construct))
  theirs = kept['coverage'][COVERAGE]
  mine = (found['pearson'], found['low'], found['high'])
  recorded = (theirs['pearson'], theirs['interval']['pearson']['low'],
              theirs['interval']['pearson']['high'])
  if ['%.4f' % one for one in mine] != ['%.4f' % one for one in recorded]:
   raise SystemExit('%s released head reads %s here and %s in metrics.json, '
                    'so the card cannot state both'
                    % (construct, ['%.4f' % one for one in mine],
                       ['%.4f' % one for one in recorded]))
  out['released_match_the_record'][construct] = {
      'record': key,
      'largest_difference_in_float': max(abs(a - b) for a, b in
                                         zip(mine, recorded)),
      'agree_to': 'four decimals, which is what the card states'}

 leaf = os.path.join(HERE, 'prefixed-reading.json')
 with open(leaf, 'w', encoding='utf-8') as handle:
  json.dump(out, handle, indent=1, sort_keys=True, default=float)
  handle.write('\n')
 print('%s, %d rows, %d speakers, %d block sets in the store'
       % (RULE, out['rows'], out['speakers'],
          out['block_sets_in_the_store']))
 for construct in order:
  found = out['released'][construct]
  print('  %-9s %-24s %.4f [%.4f, %.4f]'
        % (construct, found['blocks'], found['pearson'], found['low'],
           found['high']))
 for construct in order:
  found = out['exposure'].get(construct)
  if not found:
   continue
  if 'difference' not in found:
   print('  exposure %-9s none: %s' % (construct, found['why']))
   continue
  print('  exposure %-9s under %s: %s %.4f against %s %.4f, %+.4f '
        '[%+.4f, %+.4f] p=%.4f'
        % (construct, found['rule'], found['with_exposed'],
           found['with_pearson'],
           found['without_exposed'], found['without_pearson'],
           found['difference'], found['low'], found['high'], found['p']))
 print('written to %s' % leaf)
 return 0


if __name__ == '__main__':
 sys.exit(main())
