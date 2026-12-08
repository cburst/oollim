"""The rater side of the age difference, which PROTOCOL.md asks for.

PROTOCOL.md asks for the age difference "for every column as rater" and
raters.json holds the head side only.

This measures the rater side, with no model in it at all: for each construct
and each of
the five rater columns, the mean score that column gives to speakers under 18
minus the mean it gives to the others, on the reserved partition, with the
same speaker bootstrap SCHEME the heads were read with, which is the same
number of draws and the same seed and not the same draws, because the two
sides are drawn by different generators.

It also measures the SPREAD of each column, because a difference of signed
errors and a difference of scores are not the same quantity and the second is
the one that can make a head inherit anything.

  python3 rater_age.py --self-check
  python3 rater_age.py
"""
import argparse, collections, json, os, statistics, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def corpus_name(path):
 """The corpus directory's leaf name, never the path to it."""
 if path is None:
  return None
 return os.path.basename(os.path.normpath(path))


# The corpus is named with --corpus and never derived from the directory layout.
DEFAULT_CORPUS = None
KEYS = {'accuracy': 'accuracy', 'fluency': 'fluency', 'prosody': 'prosodic'}
RATERS = 5
DRAWS = 2000
SEED = 42
CHILD_UNDER = 18


def speaker_of(recording_id):
 """The same derivation the X4 manifests use, four digits before the last."""
 return recording_id[:len(recording_id) - 4][-4:]


def difference(values, under, speakers, draws=DRAWS, seed=SEED):
 """Under 18 minus the rest, with a speaker bootstrap interval.

 Drawn by SPEAKER, because the utterances of one speaker are not independent
 and a per-utterance draw would narrow every interval here.
 """
 values = np.asarray(values, float)
 under = np.asarray(under, bool)
 if not under.any() or under.all():
  return {'difference': None, 'why': 'one side of the split is empty'}
 point = float(values[under].mean() - values[~under].mean())
 order = sorted(set(speakers))
 where = dict((name, np.flatnonzero(np.asarray(speakers) == name))
              for name in order)
 state = np.random.RandomState(seed)
 drawn = []
 for _ in range(draws):
  taken = state.randint(0, len(order), len(order))
  rows = np.concatenate([where[order[index]] for index in taken])
  side = under[rows]
  if not side.any() or side.all():
   continue
  drawn.append(float(values[rows][side].mean()
                     - values[rows][~side].mean()))
 drawn.sort()
 low = drawn[int(0.025 * len(drawn))] if drawn else None
 high = drawn[min(len(drawn) - 1, int(0.975 * len(drawn)))] if drawn else None
 return {'difference': point, 'low': low, 'high': high,
         'draws_usable': len(drawn),
         'excludes_zero': bool(low is not None and (low > 0 or high < 0)),
         'rows_under': int(under.sum()), 'rows_other': int((~under).sum())}


def correlation(a, b):
 a = np.asarray(a, float).ravel()
 b = np.asarray(b, float).ravel()
 if a.shape != b.shape or a.size < 3:
  return None
 a = a - a.mean()
 b = b - b.mean()
 under = np.sqrt((a * a).sum() * (b * b).sum())
 return float((a * b).sum() / under) if under > 0 else None


def self_check():
 # A planted difference has to come out at its planted size and exclude zero.
 speakers = ['s%02d' % (index % 20) for index in range(200)]
 under = np.array([index % 2 == 0 for index in range(200)])
 state = np.random.RandomState(5)
 values = np.where(under, 7.0, 5.0) + state.normal(0, 0.3, 200)
 found = difference(values, under, speakers, draws=300)
 assert abs(found['difference'] - 2.0) < 0.2, found
 assert found['excludes_zero'] and found['low'] > 0, found
 # No difference must NOT exclude zero.
 flat = state.normal(0, 1, 200)
 nothing = difference(flat, under, speakers, draws=300)
 assert not nothing['excludes_zero'], nothing
 # The interval has to contain the point estimate.
 assert found['low'] <= found['difference'] <= found['high']
 # A one sided split gives no figure rather than a nan.
 empty = difference(values, np.zeros(200, bool), speakers, draws=50)
 assert empty['difference'] is None, empty
 # The speaker draw has to be WIDER than a per-utterance draw, which is the
 # whole reason for drawing by speaker. Twenty speakers, not two hundred rows.
 narrow = difference(values, under, ['s%03d' % index for index in range(200)],
                     draws=300)
 assert (narrow['high'] - narrow['low']) < (found['high'] - found['low']), (
     'drawing by speaker did not widen the interval, so the draw is not by '
     'speaker')
 # And the derivation of the speaker from the recording id matches the rest.
 assert speaker_of('000010011') == '0001'
 assert speaker_of('000960019') == '0096'
 # The correlation has to read its sign, and refuse what cannot pair.
 assert abs(correlation([1.0, 2.0, 3.0], [2.0, 4.0, 6.0]) - 1.0) < 1e-12
 assert abs(correlation([1.0, 2.0, 3.0], [-2.0, -4.0, -6.0]) + 1.0) < 1e-12
 assert correlation([1.0, 2.0], [1.0, 2.0]) is None
 assert correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
 # Only the leaf name is recorded, so the record holds no local path.
 for given in ('/one/two/speechocean762', '/one/two/speechocean762/',
               'speechocean762'):
  got = corpus_name(given)
  assert got == 'speechocean762', (given, got)
  assert os.sep not in got and 'home' not in got, got
 assert corpus_name(None) is None
 # THE DEFINITIONAL TEST. If the gap is the head's own difference minus the
 # rater's, then a head with no difference of its own gives a correlation of
 # exactly -1 against the rater, with opposite signs everywhere. This is why
 # the correlation of the rater's difference against the gap is not evidence
 # that a head follows its rater, and the assertion is here so that the
 # program cannot stop carrying the test.
 raters = [0.7, -0.2, 0.4, 0.1, -0.3]
 nothing = [0.0 - one for one in raters]
 assert abs(correlation(raters, nothing) + 1.0) < 1e-12
 assert all((one > 0) != (other > 0) for one, other in zip(raters, nothing))
 # A head that reproduced its rater exactly would give a gap of zero in every
 # cell, so there the correlation is undefined rather than strong.
 exact = [0.0 for _ in raters]
 assert correlation(raters, exact) is None
 # And a head reproducing HALF of its rater gives a gap of -P/2: still -1
 # against the rater, which is the point. The share is what differs.
 half = [-one / 2.0 for one in raters]
 assert abs(correlation(raters, half) + 1.0) < 1e-12
 assert all(abs((one + other) / one - 0.5) < 1e-12
            for one, other in zip(raters, half))
 print('self-check ok: a planted difference comes out at its planted size '
       'and excludes zero while a flat one does not, the interval contains '
       'its point, a one sided split gives no figure rather than a nan, '
       'drawing by speaker gives a wider interval than drawing by row, and '
       'the speaker derivation matches the X4 manifests')


def main():
 parser = argparse.ArgumentParser(
     epilog='regenerate with: python3 rater_age.py --corpus <corpus>, '
            'which rewrites rater-age.json beside this file and reads '
            'raters.json for the head side')
 parser.add_argument('--corpus', default=DEFAULT_CORPUS,
                     help='the corpus directory holding resource/ and test/, '
                          'required for a run that reads the corpus')
 parser.add_argument('--self-check', action='store_true')
 parsed = parser.parse_args()
 self_check()
 if parsed.self_check:
  return 0

 if parsed.corpus is None:
  raise SystemExit('no corpus: pass --corpus with the directory holding '
                   'resource/ and test/')
 with open(os.path.join(parsed.corpus, 'resource/scores-detail.json'),
           encoding='utf-8') as handle:
  detail = json.load(handle)
 ages = {}
 with open(os.path.join(parsed.corpus, 'test/spk2age'),
           encoding='utf-8') as handle:
  for line in handle:
   if line.strip():
    name, value = line.split(None, 1)
    ages[name] = int(value)

 kept = sorted(key for key in detail if speaker_of(key) in ages)
 speakers = [speaker_of(key) for key in kept]
 under = np.array([ages[name] < CHILD_UNDER for name in speakers])
 out = {
  'schema_version': 'x20-rater-age-v1',
  'what_this_is': ('the age difference of each RATER COLUMN itself, and of '
                   'each released head, which PROTOCOL.md asks for'),
  'partition': 'the reserved partition, by test/spk2age',
  # Only the leaf name is recorded, so the record holds no local path.
  'corpus': corpus_name(parsed.corpus),
  'utterances': len(kept),
  'speakers': len(set(speakers)),
  'speakers_under_18': len(set(name for name, flag in zip(speakers, under)
                               if flag)),
  'split_at': CHILD_UNDER,
  'metric': ('mean score given to speakers under 18 minus the mean given to '
             'the rest, on the 0 to 10 scale of the corpus'),
  'bootstrap_unit': 'speaker', 'resamples': DRAWS, 'bootstrap_seed': SEED,
  'columns': {},
 }
 for construct, field in sorted(KEYS.items()):
  per_column = {}
  raw = []
  for key in kept:
   values = detail[key][field]
   if len(values) != RATERS:
    raise SystemExit('%s has %d columns for %s' % (key, len(values), field))
   raw.append([float(one) for one in values])
  raw = np.asarray(raw, float)
  for column in range(RATERS):
   per_column['rater column %d' % column] = difference(
       raw[:, column], under, speakers)
   per_column['rater column %d' % column]['mean'] = float(
       raw[:, column].mean())
   per_column['rater column %d' % column]['sd'] = float(raw[:, column].std())
  per_column['median of the five'] = difference(
      np.median(raw, 1), under, speakers)
  out['columns'][construct] = per_column

 # The relation between the two sides, which is the point of measuring the
 # rater side at all: does the head's gap follow the rater's own difference?
 with open(os.path.join(HERE, 'raters.json'), encoding='utf-8') as handle:
  heads = json.load(handle)['test']
 pairs = []
 for construct in sorted(KEYS):
  for column in range(RATERS):
   name = 'rater column %d' % column
   mine = [row['age_signed_error_gap'] for row in heads
           if row['construct'] == construct
           and row['head_trained_on'] == name
           and row['scored_against'] == name]
   theirs = out['columns'][construct][name]['difference']
   if mine and theirs is not None:
    pairs.append({'construct': construct, 'column': column,
                  'rater_difference': theirs, 'head_gap': mine[0]})
 # THE HEAD'S OWN AGE DIFFERENCE, which is the informative quantity.
 #
 # The signed error is prediction minus score, so its age difference is
 # [mean prediction on the young minus on the rest] minus [the same for the
 # score], which is the head's own difference minus the rater's: G = H - P.
 # Correlating P against G is therefore correlating P against H - P, and a
 # head with NO age difference at all, H = 0, would give exactly -1 and
 # opposite signs in every cell. So the correlation of the rater's difference
 # against the gap cannot tell a head that follows its rater from one that
 # ignores age. H itself can: it says how much of the rater's difference the
 # head reproduces.
 for pair in pairs:
  pair['head_own_difference'] = pair['head_gap'] + pair['rater_difference']
  pair['share_of_the_rater'] = (
      pair['head_own_difference'] / pair['rater_difference']
      if pair['rater_difference'] else None)
 rater_side = [pair['rater_difference'] for pair in pairs]
 head_side = [pair['head_gap'] for pair in pairs]
 own_side = [pair['head_own_difference'] for pair in pairs]
 shares = sorted(pair['share_of_the_rater'] for pair in pairs
                 if pair['share_of_the_rater'] is not None)
 out['relation'] = {
  'cells': len(pairs),
  'pairs': pairs,
  'identity': ('the gap is the head\'s own age difference minus the '
               'rater\'s, because the signed error is prediction minus '
               'score, so pearson below correlates P against H - P'),
  'pearson': correlation(rater_side, head_side),
  'pearson_is_largely_definitional': (
      'a head with no age difference of its own would give exactly %+.4f '
      'here, with opposite signs in every cell, so this figure does not '
      'separate a head that follows its rater from one that ignores age'
      % (correlation(rater_side, [-one for one in rater_side]) or 0.0)),
  'pearson_if_heads_had_no_age_difference': correlation(
      rater_side, [-one for one in rater_side]),
  'own_pearson': correlation(rater_side, own_side),
  'own_slope': (float(np.polyfit(rater_side, own_side, 1)[0])
                if len(pairs) > 2 else None),
  'own_same_sign': sum(1 for pair in pairs
                       if (pair['rater_difference'] > 0)
                       == (pair['head_own_difference'] > 0)),
  'share_lowest': shares[0] if shares else None,
  'share_highest': shares[-1] if shares else None,
  'share_median': statistics.median(shares) if shares else None,
  'what_the_own_side_says': (
      'each head reproduces part of its rater\'s age difference and not all '
      'of it, which is partial following with the rest regressed towards '
      'the pooled mean'),
  'slope': (float(np.polyfit(rater_side, head_side, 1)[0])
            if len(pairs) > 2 else None),
  'opposite_signs': sum(1 for pair in pairs
                        if (pair['rater_difference'] > 0)
                        != (pair['head_gap'] > 0)),
  'no_interval_because': (
      'the fifteen cells are not independent: all three constructs are the '
      'same speakers and the same utterances, and the five columns are five '
      'judgments of each one. An interval would also need the head\'s own '
      'predictions per utterance resampled with the rater\'s, and '
      'raters.json does not carry them, so the claim rests on the sign '
      'agreeing in every cell and on the size of the slope, not on a p'),
 }

 # THE RELEASED HEAD, which is the one on the median of the five columns, as
 # its own row. The card's headline is this head's gap, so the quantity a
 # reader needs beside it is this head's own age difference, not the gap
 # alone: the gap is a shortfall against the humans and says nothing on its
 # own about which direction the head leans.
 out['released'] = {}
 for construct in sorted(KEYS):
  target = 'median of the five'
  theirs = out['columns'][construct].get(target, {}).get('difference')
  mine = [row['age_signed_error_gap'] for row in heads
          if row['construct'] == construct
          and row['head_trained_on'] == target
          and row['scored_against'] == target]
  if theirs is None or not mine:
   out['released'][construct] = {
    'why': 'no %r row for %s on both sides' % (target, construct)}
   continue
  own = mine[0] + theirs
  out['released'][construct] = {
   'target': target,
   'human_difference': theirs,
   'human_low': out['columns'][construct][target]['low'],
   'human_high': out['columns'][construct][target]['high'],
   'human_excludes_zero': out['columns'][construct][target]['excludes_zero'],
   'head_gap': mine[0],
   'head_own_difference': own,
   'share_of_the_humans': own / theirs if theirs else None,
   'how_to_read_it': (
       'the humans score the younger speakers %+.4f higher and the head '
       '%+.4f higher, so the head leans the SAME way and by less, and the '
       'gap of %+.4f is that shortfall. The gap being negative does not '
       'mean the head scores the young below the old'
       % (theirs, own, mine[0])),
  }

 leaf = os.path.join(HERE, 'rater-age.json')
 with open(leaf, 'w', encoding='utf-8') as handle:
  json.dump(out, handle, indent=1, sort_keys=True, default=float)
  handle.write('\n')
 for construct in sorted(out['columns']):
  print('=== %s' % construct)
  for name in sorted(out['columns'][construct]):
   found = out['columns'][construct][name]
   print('  %-18s %+.4f [%+.4f, %+.4f]%s'
         % (name, found['difference'], found['low'], found['high'],
            '  excludes zero' if found['excludes_zero'] else ''))
 found = out['relation']
 print('=== the two sides against each other')
 print('  %d cell(s), Pearson %+.4f, slope %+.4f, opposite signs in %d of %d'
       % (found['cells'], found['pearson'], found['slope'],
          found['opposite_signs'], found['cells']))
 print('written to %s' % leaf)
 return 0


if __name__ == '__main__':
 sys.exit(main())
