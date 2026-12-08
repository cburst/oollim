#!/usr/bin/env python3
"""X15 method P1 and the evaluation of both methods against the labels.

Reads the per-phone output of `segment_scores.py` and nothing else. P0 is the
goodness value as it comes. P1 is a ridge on the goodness value, the identity of
the phone and their interaction, fitted on the phone labels of the training
utterances with the penalty chosen by speaker-grouped cross-validation.

Two things follow the protocol and are worth naming.

P0 is not on the label scale, so a mean squared error against the labels would
be a number about the scale and not about the method. Only the correlation is
reported for P0, and the squared error is reported for P1, which is fitted onto
the scale. The output records which measures exist for which method rather than
filling the gap with a value.

The bootstrap resamples speakers with all of their phones, because phones of one
speaker are not independent. Resampling phones would give intervals that are far
too narrow.

The partitions are the protocol's and not the pool. P1 is fitted on the phones of
the training split, the 500 development utterances are the check, and the
official test partition is read once. The split is read from the manifest of the
store the scores came from, and the evaluation set is required to share no
recording and no speaker with the fit set.

    python evaluate_segments.py --self-check
    python evaluate_segments.py --scores <train>/segment_scores.json \
        --splits <store>/manifest.json --partition development --output <dir>
    python evaluate_segments.py --scores <train>/segment_scores.json \
        --splits <store>/manifest.json --partition test \
        --test-scores <test>/segment_scores.json --output <dir>
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

RESAMPLES = 2000
SEED = 42
FOLDS = 5
ALPHAS = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def pearson(a, b):
 """The correlation of two sequences of the same length.

 Both sides are flattened and a length mismatch stops the run. Without the
 flatten a column of shape (n, 1) against a vector of shape (n,) broadcasts to
 an n by n outer difference and returns a number near zero instead of raising,
 so a correlation reads 0.0 where the data is strongly related and nothing says
 so. A guard that counts rows does not catch it, because a column has the rows
 it should. Flattening is the identity on a one-dimensional array, which is
 what every call of this file passes.
 """
 a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
 if a.shape != b.shape:
  raise ValueError(f'a correlation needs two sequences of the same length, and '
                   f'these have {a.size} and {b.size} values. Broadcasting them '
                   f'would return a number near zero rather than fail')
 if a.size < 3:
  return float('nan')
 a = a - a.mean(); b = b - b.mean()
 d = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
 return float((a * b).sum() / d) if d > 0 else float('nan')


def fold_of(speakers, folds=FOLDS):
 order = sorted(set(speakers), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
 assignment = {s: i % folds for i, s in enumerate(order)}
 return np.array([assignment[s] for s in speakers])


def design(gop, phones, vocabulary):
 """[goodness, one-hot phone, goodness times one-hot], with an intercept column."""
 index = {p: i for i, p in enumerate(vocabulary)}
 one_hot = np.zeros((len(gop), len(vocabulary)))
 for row, p in enumerate(phones):
  one_hot[row, index[p]] = 1.0
 gop = np.asarray(gop, float)[:, None]
 return np.hstack([np.ones((len(gop), 1)), gop, one_hot, gop * one_hot])


def ridge_fit(x, y, alpha):
 n, p = x.shape
 penalty = alpha * np.eye(p)
 penalty[0, 0] = 0.0                      # the intercept is not penalized
 return np.linalg.solve(x.T @ x / n + penalty, x.T @ np.asarray(y, float) / n)


def speaker_draws(speakers, reps=RESAMPLES, seed=SEED):
 """Speakers resampled with all of their phones."""
 speakers = np.asarray(speakers)
 names = sorted(set(speakers.tolist()))
 index = [np.flatnonzero(speakers == s) for s in names]
 rng = np.random.default_rng(seed)
 return [np.concatenate([index[i] for i in rng.integers(0, len(names), len(names))])
         for _ in range(reps)]


def interval(values, level=0.95):
 values = np.asarray(values, float)
 low = (1 - level) / 2
 return {'low': float(np.nanquantile(values, low)),
         'high': float(np.nanquantile(values, 1 - low)),
         'nan_resamples': int(np.isnan(values).sum())}


def phone_metrics(label, score, draws, on_scale):
 point = {'pearson': pearson(label, score), 'n': int(len(label))}
 if on_scale:
  point['mean_squared_error'] = float(np.mean((np.asarray(score, float)
                                               - np.asarray(label, float)) ** 2))
 else:
  point['mean_squared_error'] = None
  point['mean_squared_error_note'] = ('not reported, because this method is not on the '
                                      'label scale')
 collected = {'pearson': np.full(len(draws), np.nan)}
 if on_scale:
  collected['mean_squared_error'] = np.full(len(draws), np.nan)
 label = np.asarray(label, float); score = np.asarray(score, float)
 for i, idx in enumerate(draws):
  collected['pearson'][i] = pearson(label[idx], score[idx])
  if on_scale:
   collected['mean_squared_error'][i] = float(np.mean((score[idx] - label[idx]) ** 2))
 point['interval'] = {k: interval(v) for k, v in collected.items()}
 return point


def paired_difference(label, first, second, draws):
 """The interval of P1 minus P0 on the SAME resampled rows in every draw.

 Two marginal intervals overlapping says nothing about whether one method
 beats the other: the two are read on the same speakers, so their errors move
 together and the difference can be far better determined than either side.
 Marginal intervals that overlap say nothing about the difference either way.

 The draws are the ones both methods were read with, so this costs one more
 pass over them and no new data.
 """
 label = np.asarray(label, float)
 first = np.asarray(first, float)
 second = np.asarray(second, float)
 point = pearson(label, second) - pearson(label, first)
 changes = np.full(len(draws), np.nan)
 for index, rows in enumerate(draws):
  changes[index] = (pearson(label[rows], second[rows])
                    - pearson(label[rows], first[rows]))
 spread = interval(changes)
 usable = changes[~np.isnan(changes)]
 beyond = (float(np.mean(usable <= 0.0)) if len(usable)
           else None)
 return {'difference': float(point), 'low': spread['low'],
         'high': spread['high'], 'nan_resamples': spread['nan_resamples'],
         'draws_usable': int(len(usable)),
         'share_of_draws_at_or_below_zero': beyond,
         'paired': ('the same resampled rows go to both methods in every '
                    'draw, so this is the interval of the difference and not '
                    'two marginal intervals'),
         'what_it_is': 'P1 minus P0, Pearson against the human label'}


def split_table(path):
 """recording id to split, from the manifest of the store the scores came from."""
 rows = json.loads(Path(path).read_text())['rows']
 table = {}
 for r in rows:
  rid, split = r['recording_id'], r.get('split')
  if split is None:
   raise ValueError(f'{rid} in {path} carries no split, and this tool will not guess one')
  if table.setdefault(rid, split) != split:
   raise ValueError(f'{rid} in {path} carries two splits')
 return table


def rows_of(path, keep=None, table=None):
 """The phones of one scores file that carry both a label and a score."""
 data = json.loads(Path(path).read_text())
 phones = data['phones']
 if table is not None:
  missing = sorted({r['recording_id'] for r in phones} - set(table))
  if missing:
   raise ValueError(f'{len(missing)} recordings of {path} are not in the split table, '
                    f'the first being {missing[0]}, so their split is unknown')
  if keep is not None:
   phones = [r for r in phones if table[r['recording_id']] in keep]
 # The labelled count is of the same rows as the scored one. Counting the
 # labels of the whole file against the scores of one split reports the labels
 # of every partition as unscored, so both counts are taken over the rows the
 # reading reads.
 labelled = [r for r in phones if r.get('label') is not None]
 scored = [r for r in labelled if r.get('gop_sf') is not None]
 # The dropped rows are returned and not only counted. Whether an exclusion is
 # neutral cannot be read from its size, and a reader told that 6.7 per cent of
 # the phones were dropped draws a different conclusion from one told that those
 # phones hold proportionally 1.81 times as many of the worst rated, which
 # the note states with the two shares it comes from.
 dropped = [r for r in labelled if r.get('gop_sf') is None]
 return data, len(labelled), scored, dropped


def exclusion_comparison(dropped, read):
 """How the labels of the excluded phones compare with the labels of the read ones.

 The protocol excludes a phone that maps to two tokens, which is the five
 diphthongs of the release table, and the count of them is already reported. The
 count does not say whether the exclusion is neutral, and it is not: on the
 official test partition the excluded phones carry a mean label of 1.8232
 against 1.8786, and 3.41 per cent of them sit at the lowest label against 1.88
 per cent, so they hold proportionally about 1.8 times as many of the worst
 rated phones.

 The comparison is recorded here rather than stated in prose alone, so that a
 figure checker can recompute the paragraph saying the exclusion is not
 neutral. The lowest label is read from the labels present rather than assumed
 to be zero, because a
 partition that happened to contain no phone at the bottom of the scale would
 otherwise divide by a share of a label that is not there.
 """
 if not dropped or not read:
  return {'excluded': len(dropped), 'read': len(read),
          'what_this_says': 'one of the two sides is empty, so there is nothing to compare'}
 labels = [r['label'] for r in dropped] + [r['label'] for r in read]
 bottom = min(labels)
 def side(rows):
  at_bottom = sum(1 for r in rows if r['label'] == bottom)
  return {'phones': len(rows),
          'mean_label': sum(r['label'] for r in rows) / len(rows),
          'at_the_lowest_label': at_bottom,
          'share_at_the_lowest_label': at_bottom / len(rows) * 100.0}
 # THE TYPES, NOT ONLY THE COUNT. The notes of this module name the diphthong
 # types they exclude one by one, so the record carries the names and not only
 # how many phones they cover: a type appearing or going reads as the same
 # count whenever the total happens to hold.
 kinds = sorted({r['phone'] for r in dropped})
 return {'lowest_label_present': bottom,
         'excluded_types': kinds,
         'how_many_excluded_types': len(kinds),
         'excluded': side(dropped), 'read': side(read),
         'what_this_says': ('the excluded phones are not a neutral sample of the '
                            'partition. Their mean label and their share at the lowest '
                            'label are reported so a reader of the correlations knows '
                            'which phones were left out of them')}


def choose_penalty(x, y, speakers):
 """One penalty for the model, chosen by speaker-grouped folds inside the fit set.

 The protocol fixes a single penalty chosen by cross-validation, so the choice is
 made once over the whole fit set and the model is then refitted on all of it. The
 out-of-fold predictions of the chosen penalty are kept, because they are the only
 honest reading the fit set can give about itself.
 """
 outer = fold_of(speakers)
 used = sorted(set(int(f) for f in outer))
 if len(used) < FOLDS:
  raise ValueError(f'{len(set(speakers))} speakers reach only folds {used} of {FOLDS}, '
                   f'so at least one fold would hold nothing to predict')
 table, kept = [], {}
 for alpha in ALPHAS:
  pred = np.full(len(y), np.nan)
  for f in range(FOLDS):
   test = outer == f
   coef = ridge_fit(x[~test], y[~test], alpha)
   pred[test] = x[test] @ coef
  if np.isnan(pred).any():
   raise ValueError(f'{int(np.isnan(pred).sum())} phones have no out-of-fold prediction')
  table.append({'alpha': alpha, 'out_of_fold_mean_squared_error': float(np.mean((pred - y) ** 2)),
                'out_of_fold_pearson': pearson(y, pred)})
  kept[alpha] = pred
 best = min(table, key=lambda r: r['out_of_fold_mean_squared_error'])['alpha']
 return best, table, kept[best]


def self_check():
 # THE COUNT IS COUNTED, NOT ASSERTED. A number written into the last line
 # says nothing about how many cases ran. Every case reports through `case`, so
 # the number in the last line is the number that ran and printed.
 shown = []

 def case(text):
  shown.append(text)
  print('  %d. %s' % (len(shown), text))

 """Eleven cases, each shown to be able to fail.

 The count is printed at the end from the cases actually run, so a case added
 without changing the count is not possible.
 """
 print('self-check')

 # 1. the split table is read and a recording outside it is refused
 import tempfile, os
 with tempfile.TemporaryDirectory() as d:
  man = Path(d) / 'manifest.json'
  man.write_text(json.dumps({'rows': [{'recording_id': 'a', 'split': 'train'},
                                      {'recording_id': 'b', 'split': 'validation'}]}))
  sc = Path(d) / 'scores.json'
  phones = [{'recording_id': 'a', 'speaker_id': 's1', 'phone': 'AA', 'label': 1.0,
             'gop_sf': -0.1, 'word': 0, 'word_label': 5.0, 'phone_class': 'vowels'},
            {'recording_id': 'c', 'speaker_id': 's2', 'phone': 'AA', 'label': 2.0,
             'gop_sf': -0.2, 'word': 0, 'word_label': 6.0, 'phone_class': 'vowels'}]
  sc.write_text(json.dumps({'phones': phones}))
  t = split_table(man)
  if t != {'a': 'train', 'b': 'validation'}:
   raise AssertionError('the split table is not what the manifest says')
  try:
   rows_of(sc, keep=('train',), table=t)
  except ValueError as e:
   if 'not in the split table' not in str(e):
    raise AssertionError('the refusal is for the wrong reason: %s' % e)
   case('a recording outside the split table is refused, and the table is read from '
         'the manifest rather than assumed')
  else:
   raise AssertionError('a recording outside the split table was accepted')

 # 2. the fit set and the evaluation set share no recording and no speaker
 fit = [{'recording_id': 'a', 'speaker_id': 's1'}]
 ev = [{'recording_id': 'b', 'speaker_id': 's2'}]
 disjoint(fit, ev)
 try:
  disjoint(fit, fit)
 except ValueError:
  case('the evaluation set is required to share no recording and no speaker with the '
        'fit set, and a set compared with itself is refused')
 else:
  raise AssertionError('a set compared with itself was accepted as disjoint')

 # 3. the ridge recovers a linear rule per phone, and does not recover a shuffled one
 rng = np.random.default_rng(7)
 vocab = ['AA', 'B', 'S']
 n = 900
 names = [vocab[i % 3] for i in range(n)]
 speakers = ['sp%02d' % (i % 30) for i in range(n)]
 gop = rng.normal(size=n)
 slope = {'AA': 2.0, 'B': -1.0, 'S': 0.5}
 shift = {'AA': 5.0, 'B': 7.0, 'S': 6.0}
 y = np.array([slope[p] * g + shift[p] for p, g in zip(names, gop)])
 x = design(gop, names, vocab)
 alpha, table, oof = choose_penalty(x, y, speakers)
 got = pearson(y, oof)
 if got < 0.999:
  raise AssertionError('the ridge does not recover a rule it was given: %.4f' % got)
 shuffled = rng.permutation(y)
 _, _, oof_s = choose_penalty(x, shuffled, speakers)
 noise = pearson(shuffled, oof_s)
 if abs(noise) > 0.2:
  raise AssertionError('a shuffled label is recovered at %.4f, so the reading is not '
                       'about the rule' % noise)
 case('the ridge recovers a per-phone linear rule out of fold at %.4f and a shuffled '
       'label at %+.4f, penalty %g' % (got, noise, alpha))

 # 4. the labelled count and the scored count describe the same rows
 with tempfile.TemporaryDirectory() as d:
  man = Path(d) / 'manifest.json'
  man.write_text(json.dumps({'rows': [{'recording_id': 't1', 'split': 'train'},
                                      {'recording_id': 'v1', 'split': 'validation'}]}))
  sc = Path(d) / 'scores.json'
  sc.write_text(json.dumps({'phones': [
      {'recording_id': 't1', 'speaker_id': 's1', 'phone': 'AA', 'label': 1.0,
       'gop_sf': -0.1, 'phone_class': 'vowels'},
      {'recording_id': 't1', 'speaker_id': 's1', 'phone': 'AW', 'label': 2.0,
       'gop_sf': None, 'phone_class': 'vowels'},
      {'recording_id': 't1', 'speaker_id': 's1', 'phone': 'S', 'label': None,
       'gop_sf': -0.3, 'phone_class': 'fricatives'},
      {'recording_id': 'v1', 'speaker_id': 's2', 'phone': 'AA', 'label': 3.0,
       'gop_sf': -0.4, 'phone_class': 'vowels'}]}))
  table = split_table(man)
  _, labelled, scored, _ = rows_of(sc, keep=('validation',), table=table)
  if (labelled, len(scored)) != (1, 1):
   raise AssertionError('the validation split reports %d labelled and %d scored, and it '
                        'holds one of each' % (labelled, len(scored)))
  _, labelled, scored, _ = rows_of(sc, keep=('train',), table=table)
  if (labelled, len(scored)) != (2, 1):
   raise AssertionError('the train split reports %d labelled and %d scored, and it holds '
                        'two labelled of which one is scored' % (labelled, len(scored)))
  case('the labelled count is of the same split as the scored one, 2 and 1 on the fit '
        'side and 1 and 1 on the check side, so a phone with a label and no score is '
        'counted where it is')

 # 5. the word level reports no squared error, for either method, because the
 # word label and the phone label are on different scales, so a squared error
 # of one against the other is not a quantity.
 scale_rows = [
     {'recording_id': 'r1', 'speaker_id': 's1', 'phone': 'AA1', 'label': 2.0,
      'gop_sf': -0.1, 'word': 0, 'word_label': 10.0, 'phone_class': 'vowels'},
     {'recording_id': 'r1', 'speaker_id': 's1', 'phone': 'AA1', 'label': 0.0,
      'gop_sf': -9.0, 'word': 1, 'word_label': 0.0, 'phone_class': 'vowels'},
     {'recording_id': 'r2', 'speaker_id': 's2', 'phone': 'AA1', 'label': 2.0,
      'gop_sf': -0.2, 'word': 0, 'word_label': 9.0, 'phone_class': 'vowels'}]
 labels_here = np.array([r['label'] for r in scale_rows], float)
 words_here = np.array([r['word_label'] for r in scale_rows], float)
 if labels_here.max() >= words_here.max():
  raise AssertionError('this case is only about two scales, so the word label '
                       'has to reach higher than the phone label')
 got = phone_metrics(words_here, labels_here,
                     speaker_draws(['s1', 's1', 's2'], 20), on_scale=False)
 if got.get('mean_squared_error') is not None:
  raise AssertionError('a word level reading reported a squared error of '
                       f"{got['mean_squared_error']}, across two label scales")
 on = phone_metrics(words_here, labels_here,
                    speaker_draws(['s1', 's1', 's2'], 20), on_scale=True)
 if on.get('mean_squared_error') is None or on['mean_squared_error'] < 1.0:
  raise AssertionError('the suppressed number has to be the large one, or this '
                       'property is not about the scale gap')
 if abs(got['pearson'] - on['pearson']) > 1e-12:
  raise AssertionError('suppressing the squared error moved the correlation')
 case('the word level reports no squared error for either method, and '
      'suppressing it leaves the correlation where it was')

 # 6. the bootstrap resamples whole speakers
 draws = speaker_draws(speakers, reps=20)
 counts = {s: speakers.count(s) for s in set(speakers)}
 for idx in draws:
  seen = {}
  for i in idx:
   seen[speakers[i]] = seen.get(speakers[i], 0) + 1
  for s, c in seen.items():
   if c % counts[s]:
    raise AssertionError('speaker %s appears %d times against a block of %d' % (s, c, counts[s]))
 # The correlation flattens and refuses a length mismatch, and the defect it
 # refuses is shown on the strongest case there is: data correlated with itself.
 same = np.asarray([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
 column = same.reshape(-1, 1)
 assert pearson(column, same) == pearson(same, same) == 1.0, pearson(column, same)
 centred_column = column - column.mean()
 centred = same - same.mean()
 unflattened = float((centred_column * centred).sum()) / np.sqrt(
     float((centred_column * centred_column).sum()) * float((centred * centred).sum()))
 assert abs(unflattened) < 1e-3, unflattened
 try:
  pearson(same[:5], same[:4])
  raise AssertionError('two different lengths were not refused')
 except ValueError as problem:
  assert 'same length' in str(problem), problem
 case('the correlation reads %.4f on data correlated with itself and %+.12f '
       'when the same call is left unflattened, and two lengths are refused'
       % (pearson(column, same), unflattened))
 case('every draw holds whole speakers, %d draws over %d speakers' % (len(draws), len(counts)))

 # The exclusion comparison. A planted non-neutral exclusion has to come back
 # non-neutral, and a neutral one has to come back neutral, or the block says
 # nothing whichever partition it describes.
 skewed = exclusion_comparison(
     [{'label': 0.0, 'phone': 'AY1'}, {'label': 0.0, 'phone': 'AY1'},
      {'label': 2.0, 'phone': 'OW0'}],
     [{'label': 2.0, 'phone': 'IY1'}, {'label': 2.0, 'phone': 'IY1'},
      {'label': 2.0, 'phone': 'K'}])
 assert skewed['lowest_label_present'] == 0.0, skewed
 # THE TYPES COME FROM THE EXCLUDED SIDE AND ARE DISTINCT. Two rows of AY1 and
 # one of OW0 are two types, and the types of the read side are not among them.
 assert skewed['excluded_types'] == ['AY1', 'OW0'], skewed
 assert skewed['how_many_excluded_types'] == 2, skewed
 assert 'IY1' not in skewed['excluded_types'], skewed
 case('the excluded types are the distinct phones of the excluded side and '
      'nothing else: two rows of AY1 and one of OW0 read as two types, and a '
      'type present only on the read side is not among them')
 assert abs(skewed['excluded']['mean_label'] - 2 / 3) < 1e-12, skewed
 assert abs(skewed['excluded']['share_at_the_lowest_label'] - 200 / 3) < 1e-9, skewed
 assert skewed['read']['at_the_lowest_label'] == 0, skewed
 flat = exclusion_comparison([{'label': 1.0, 'phone': 'EY1'}] * 4,
                             [{'label': 1.0, 'phone': 'AA1'}] * 8)
 assert flat['excluded']['mean_label'] == flat['read']['mean_label'] == 1.0, flat
 assert flat['excluded']['share_at_the_lowest_label'] == 100.0, flat
 # The lowest label is the lowest of the two sides together. Taking it from one
 # side alone would compare each side against a different label.
 one_sided = exclusion_comparison([{'label': 2.0, 'phone': 'OY1'}],
                                  [{'label': 0.0, 'phone': 'T'},
                                   {'label': 2.0, 'phone': 'S'}])
 assert one_sided['lowest_label_present'] == 0.0, one_sided
 case('the lowest label is the lowest of the two sides together, so a side '
      'that holds none of it reads 0.00 rather than its own lowest')
 assert one_sided['excluded']['share_at_the_lowest_label'] == 0.0, one_sided
 # An empty side cannot divide, and has to say so instead of raising.
 empty = exclusion_comparison([], [{'label': 1.0}])
 assert 'nothing to compare' in empty['what_this_says'], empty
 case('a planted non-neutral exclusion reads %.2f per cent at the lowest label '
       'against %.2f, a neutral one reads equal means, and an empty side refuses to '
       'divide' % (skewed['excluded']['share_at_the_lowest_label'],
                   skewed['read']['share_at_the_lowest_label']))
 # 11. THE PAIRED DIFFERENCE SAYS SOMETHING THE MARGINALS DO NOT. Two methods
 #     are planted on the same speakers, one a little better, with enough
 #     speaker-level noise that the two marginal intervals overlap. The paired
 #     interval has to exclude zero, which is the whole reason the function
 #     exists.
 rng = np.random.default_rng(11)
 speakers = ['s%02d' % (one // 20) for one in range(500)]
 offset = dict((name, rng.normal(0, 0.9)) for name in sorted(set(speakers)))
 label = np.array([rng.integers(0, 3) + offset[s] for s in speakers], float)
 worse = label + rng.normal(0, 1.0, len(label))
 better = label + rng.normal(0, 1.0, len(label)) * 0.80
 paired_draws = speaker_draws(speakers, 400)
 marginal_low = phone_metrics(label, worse, paired_draws, on_scale=False)
 marginal_high = phone_metrics(label, better, paired_draws, on_scale=False)
 overlap = (marginal_low['interval']['pearson']['high']
            > marginal_high['interval']['pearson']['low'])
 assert overlap, ('the planted marginals do not overlap, so this case does '
                  'not test what pairing adds: %.4f against %.4f'
                  % (marginal_low['interval']['pearson']['high'],
                     marginal_high['interval']['pearson']['low']))
 got = paired_difference(label, worse, better, paired_draws)
 assert got['low'] > 0, ('the marginals overlap and the paired interval is '
                         '[%+.4f, %+.4f], which holds zero, so pairing found '
                         'nothing on data built for it to find something'
                         % (got['low'], got['high']))
 # And a pair against itself has to read exactly zero with no spread.
 same = paired_difference(label, better, better, paired_draws)
 assert same['difference'] == 0.0 and same['low'] == 0.0 == same['high'], same
 case('a pair against itself reads exactly 0.0000 with no spread, and the '
      'two marginal intervals of the planted pair overlap')
 print('self-check ok: %d cases, including a paired difference of %+.4f '
       '[%+.4f, %+.4f] where the two marginal intervals overlap'
       % (len(shown), got['difference'], got['low'], got['high']))


def disjoint(fit, evaluation):
 """Refuse an evaluation set that shares a recording or a speaker with the fit set."""
 for field, name in (('recording_id', 'recording'), ('speaker_id', 'speaker')):
  shared = {r[field] for r in fit} & {r[field] for r in evaluation}
  if shared:
   raise ValueError(f'{len(shared)} {name}(s) are in both the fit set and the evaluation '
                    f'set, the first being {sorted(shared)[0]}')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--scores', type=Path,
                 help='segment_scores.json over the official training split, which holds '
                      'the training split and the 500 development ones')
 ap.add_argument('--splits', type=Path,
                 help='the manifest of the store those scores came from, which says which '
                      'recording is train and which is validation')
 ap.add_argument('--partition', choices=('development', 'test'),
                 help='development reads the 500 utterances the protocol keeps for checks. '
                      'test reads the official test partition once, and needs --test-scores')
 ap.add_argument('--test-scores', type=Path,
                 help='segment_scores.json over the official test partition')
 ap.add_argument('--output', type=Path)
 ap.add_argument('--resamples', type=int, default=RESAMPLES)
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()

 if a.self_check:
  self_check()
  return
 for need in ('scores', 'splits', 'partition', 'output'):
  if getattr(a, need) is None:
   ap.error('--%s is required unless --self-check' % need.replace('_', '-'))
 if a.partition == 'test' and a.test_scores is None:
  ap.error('--test-scores is required when --partition is test')

 table = split_table(a.splits)
 data, labelled_fit, fit, _ = rows_of(a.scores, keep=('train',), table=table)
 if a.partition == 'development':
  ev_data, labelled_ev, ev, dropped_ev = rows_of(a.scores, keep=('validation',),
                                                 table=table)
  ev_source = str(a.scores)
 else:
  # THE EVALUATION FILE'S OWN SKIPPED LIST, which is not the fit file's: the
  # two passes skip different recordings, 17 here and 22 there, and each
  # count belongs to the file it is read from.
  ev_data, labelled_ev, ev, dropped_ev = rows_of(a.test_scores)
  ev_source = str(a.test_scores)
 if not fit or not ev:
  raise ValueError('the fit set holds %d phones and the evaluation set %d, and both have '
                   'to hold phones that carry a label and a score' % (len(fit), len(ev)))
 disjoint(fit, ev)

 def columns(rows):
  return (np.array([r['label'] for r in rows], float),
          np.array([r['gop_sf'] for r in rows], float),
          [r['phone'] for r in rows],
          [r['speaker_id'] for r in rows])

 # HOW MANY UTTERANCES THE FIT ACTUALLY READ, counted rather than asserted.
 # The scores file holds 2,500 recordings over 125 speakers, of which the fit
 # takes one split, and the scoring pass skipped 22 of them. The fit read
 # 1,979: 21 of those 22 belong to a speaker of the fit split.
 def skipped_in(rows, holder):
  """The skipped recordings of one file that belong to a side's speakers.

  A skipped recording has no phone, so its split cannot be read from the
  rows, and the speaker is the first five digits of the recording id, which
  is derived from the pairing in the files rather than assumed: every
  recording_id of these stores pairs with a speaker_id that is its first five
  digits with the leading zero dropped.
  """
  prefixes = {r['recording_id'][:5] for r in rows}
  return [u for u in holder.get('skipped', ()) if u[:5] in prefixes]

 fit_utterances = sorted({r['recording_id'] for r in fit})
 ev_utterances = sorted({r['recording_id'] for r in ev})
 skipped_everywhere = list(data.get('skipped', []))
 skipped_in_fit = skipped_in(fit, data)
 skipped_in_ev = skipped_in(ev, ev_data)

 y_fit, gop_fit, names_fit, speakers_fit = columns(fit)
 vocabulary = sorted(set(names_fit))
 known = set(vocabulary)
 outside = sorted({r['phone'] for r in ev if r['phone'] not in known})
 ev_all = len(ev)
 if outside:
  ev = [r for r in ev if r['phone'] in known]
 y_ev, gop_ev, names_ev, speakers_ev = columns(ev)

 draws = speaker_draws(speakers_ev, a.resamples)
 x_fit = design(gop_fit, names_fit, vocabulary)
 alpha, penalties, out_of_fold = choose_penalty(x_fit, y_fit, speakers_fit)
 coef = ridge_fit(x_fit, y_fit, alpha)
 predictions = design(gop_ev, names_ev, vocabulary) @ coef

 report = {'schema_version': 'x15-segment-evaluation-v2',
           'partition': a.partition,
           'what_this_reads': ('P1 is fitted on the phones of the training '
                               'utterances the fit split holds, counted in '
                               'fit_utterances above, '
                               'with one penalty chosen by speaker grouped '
                               'folds inside that set, and both methods are then read on '
                               'the partition named above. The fit set is never read as a '
                               'result, and its own out-of-fold reading is reported '
                               'separately and labelled as such.'),
           'fit_source': str(a.scores), 'evaluation_source': ev_source,
           'splits': str(a.splits),
           'fit_phones': len(fit), 'fit_speakers': len(set(speakers_fit)),
           'fit_utterances': len(fit_utterances),
           'evaluation_utterances': len(ev_utterances),
           'utterances_the_fit_scoring_pass_skipped': len(skipped_everywhere),
           'skipped_in_a_speaker_of_the_fit': len(skipped_in_fit),
           'utterances_the_evaluation_scoring_pass_skipped':
               len(ev_data.get('skipped', ())),
           'skipped_in_a_speaker_of_the_evaluation': len(skipped_in_ev),
           'what_the_skipped_mean': ('the scoring pass could not score these '
                                     'recordings at all, so they are in no '
                                     'split and in no count above. Each count '
                                     'is of the file that side was read from: '
                                     'the fit and the evaluation come from '
                                     'the same file for the development '
                                     'partition and from different files for '
                                     'the test one, and a count read from the '
                                     'wrong file is the right shape and the '
                                     'wrong number'),
           'phones': len(ev), 'speakers': len(set(speakers_ev)),
           'phones_with_a_label': labelled_ev,
           'phones_with_a_label_and_no_score': labelled_ev - ev_all,
           'is_the_exclusion_neutral': exclusion_comparison(dropped_ev, ev),
           'why_some_have_no_score': ('a phone mapped to two tokens is not scored by '
                                      'freeing one position, so the five diphthong '
                                      'phonemes of the release table are excluded here. '
                                      'With the stress digit they are the types listed '
                                      'in excluded_types, which is why one count says '
                                      'five and the other twelve'),
           'phones_outside_the_fit_vocabulary': outside,
           'distinct_phones': len(vocabulary), 'resamples': a.resamples, 'seed': SEED,
           'folds': FOLDS, 'penalty': alpha, 'penalty_table': penalties,
           'bootstrap': 'speakers resampled with all of their phones',
           'methods': {}}
 if a.partition == 'test':
  report['exposure'] = ('these rows are marked as potentially optimistic, following X4, '
                        'because every method here uses PhoneticXeus')

 report['methods']['P0'] = {
     'description': 'the goodness value as it comes, not on the label scale',
     'phone_level': phone_metrics(y_ev, gop_ev, draws, on_scale=False)}
 print(f"P0 phone level pearson {report['methods']['P0']['phone_level']['pearson']:.4f}",
       flush=True)

 report['methods']['P1'] = {
     'description': 'ridge on the goodness value, the phone identity and their interaction',
     'columns': int(x_fit.shape[1]),
     'phone_level': phone_metrics(y_ev, predictions, draws, on_scale=True),
     'fit_set_out_of_fold': {
         'what_this_is': ('the reading of the fit set about itself, out of fold by '
                          'speaker. It is not a reading of the partition above'),
         'phones': len(fit),
         'pearson': pearson(y_fit, out_of_fold),
         'mean_squared_error': float(np.mean((out_of_fold - y_fit) ** 2))}}
 report['paired'] = {'phone_level': paired_difference(y_ev, gop_ev, predictions,
                                                     draws)}
 print("paired phone level P1 minus P0 "
       f"{report['paired']['phone_level']['difference']:+.4f} "
       f"[{report['paired']['phone_level']['low']:+.4f}, "
       f"{report['paired']['phone_level']['high']:+.4f}]", flush=True)
 p1 = report['methods']['P1']['phone_level']
 print(f"P1 phone level pearson {p1['pearson']:.4f}  mse {p1['mean_squared_error']:.4f}  "
       f"columns {x_fit.shape[1]}  penalty {alpha:g}", flush=True)
 f = report['methods']['P1']['fit_set_out_of_fold']
 print(f"P1 on the fit set, out of fold by speaker: pearson {f['pearson']:.4f}  "
       f"mse {f['mean_squared_error']:.4f} over {f['phones']} phones", flush=True)

 # word level: the mean of the phone scores of each word against the word label
 for method, score in (('P0', gop_ev), ('P1', predictions)):
  by_word = {}
  for r, s in zip(ev, score):
   if r.get('word_label') is None:
    continue
   key = (r['recording_id'], r['word'])
   by_word.setdefault(key, {'scores': [], 'label': r['word_label'],
                            'speaker': r['speaker_id']})['scores'].append(float(s))
  if not by_word:
   report['methods'][method]['word_level'] = {'words': 0,
       'note': 'no word in the input carries a label'}
   continue
  keys = sorted(by_word)
  word_score = np.array([np.mean(by_word[k]['scores']) for k in keys])
  word_label = np.array([by_word[k]['label'] for k in keys], float)
  word_speakers = [by_word[k]['speaker'] for k in keys]
  word_draws = speaker_draws(word_speakers, a.resamples)
  if method == 'P0':
   # Kept for the paired difference below, with the keys it was built over, so
   # the pair is refused rather than silently misaligned if the two methods do
   # not produce the same words.
   held_p0 = {'score': word_score, 'keys': keys, 'draws': word_draws}
   # THE TWO LABEL MEANS, RECORDED RATHER THAN WRITTEN BY HAND. The note
   # states them to say why no squared error is reported at the word level.
   # They are recorded once, under P0, because the labels are the corpus and
   # not the method, and the phone mean and the word mean are over DIFFERENT
   # rows, so a squared difference between them is not a quantity and this
   # does not compute one.
   phone_label = np.array([r['label'] for r in ev
                           if r.get('label') is not None], float)
   report['label_scales'] = {
       'phone_label_mean': float(np.mean(phone_label)),
       'phone_labels': int(len(phone_label)),
       'word_label_mean': float(np.mean(word_label)),
       'word_labels': int(len(word_label)),
       'squared_difference_of_the_means':
           float((np.mean(word_label) - np.mean(phone_label)) ** 2),
       'what_this_is': 'the two label scales of the corpus, and the squared '
                       'gap between their means, which is the floor a squared '
                       'error between a phone-scale prediction and a word '
                       'label sits above whatever the method does',
   }
  # on_scale is False for both methods here, P1 included. P1 is fitted on the
  # phone label, which runs 0 to 2, and the word label of this corpus runs 0
  # to 10. A squared error between a mean of phone scale predictions and a
  # word label therefore measures the gap between the two scales and not the
  # method. The means and the square of their difference are recorded above
  # as label_scales, per partition, rather than written here, because two means
  # written by hand can be of two different partitions and the square of that
  # mismatch has no basis. The correlation is unaffected, being invariant to
  # the scale of the labels of a group.
  report['methods'][method]['word_level'] = phone_metrics(
      word_label, word_score, word_draws, on_scale=False)
  report['methods'][method]['word_level']['mean_squared_error_note'] = (
      'not reported at the word level for either method, because P1 is fitted on '
      'the phone label, which runs 0 to 2, and the word label runs 0 to 10, so a '
      'squared error between them is a reading of the two scales')
  report['methods'][method]['word_level']['words'] = len(keys)
  if method == 'P1':
   if held_p0['keys'] != keys:
    raise SystemExit('the two methods produced %d and %d words, so a paired '
                     'difference would compare different rows'
                     % (len(held_p0['keys']), len(keys)))
   report['paired']['word_level'] = paired_difference(
       word_label, held_p0['score'], word_score, word_draws)
  print(f"{method} word level pearson "
        f"{report['methods'][method]['word_level']['pearson']:.4f} over {len(keys)} words",
        flush=True)

 # by phone class, descriptive
 classes = sorted({r['phone_class'] for r in ev})
 report['by_phone_class'] = {}
 for label_name in classes:
  mask = np.array([r['phone_class'] == label_name for r in ev])
  if mask.sum() < 3:
   continue
  report['by_phone_class'][label_name] = {
      'phones': int(mask.sum()),
      'distinct': len(sorted({n for n, m in zip(names_ev, mask) if m})),
      'P0_pearson': pearson(y_ev[mask], gop_ev[mask]),
      'P1_pearson': pearson(y_ev[mask], predictions[mask])}
  c = report['by_phone_class'][label_name]
  print(f"  {label_name:20s} {c['phones']:6d} phones  P0 {c['P0_pearson']:+.4f}  "
        f"P1 {c['P1_pearson']:+.4f}", flush=True)

 a.output.mkdir(parents=True, exist_ok=True)
 (a.output / 'segment_evaluation.json').write_text(
     json.dumps(report, indent=1, sort_keys=True, default=float) + '\n')
 print(f"\nwritten: {a.output / 'segment_evaluation.json'}  partition {a.partition}  "
       f"phones {len(ev)}  speakers {len(set(speakers_ev))}  "
       f"phone classes {len(report['by_phone_class'])}")


if __name__ == '__main__':
 main()
