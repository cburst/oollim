#!/usr/bin/env python3
"""X20, public part. Whose judgments the released heads learn.

Fits the released `spearman__speechocean` block set of each construct on the
2,000 training utterances, once per target, where the targets are the five
rater columns of `scores-detail.json` and their mean and median. Evaluates on
the official test partition once. Everything is descriptive, as the protocol
says.

Runs on the assembled X4 stores and the corpus labels. No extraction, no audio
and no private data. The J-AESOP part of the protocol belongs to the data owner
and is not implemented here.

That a column of `scores-detail.json` holds one rater within an utterance is an
inference, which the module card states. This script does not test it. It takes
the columns as given and reports what a head trained on each of them does.

One efficiency decision. For a construct the design matrix is the same for
every target, so the release `weighted_fit` is called once with the targets as
a matrix and solves every penalty and every target from one eigendecomposition.
That is seven targets for the price of one.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech')]
from reproduce.train import ALPHAS, CONSTRUCTS, FIXED, weighted_fit        # noqa: E402

DETAIL_KEYS = {'accuracy': 'accuracy', 'fluency': 'fluency', 'prosody': 'prosodic'}
RATERS = 5
INNER_FOLDS = 5


def pearson(a, b):
 # Both sides are ravelled and a length mismatch is refused. A call site
 # passing (n,1) against (n,) makes numpy broadcast to an (n,n) outer product
 # whose centred sum is zero, so the correlation comes back 0.0 while nothing
 # is raised. Both call sites here pass one-dimensional arrays and rankdata
 # flattens anyway, so the ravel guards a shape this file does not produce.
 a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
 if a.shape != b.shape:
  raise ValueError('correlating %d values against %d' % (len(a), len(b)))
 a = a - a.mean(); b = b - b.mean()
 d = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
 return float((a * b).sum() / d) if d > 0 else float('nan')


def spearman(a, b):
 from scipy.stats import rankdata
 return pearson(rankdata(a), rankdata(b))


RESAMPLES = 2000
SEED = 42


def speaker_draws(speakers, resamples=RESAMPLES, seed=SEED):
 """The index arrays of a speaker bootstrap, as PROTOCOL.md asks for them.

 Speakers and not utterances, because utterances of one speaker are not
 independent and a bootstrap over them would give an interval too narrow. The
 test partition has 125 speakers, so that is what bounds the precision here, not
 the 2,500 utterances.
 """
 order = sorted(set(speakers))
 where = {s: np.flatnonzero(np.asarray(speakers) == s) for s in order}
 rng = np.random.default_rng(seed)
 picked = rng.integers(0, len(order), size=(resamples, len(order)))
 return [np.concatenate([where[order[i]] for i in row]) for row in picked]


def interval(values):
 """The 95 per cent percentile interval, and nan when nothing is finite."""
 v = np.asarray([x for x in values if np.isfinite(x)], float)
 if not len(v):
  return [float('nan'), float('nan')]
 return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def fold_of(speakers, folds):
 order = sorted(set(speakers), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
 assignment = {s: i % folds for i, s in enumerate(order)}
 return np.array([assignment[s] for s in speakers])


def empty_selection(limit, flags, kind):
 """Why a --limit left nothing to fit, in the words of the store it read.

 The rows of a store are not sorted by split, so a small limit can land
 entirely before the first row of the kind asked for. Saying which index that
 row sits at turns a numpy error three calls later into one readable line.
 """
 first = np.flatnonzero(flags)
 if first.size:
  where = ('the first %s row of this store is at index %d'
           % (kind, int(first[0])))
 else:
  where = 'this store holds no %s rows at all' % kind
 return '--limit %d leaves no %s rows: %s' % (limit, kind, where)


def target_matrix(detail, recording_ids, construct):
 """Five rater columns, then their mean, then their median."""
 key = DETAIL_KEYS[construct]
 columns = []
 for rid in recording_ids:
  values = detail[rid][key]
  if len(values) != RATERS:
   raise ValueError(f'{rid} has {len(values)} columns for {key}, expected {RATERS}')
  columns.append([float(v) for v in values])
 raw = np.array(columns, float)
 return np.column_stack([raw, raw.mean(1), np.median(raw, 1)])


def target_names():
 return [f'rater column {k}' for k in range(RATERS)] + ['mean of the five', 'median of the five']


def design(store, blocks, index):
 return np.concatenate([np.asarray(store[b][index], float) for b in blocks], 1)


def block_gain(store, blocks):
 return np.concatenate([np.full(store[b].shape[1], np.sqrt(2048 / store[b].shape[1]))
                        for b in blocks])


def load_store(path):
 manifest = json.loads((path / 'manifest.json').read_text())
 if manifest['schema_version'] != 'speech-feature-cache-v1':
  raise ValueError(f"Unsupported store {manifest['schema_version']}")
 store = dict(np.load(path / 'features.npz'))
 rows = manifest['rows']
 if list(store['recording_ids']) != [r['recording_id'] for r in rows]:
  raise ValueError('features.npz and manifest.json disagree on the row order')
 return manifest, store, rows


def self_check():
 """Checks with known answers, so that each one can fail.

 A check that cannot fail is not a check, so every case here has an answer
 worked out by hand or a refusal that has to happen.
 """
 from scipy.stats import rankdata
 ok = []

 # 1. pearson against a value computed by hand. a and b below give a
 # covariance of 5 and standard deviation products of sqrt(5 * 5.25).
 a = [1.0, 2.0, 3.0, 4.0]; b = [2.0, 4.0, 5.0, 7.0]
 got = pearson(a, b)
 import math
 av = np.array(a) - 2.5; bv = np.array(b) - 4.5
 want = float((av * bv).sum() / math.sqrt((av * av).sum() * (bv * bv).sum()))
 ok.append(('pearson by hand', abs(got - want) < 1e-12, '%.12f against %.12f' % (got, want)))

 # 2. the shape refusal,
 # where (n,1) against (n,) broadcast to an outer product and read 0.0.
 refused = False
 try:
  pearson(np.zeros((4, 1)), np.zeros(3))
 except ValueError:
  refused = True
 ok.append(('pearson refuses mismatched lengths', refused, 'ValueError raised'))

 # 3. the column shape still works when both sides carry it, because ravel
 # makes (n,1) and (n,) the same vector. Without the ravel this reads 0.0.
 mixed = pearson(np.array(a).reshape(-1, 1), np.array(b))
 ok.append(('pearson ravels a column against a row', abs(mixed - want) < 1e-12,
            '%.12f' % mixed))

 # 4. ties have to be averaged, or Spearman on integer scores is wrong.
 ok.append(('rankdata averages ties', list(rankdata([1, 1, 2])) == [1.5, 1.5, 3.0],
            str(list(rankdata([1, 1, 2])))))

 # 5. the bootstrap draws whole speakers. Two speakers of two utterances each:
 # every draw must be four long and must never split a speaker, so the count of
 # even indices is always even.
 speakers = ['s1', 's1', 's2', 's2']
 draws = speaker_draws(speakers, resamples=50, seed=SEED)
 whole = all(len(d) == 4 and sorted(d) in ([0, 0, 1, 1], [0, 1, 2, 3], [2, 2, 3, 3])
             for d in draws)
 ok.append(('the bootstrap unit is the speaker', whole,
            '%d draws, all four long and none split' % len(draws)))

 # 6. the same seed gives the same draws, or two rows of one report would not
 # be comparable.
 again = speaker_draws(speakers, resamples=50, seed=SEED)
 ok.append(('the draws are deterministic',
            all(np.array_equal(x, y) for x, y in zip(draws, again)), 'seed %d' % SEED))

 # 7. a different seed gives different draws, or the seed does nothing.
 other = speaker_draws(speakers, resamples=50, seed=SEED + 1)
 ok.append(('the seed changes the draws',
            any(not np.array_equal(x, y) for x, y in zip(draws, other)), 'seed %d' % (SEED + 1)))

 # 8. the interval is the percentile pair, and it drops what is not finite
 # instead of counting it as zero, which is what the age gap needs when a draw
 # misses one of the two groups.
 v = list(range(101))
 lo, hi = interval(v)
 ok.append(('interval is the 95 per cent percentile pair', (lo, hi) == (2.5, 97.5),
            '%.1f to %.1f' % (lo, hi)))
 lo2, hi2 = interval([float('nan')] + v)
 ok.append(('interval drops what is not finite', (lo2, hi2) == (lo, hi),
            '%.1f to %.1f with a nan added' % (lo2, hi2)))
 ok.append(('interval of nothing is nan', all(np.isnan(x) for x in interval([float('nan')])),
            'nan pair'))

 # 11. the message a --limit before the first training row gives. The flags
 # below are a store whose first training row sits at index 3, so a limit of 3
 # selects nothing and the message has to say where that row is.
 flags = np.array([False, False, False, True, True])
 said = empty_selection(3, flags, 'training')
 want = ('--limit 3 leaves no training rows: the first training row of this '
         'store is at index 3')
 none = empty_selection(2, np.zeros(4, bool), 'training')
 ok.append(('the empty limit says where the first row is',
            said == want and 'no training rows at all' in none, said))

 bad = [name for name, good, _ in ok if not good]
 for name, good, detail in ok:
  print('%s %-46s %s' % ('ok  ' if good else 'FAIL', name, detail))
 if bad:
  raise SystemExit('self-check failed: %s' % ', '.join(bad))
 print('\nthe %d checks of this file pass' % len(ok))


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--train-features', type=Path)
 ap.add_argument('--test-features', type=Path,
                 help='Omit to fit and report the training part only')
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--output', type=Path)
 ap.add_argument('--limit', type=int, default=0, help='Smoke test: first N training utterances')
 ap.add_argument('--self-check', action='store_true',
                 help='run the checks of this file and exit, touching no data')
 a = ap.parse_args()
 if a.self_check:
  self_check()
  return
 # Not argparse's required=True, because that would make --self-check need the
 # three paths it does not touch.
 missing = [n for n, v in (('--train-features', a.train_features),
                           ('--corpus', a.corpus), ('--output', a.output)) if v is None]
 if missing:
  raise SystemExit('these are needed unless --self-check is given: %s' % ', '.join(missing))

 detail = json.loads((a.corpus / 'resource' / 'scores-detail.json').read_text())
 age = {k: int(v) for k, v in (l.split(None, 1) for l in
        (a.corpus / 'test' / 'spk2age').read_text().splitlines() if l.strip())}

 manifest, store, rows = load_store(a.train_features)
 train = np.array([r['split'] == 'train' for r in rows])
 index = np.flatnonzero(train if not a.limit else (train & (np.arange(len(rows)) < a.limit)))
 if index.size == 0:
  raise SystemExit(empty_selection(a.limit, train, 'training'))
 speakers = [rows[i]['speaker_id'] for i in index]
 recording_ids = [rows[i]['recording_id'] for i in index]

 report = {'schema_version': 'x20-public-raters-v1',
           'train_features_sha256': manifest['features_sha256'],
           'targets': target_names(), 'inner_folds': INNER_FOLDS,
           'column_is_one_rater': 'an inference stated in the card, not tested here',
           'training_utterances': int(len(index)), 'smoke_test': bool(a.limit),
           'fits': [], 'test': []}

 fitted = {}
 for construct in CONSTRUCTS:
  blocks = FIXED[construct]
  x = design(store, blocks, index)
  gain = block_gain(store, blocks)
  y = target_matrix(detail, recording_ids, construct)
  inner = fold_of(speakers, INNER_FOLDS)
  totals = {alpha: np.zeros(y.shape[1]) for alpha in ALPHAS}
  counted = 0
  for g in range(INNER_FOLDS):
   test = inner == g
   if test.sum() < 3 or (~test).sum() < 3:
    continue
   w = np.full((~test).sum(), 1.0 / (~test).sum())
   mean, scale, intercept, coefs = weighted_fit(x[~test], y[~test], w, list(ALPHAS), gain)
   z = (x[test] - mean) / scale * gain
   for alpha, coef in coefs.items():
    p = z @ coef + intercept
    for j in range(y.shape[1]):
     totals[alpha][j] += spearman(y[test, j], p[:, j])
   counted += 1
  chosen = [max(ALPHAS, key=lambda alpha: totals[alpha][j]) for j in range(y.shape[1])]
  w = np.full(len(x), 1.0 / len(x))
  mean, scale, intercept, coefs = weighted_fit(x, y, w, list(ALPHAS), gain)
  fitted[construct] = {'blocks': list(blocks), 'gain': gain, 'mean': mean, 'scale': scale,
                       'intercept': intercept, 'coefs': coefs, 'chosen': chosen}
  for j, name in enumerate(target_names()):
   report['fits'].append({'construct': construct, 'target': name, 'alpha': chosen[j],
                          'inner_spearman': float(totals[chosen[j]][j] / counted),
                          'blocks': list(blocks)})
  print(f"{construct:9s} penalties " + " ".join(f"{c:g}" for c in chosen), flush=True)

 if a.test_features:
  tmanifest, tstore, trows = load_store(a.test_features)
  tindex = np.arange(len(trows))
  if tindex.size == 0:
   raise SystemExit('%s holds no rows, so the reserved partition has nothing '
                    'to read' % a.test_features)
  tspeakers = [r['speaker_id'] for r in trows]
  trecordings = [r['recording_id'] for r in trows]
  under = np.array([age[s] < 18 for s in tspeakers])
  # The draws are built once and reused by every row, so every interval of this
  # file comes from the same resampling of the same speakers. Different draws per
  # row would make two rows incomparable for no gain.
  draws = speaker_draws(tspeakers)
  ranks_of = {}

  def ranked(vector, key):
   """The ranks of one vector under every draw, computed once per vector.

   Spearman has to be ranked inside each resample, not once on the whole
   sample, and the scores are small integers with many ties, so the ranks have
   to average the ties. That is rankdata and not argsort. Caching by key brings
   the number of rankdata calls down from 294,000 to 84,000, because the target
   vector is shared by the seven heads and the prediction by the seven targets.
   """
   from scipy.stats import rankdata
   if key not in ranks_of:
    ranks_of[key] = [rankdata(vector[d]) for d in draws]
   return ranks_of[key]
  report['test_features_sha256'] = tmanifest['features_sha256']
  report['test_utterances'] = int(len(trows))
  for construct in CONSTRUCTS:
   f = fitted[construct]
   x = design(tstore, f['blocks'], tindex)
   z = (x - f['mean']) / f['scale'] * f['gain']
   y = target_matrix(detail, trecordings, construct)
   for j, name in enumerate(target_names()):
    p = (z @ f['coefs'][f['chosen'][j]] + f['intercept'])[:, j]
    for k, against in enumerate(target_names()):
     error = p - y[:, k]
     ry = ranked(y[:, k], ('y', construct, k))
     rp = ranked(p, ('p', construct, name))
     row = {'construct': construct, 'head_trained_on': name, 'scored_against': against,
            'spearman': spearman(y[:, k], p), 'mae': float(np.abs(error).mean()),
            'signed_error': float(error.mean()),
            'spearman_interval': interval([pearson(u, v) for u, v in zip(ry, rp)]),
            'mae_interval': interval([np.abs(error[d]).mean() for d in draws]),
            'signed_error_interval': interval([error[d].mean() for d in draws]),
            'resamples': RESAMPLES, 'bootstrap_seed': SEED,
            'bootstrap_unit': 'speaker'}
     if k == j:
      row['age_signed_error_gap'] = float(error[under].mean() - error[~under].mean())
      # A draw can miss one of the two age groups, and a gap needs both. Those
      # draws are dropped by interval() rather than counted as zero.
      gaps = []
      for d in draws:
       u = under[d]
       if u.any() and (~u).any():
        gaps.append(error[d][u].mean() - error[d][~u].mean())
       else:
        gaps.append(float('nan'))
      row['age_signed_error_gap_interval'] = interval(gaps)
      row['age_draws_usable'] = int(sum(1 for g in gaps if np.isfinite(g)))
     report['test'].append(row)
   print(f"{construct:9s} test rows written for {len(target_names())} heads", flush=True)

 # A run that produces no row is a failure, not an empty result, so the
 # emptiness is checked here rather than left for a reader of the record.
 if not report['fits']:
  raise ValueError('no fit was produced, so there is no rater comparison')
 a.output.mkdir(parents=True, exist_ok=True)
 (a.output / 'raters.json').write_text(json.dumps(
     {k: v for k, v in report.items()}, indent=1, sort_keys=True, default=float) + '\n')
 print(f"\nwritten: {a.output / 'raters.json'}  fits {len(report['fits'])}  test rows {len(report['test'])}")


if __name__ == '__main__':
 main()
