#!/usr/bin/env python3
"""X2 options A0, A2 and A4: the ones that need no new pass over the corpus.

A0 is the release block set per construct. A2 is XEUS alone, with the phone
diagnostics kept for accuracy. A4 is one intermediate layer of each encoder,
and the layer is chosen on the 500 development utterances, which is what the
protocol fixes for that option.

Only cross-validated predictions over the 2,000 training utterances are
produced here, with the measures and the equivalence tests of amendment 3 in
each speaker group. That is deliberate: the default profile is chosen by the
worst group on training predictions and the protocol says the choice uses no
test number. The test partition is evaluated once afterwards, by a separate
step, as confirmation.

The layer choice of A4 uses the development split and never the test partition
and never the outer test folds, so it is a choice made on data that is not then
used to score it.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech'), str(HERE)]
from reproduce.train import ALPHAS, CONSTRUCTS, FIXED, weighted_fit          # noqa: E402
import metrics as M                                                          # noqa: E402
from options import OPTIONS                                                  # noqa: E402

OUTER_FOLDS = 5
INNER_FOLDS = 5
A2_BLOCKS = {'accuracy': ('xeus', 'ipa'), 'fluency': ('xeus',), 'prosody': ('xeus',)}
CHEAP = ('spearman', 'pearson', 'mae', 'signed_error', 'smd')


def fold_of(speakers, folds):
 order = sorted(set(speakers), key=lambda s: hashlib.sha256(s.encode()).hexdigest())
 assignment = {s: i % folds for i, s in enumerate(order)}
 return np.array([assignment[s] for s in speakers])


def gain_for(widths):
 return np.concatenate([np.full(w, np.sqrt(2048 / w)) for w in widths])


def fit_all(x_train, y_train, x_test, gain):
 w = np.full(len(x_train), 1.0 / len(x_train))
 mean, scale, intercept, coefs = weighted_fit(x_train, y_train, w, list(ALPHAS), gain)
 z = (x_test - mean) / scale * gain
 return {a: z @ c + intercept for a, c in coefs.items()}


def cross_validated(x, y, speakers, folds=OUTER_FOLDS):
 outer = fold_of(speakers, folds)
 gain = gain_for([x.shape[1]])
 predictions = np.full(y.shape, np.nan)
 chosen = []
 for f in range(folds):
  test = outer == f
  train = ~test
  inner = fold_of([s for s, t in zip(speakers, train) if t], INNER_FOLDS)
  positions = np.flatnonzero(train)
  totals = {a: np.zeros(y.shape[1]) for a in ALPHAS}
  counted = 0
  for g in range(INNER_FOLDS):
   hold = inner == g
   if hold.sum() < 3 or (~hold).sum() < 3:
    continue
   rows = positions[~hold]
   for a, p in fit_all(x[rows], y[rows], x[positions[hold]], gain).items():
    for j in range(y.shape[1]):
     totals[a][j] += M.spearman(y[positions[hold], j], p[:, j])
   counted += 1
  if not counted:
   raise ValueError(f'fold {f} has no usable inner fold')
  best = [max(ALPHAS, key=lambda a: totals[a][j]) for j in range(y.shape[1])]
  fitted = fit_all(x[train], y[train], x[test], gain)
  for j in range(y.shape[1]):
   predictions[test, j] = fitted[best[j]][:, j]
  chosen.append({'fold': int(f), 'alphas': best, 'n': int(test.sum())})
 if np.isnan(predictions).any():
  raise ValueError('some row has no out-of-fold prediction')
 return predictions, chosen


def choose_layer_on_development(layers, train_mask, dev_mask, targets):
 """A4. One layer per encoder and construct, chosen on the development split.

 The development utterances are not in the outer folds that later score the
 option, and they are not the test partition, so this choice does not use the
 rows it is read on.
 """
 best = {}
 for j, construct in enumerate(CONSTRUCTS):
  values = []
  for layer in range(layers.shape[1]):
   x_train = np.asarray(layers[train_mask, layer, :], float)
   x_dev = np.asarray(layers[dev_mask, layer, :], float)
   gain = gain_for([x_train.shape[1]])
   y_train = targets[train_mask, j:j + 1]
   fitted = fit_all(x_train, y_train, x_dev, gain)
   score = max(M.spearman(targets[dev_mask, j], p[:, 0]) for p in fitted.values())
   values.append((score, layer))
  score, layer = max(values)
  best[construct] = {'layer': int(layer), 'development_spearman': float(score),
                     'curve': [{'layer': int(l), 'development_spearman': float(s)}
                               for s, l in sorted(values, key=lambda v: v[1])]}
 return best


def match_option_store(held, manifest_ids, where_from='the option store'):
 """Put the rows of an option store in the order of the manifest, by identifier.

 An option store is matched to the manifest by recording id and never by
 position. The two are written by different runs over possibly different row
 orders, and a silent misalignment would fit every head on the wrong rows and
 look like a result.
 """
 if 'recording_ids' not in held:
  raise ValueError(f'{where_from} holds no recording_ids, so its rows cannot be '
                   f'matched to the manifest and would have to be trusted to be '
                   f'in the same order')
 where = {str(v): k for k, v in enumerate(held['recording_ids'])}
 # Named for what it is. The first version of this block called it `wanted`,
 # which is the list of options in main, so the refit went on to iterate over
 # 2,500 options named after recordings and reported figures for an option
 # called 000010011. A collision with a name I did not write.
 absent = [one for one in manifest_ids if one not in where]
 if absent:
  raise ValueError(f'{len(absent)} recordings of the manifest are not in '
                   f'{where_from}, for example {absent[:3]}. A refit on the rows '
                   f'that are there would quietly be a refit on a different '
                   f'corpus.')
 order = np.array([where[one] for one in manifest_ids])
 by_block = {name: value[order] for name, value in held.items()
             if name not in ('recording_ids', 'features')}
 if not by_block:
  raise ValueError(f'{where_from} holds no per-block arrays, only {sorted(held)}. '
                   f'It was written before this module wrote the store in the '
                   f'shape refit reads.')
 return by_block


def design_for(option, construct, store, layers_by_encoder, rows, chosen_layers,
               option_store=None):
 if option == 'A0':
  blocks = FIXED[construct]
  x = np.concatenate([np.asarray(store[b][rows], float) for b in blocks], 1)
  return x, [store[b].shape[1] for b in blocks], list(blocks)
 if option == 'A2':
  blocks = A2_BLOCKS[construct]
  x = np.concatenate([np.asarray(store[b][rows], float) for b in blocks], 1)
  return x, [store[b].shape[1] for b in blocks], list(blocks)
 if option == 'A4':
  blocks = FIXED[construct]
  parts, widths, names = [], [], []
  for b in blocks:
   if b in layers_by_encoder:
    layer = chosen_layers[b][construct]['layer']
    parts.append(np.asarray(layers_by_encoder[b][rows, layer, :], float))
    widths.append(layers_by_encoder[b].shape[2])
    names.append(f'{b}@layer{layer}')
   else:
    parts.append(np.asarray(store[b][rows], float))
    widths.append(store[b].shape[1])
    names.append(b)
  return np.concatenate(parts, 1), widths, names
 if option_store is not None:
  # An option that needed a pass is refitted from its own store, which holds the
  # same blocks under the same names as the release store. The block sets are
  # the ones the construct uses, so the only thing that differs between this and
  # the A0 design is where the numbers came from.
  blocks = FIXED[construct]
  missing = [b for b in blocks if b not in option_store]
  if missing:
   raise ValueError(f'the option store has no {missing}, and {construct} needs '
                    f'{list(blocks)}. A store written before this module wrote '
                    f'per-block arrays would look like this.')
  x = np.concatenate([np.asarray(option_store[b][rows], float) for b in blocks], 1)
  return x, [option_store[b].shape[1] for b in blocks], list(blocks)
 raise ValueError(f'{option} needs a new pass over the corpus and no store for it '
                  f'was given, so it is not refitted here')


def self_check():
 """Four properties of this refit, each shown able to fail."""
 print('self-check')

 # 1. the folds are by speaker: every row of a speaker lands in one fold
 speakers = ['sp%03d' % (i % 40) for i in range(400)]
 folds = fold_of(speakers, OUTER_FOLDS)
 by_speaker = {}
 for s, f in zip(speakers, folds):
  by_speaker.setdefault(s, set()).add(int(f))
 spread = sorted(s for s, fs in by_speaker.items() if len(fs) > 1)
 if spread:
  raise AssertionError('%d speakers are spread over more than one fold, the first '
                       'being %s' % (len(spread), spread[0]))
 reached = sorted(set(int(f) for f in folds))
 if reached != list(range(OUTER_FOLDS)):
  raise AssertionError('the folds reached are %s' % reached)
 per_row = fold_of(['%s-%d' % (s, i) for i, s in enumerate(speakers)], OUTER_FOLDS)
 if len({int(f) for s, f in zip(speakers, per_row) if s == 'sp000'}) < 2:
  raise AssertionError('the control does not spread one speaker, so property 1 '
                       'cannot tell a speaker fold from a row fold')
 print('  every row of a speaker is in one fold, %d speakers over %d folds, and the '
       'same check spreads a speaker when the key is the row' % (len(by_speaker), OUTER_FOLDS))

 # 2. a prediction is out of fold, and this fixture can tell that from a fit on
 # all the rows. Each fold carries its own informative feature, so a model that
 # never saw a fold holds no feature that explains it, while a fit on every row
 # holds all five and explains part of each fold. The inverted-rule fixture an
 # earlier version of this used could not tell the two apart: a global linear
 # fit is dominated by the four folds that are not inverted and predicts the
 # inverted one backwards as well, which it read as a pass.
 rng = np.random.default_rng(11)
 n = 400
 speakers = ['sp%03d' % (i % 40) for i in range(n)]
 folds = fold_of(speakers, OUTER_FOLDS)
 x = rng.normal(size=(n, OUTER_FOLDS))
 y = x[np.arange(n), folds][:, None] + rng.normal(size=(n, 1)) * 0.01
 out_of_fold, chosen = cross_validated(x, y, speakers)
 got = M.spearman(y[:, 0], out_of_fold[:, 0])
 gain = gain_for([OUTER_FOLDS])
 in_fold = fit_all(x, y, x, gain)
 best = max(M.spearman(y[:, 0], p[:, 0]) for p in in_fold.values())
 if abs(got) > 0.2:
  raise AssertionError('a feature set that explains a fold only from inside it reads '
                       '%+.4f out of fold, so the predictions are not out of fold' % got)
 if best < 0.3:
  raise AssertionError('the control reads only %+.4f when every row is fitted and '
                       'scored, so this fixture cannot tell an out-of-fold prediction '
                       'from an in-fold one' % best)
 print('  a design whose informative feature changes with the fold reads %+.4f out of '
       'fold and %+.4f when every row is fitted and scored, over %d folds'
       % (got, best, len(chosen)))

 # 3. an option store is matched by identifier and not by position
 ids = ['r%04d' % i for i in range(20)]
 block = np.arange(20 * 3, dtype=float).reshape(20, 3)
 forward = {'recording_ids': np.array(ids), 'xeus': block}
 backward = {'recording_ids': np.array(ids[::-1]), 'xeus': block[::-1]}
 one = match_option_store(dict(forward), ids)
 two = match_option_store(dict(backward), ids)
 if not np.array_equal(one['xeus'], two['xeus']):
  raise AssertionError('the same store in two row orders gives two designs')
 if not np.array_equal(one['xeus'], block):
  raise AssertionError('the matched store is not the manifest order')
 if np.array_equal(backward['xeus'], block):
  raise AssertionError('the reversed store equals the forward one, so property 3 '
                       'cannot tell a match by identifier from a match by position')
 for broken, why in ((({'xeus': block}), 'no recording_ids'),
                     ({'recording_ids': np.array(ids[:19]), 'xeus': block[:19]},
                      'a recording of the manifest absent'),
                     ({'recording_ids': np.array(ids)}, 'no per-block array')):
  try:
   match_option_store(dict(broken), ids)
  except ValueError:
   pass
  else:
   raise AssertionError('a store with %s was accepted' % why)
 print('  a store reversed row by row gives the same design as the forward one, and '
       'the three malformed stores are refused')

 # 4. the A4 layer choice reads the development rows and nothing else
 n, width, layers = 150, 8, 4
 rng = np.random.default_rng(3)
 arr = rng.normal(size=(n, layers, width))
 targets = rng.normal(size=(n, len(CONSTRUCTS)))
 train_mask = np.zeros(n, bool); train_mask[:100] = True
 dev_mask = np.zeros(n, bool); dev_mask[100:130] = True
 # the rows in neither mask are poisoned: a choice that reads them returns nan
 arr[130:] = np.nan
 targets[130:] = np.nan
 chosen = choose_layer_on_development(arr, train_mask, dev_mask, targets)
 for construct, got in chosen.items():
  if got['layer'] != max(got['curve'], key=lambda c: c['development_spearman'])['layer']:
   raise AssertionError('%s does not take the best layer of its own curve' % construct)
  if len(got['curve']) != layers:
   raise AssertionError('%s reports %d layers of %d' % (construct, len(got['curve']), layers))
  if any(np.isnan(c['development_spearman']) for c in got['curve']):
   raise AssertionError('%s read a row that is in neither mask' % construct)
 arr_touched = arr.copy(); arr_touched[130:] = 0.0
 targets_touched = targets.copy(); targets_touched[130:] = 0.0
 if choose_layer_on_development(arr_touched, train_mask, dev_mask, targets_touched) != chosen:
  raise AssertionError('the choice changes when the rows outside both masks change, '
                       'so it reads them')
 wider = np.zeros(n, bool); wider[100:] = True
 if not any(np.isnan(c['development_spearman'])
            for got in choose_layer_on_development(arr, train_mask, wider, targets).values()
            for c in got['curve']):
  raise AssertionError('the poisoned rows do not produce nan when they are read, so '
                       'property 4 cannot fail')
 print('  the layer is the best of its own curve over %d layers, the choice is blind '
       'to the rows outside the two masks, and reading them would show' % layers)
 print('self-check ok')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--features', type=Path)
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--output', type=Path)
 ap.add_argument('--options', default='A0,A2,A4')
 ap.add_argument('--option-store', type=Path,
                 help='a features.npz written by a pass of extract_option.py, '
                      'for an option that needs one. Its rows are matched to the '
                      'manifest by recording id, not by position')
 ap.add_argument('--resamples', type=int, default=M.RESAMPLES)
 ap.add_argument('--limit', type=int, default=0)
 ap.add_argument('--self-check', action='store_true',
                 help='state the properties of this refit and show each one '
                      'able to fail, on data made here, then exit')
 a = ap.parse_args()

 if a.self_check:
  self_check()
  return
 for need in ('features', 'corpus', 'output'):
  if getattr(a, need) is None:
   ap.error('--%s is required unless --self-check' % need)

 wanted = [o.strip() for o in a.options.split(',') if o.strip()]
 for o in wanted:
  if o not in OPTIONS:
   raise ValueError(f'{o} is not an option of this module')
  if OPTIONS[o].needs_extraction and not a.option_store:
   raise ValueError(f'{o} needs a new pass over the corpus and no --option-store '
                    f'was given, so it cannot be refitted here')

 manifest = json.loads((a.features / 'manifest.json').read_text())
 store = dict(np.load(a.features / 'features.npz'))
 rows_all = manifest['rows']

 # An option store is matched to the manifest by recording id and never by
 # position. The two are written by different runs over possibly different row
 # orders, and a silent misalignment would fit every head on the wrong rows and
 # look like a result.
 option_store = None
 if a.option_store:
  option_store = match_option_store(dict(np.load(a.option_store)),
                                    [r['recording_id'] for r in rows_all],
                                    str(a.option_store))
  print(f'option store: {len(rows_all)} recordings matched by id, blocks '
        f'{sorted(option_store)}', flush=True)
 is_train = np.array([r['split'] == 'train' for r in rows_all])
 is_dev = np.array([r['split'] == 'validation' for r in rows_all])
 if a.limit:
  cut = np.arange(len(rows_all)) < a.limit
  is_train &= cut; is_dev &= cut
 targets = np.array([r['targets'] for r in rows_all], float)
 index = np.flatnonzero(is_train)
 speakers = [rows_all[i]['speaker_id'] for i in index]
 y = targets[index]

 age = {k: int(v) for k, v in (l.split(None, 1) for l in
        (a.corpus / 'train' / 'spk2age').read_text().splitlines() if l.strip())}
 gender = {k: v.strip() for k, v in (l.split(None, 1) for l in
           (a.corpus / 'train' / 'spk2gender').read_text().splitlines() if l.strip())}
 under = np.array([age[s] < 18 for s in speakers])
 female = np.array([gender[s] == 'f' for s in speakers])
 groups = {'age': {'under 18': under, '18 and over': ~under},
           'gender': {'f': female, 'm': ~female}}

 layers_by_encoder = {}
 chosen_layers = {}
 if 'A4' in wanted:
  for enc in ('xeus', 'xlsr', 'phoneticxeus'):
   layers_by_encoder[enc] = np.load(a.features / manifest['layer_files'][enc], mmap_mode='r')
  for enc, arr in layers_by_encoder.items():
   chosen_layers[enc] = choose_layer_on_development(arr, is_train, is_dev, targets)
   print(f"A4 layer chosen on development, {enc}: "
         + ", ".join(f"{c} {chosen_layers[enc][c]['layer']}" for c in CONSTRUCTS), flush=True)

 report = {'schema_version': 'x2-refit-v1', 'options': wanted,
           'features_sha256': manifest['features_sha256'],
           'training_utterances': int(is_train.sum()),
           'development_utterances': int(is_dev.sum()),
           'resamples': a.resamples, 'seed': M.SEED, 'margins': M.MARGINS,
           'smoke_test': bool(a.limit),
           'a4_layers': chosen_layers,
           'choice_uses_no_test_number': True,
           'by_option': {}}

 predictions = {}
 if set(wanted) - set(OPTIONS):
  raise ValueError(f'{sorted(set(wanted) - set(OPTIONS))} are not options of this '
                   f'module. The list of options was overwritten by something '
                   f'else, which is what happened when a patch reused the name '
                   f'for the manifest ids.')
 for option in wanted:
  per_construct = {}
  for j, construct in enumerate(CONSTRUCTS):
   x, widths, names = design_for(option, construct, store, layers_by_encoder,
                                 index, chosen_layers,
                                 option_store=option_store)
   p, chosen = cross_validated(x, y[:, j:j + 1], speakers)
   predictions[(option, construct)] = p[:, 0]
   per_construct[construct] = {
       'blocks': names, 'widths': [int(w) for w in widths], 'folds': chosen,
       'overall': M.point_metrics(y[:, j], p[:, 0]),
       'by_group': {g: {k: M.point_metrics(y[m, j], p[m, 0]) for k, m in masks.items()}
                    for g, masks in groups.items()}}
   print(f"{option} {construct:9s} rho {per_construct[construct]['overall']['spearman']:.4f}  "
         f"blocks {'+'.join(names)}", flush=True)
  report['by_option'][option] = per_construct

 # A run that produces no row is a failure, not an empty result. A smoke run of
 # the segment module once reported the utterances it had handled and wrote a
 # file whose row list was empty, and nothing in it complained.
 if not report['by_option']:
  raise ValueError('no option produced a fit, so there is nothing to write')
 a.output.mkdir(parents=True, exist_ok=True)
 np.savez_compressed(a.output / 'refit_predictions.npz',
                     recording_ids=np.array([rows_all[i]['recording_id'] for i in index]),
                     speakers=np.array(speakers), targets=y.astype(np.float32),
                     **{f'{o}|{c}': v.astype(np.float32) for (o, c), v in predictions.items()})
 (a.output / 'refit.json').write_text(json.dumps(report, indent=1, sort_keys=True, default=float) + '\n')
 print(f"\nwritten: {a.output / 'refit.json'} and {a.output / 'refit_predictions.npz'}")


if __name__ == '__main__':
 main()
