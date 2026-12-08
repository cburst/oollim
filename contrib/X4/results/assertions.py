#!/usr/bin/env python3
"""The gate assertions of X4, before any evaluation.

They fail loudly. No evaluation runs if any of them fails.
"""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np

# Relative to the repository root by default, so the file carries no personal path.
W = Path(os.environ.get("X4_WORK", "work/X4"))
EXPECTED = {'train': {'rows': 2500, 'covered': 2478, 'incomplete': 22},
            'test':  {'rows': 2500, 'covered': 2483, 'incomplete': 17}}
LAYER_PLAN = {'xeus': 19, 'xlsr': 25, 'phoneticxeus': 20}
WIDTH = 2048

failures, lines = [], []
def check(label, got, want):
    ok = got == want
    lines.append(f"{'ok  ' if ok else 'FAIL '}  {label}: {got!r}" + ('' if ok else f"  expected {want!r}"))
    if not ok:
        failures.append(label)
    return ok

for part in ('train', 'test'):
    store = W / f'{part}-features'
    m = json.loads((store / 'manifest.json').read_text())
    rows = m['rows']
    want = EXPECTED[part]
    check(f'{part}: schema', m['schema_version'], 'speech-feature-cache-v1')
    check(f'{part}: rows in the manifest', len(rows), want['rows'])
    covered = sum(1 for r in rows if r['reference_complete'] and r['text_complete'])
    check(f'{part}: covered', covered, want['covered'])
    check(f'{part}: incomplete', len(rows) - covered, want['incomplete'])
    # text_complete false implies reference_complete false
    bad = [r['recording_id'] for r in rows if (not r['text_complete']) and r['reference_complete']]
    check(f'{part}: text_complete false with reference_complete true', len(bad), 0)
    # the order and the identity of features.npz
    with np.load(store / 'features.npz') as f:
        ids = [str(v) for v in f['recording_ids']]
        check(f'{part}: order of features.npz', ids == [r['recording_id'] for r in rows], True)
        for b, w in (('xeus', WIDTH), ('xlsr', WIDTH), ('phoneticxeus', WIDTH), ('ipa', 17)):
            check(f'{part}: shape of block {b}', tuple(f[b].shape), (want['rows'], w))
            check(f'{part}: finiteness of block {b}', bool(np.isfinite(f[b]).all()), True)
    # the layer files and the cross-layer files
    for enc, n in LAYER_PLAN.items():
        a = np.load(store / m['layer_files'][enc], mmap_mode='r')
        check(f'{part}: shape of layers_{enc}', tuple(a.shape), (want['rows'], n, WIDTH))
        c = np.load(store / m['crosslayer_files'][enc], mmap_mode='r')
        check(f'{part}: shape of crosslayer_{enc}', tuple(c.shape), (want['rows'], 2, WIDTH))
    # the logits of every row
    logits = store / 'logits'
    missing = [r['recording_id'] for r in rows
               if not (logits / (hashlib.sha256(r['recording_id'].encode()).hexdigest() + '.npz')).exists()]
    check(f'{part}: logits missing', len(missing), 0)
    check(f'{part}: files in logits', len(list(logits.iterdir())), want['rows'])
    # the targets present and on the scale
    t = np.array([r['targets'] for r in rows], float)
    check(f'{part}: shape of the targets', tuple(t.shape), (want['rows'], 3))
    check(f'{part}: targets within 0 to 10', bool((t >= 0).all() and (t <= 10).all()), True)

# the two manifests share no recording
a = {r['recording_id'] for r in json.loads((W/'train-features'/'manifest.json').read_text())['rows']}
b = {r['recording_id'] for r in json.loads((W/'test-features'/'manifest.json').read_text())['rows']}
check('no recording in both partitions', len(a & b), 0)
# nor a speaker
sa = {r['speaker_id'] for r in json.loads((W/'train-features'/'manifest.json').read_text())['rows']}
sb = {r['speaker_id'] for r in json.loads((W/'test-features'/'manifest.json').read_text())['rows']}
check('no speaker in both partitions', len(sa & sb), 0)

print('\n'.join(lines))
print(f"\n{len(lines) - len(failures)} of {len(lines)} assertions passed")
if failures:
    print('FAILED: ' + ', '.join(failures))
    sys.exit(1)
print('GATE_OPEN')
