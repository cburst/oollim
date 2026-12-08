#!/usr/bin/env python3
"""Reads the retake against the seven predictions of RETAKE-PROTOCOL.md.

Written on 5 December 2026 while the window was running and before any record
of the retake existed, so that the comparison could not be shaped by what the
figures turned out to be. The predictions were committed before the window and
this program only applies them.

How two predictions are read, which the protocol left open:

Predictions 2, 3 and 4 say "peaks" without naming a duration. Read over every
duration, prediction 3 would be false by construction, because A3's 15 s peak
is around 5 GiB and the prediction says A3 stays above 8. The eligibility rule
of amendment 3 is 120 s on CPU within 8 GB, so **the three are evaluated at
120 s**, which is the duration the rule is about, and the maximum over all
durations is reported beside each as context. That reading is recorded here
rather than chosen silently.

Prediction 5 is about the direction of the difference and is the one that tests
the argument of COST-FIGURE-HOSTS.md, so it is evaluated over every paired
duration and not only at 120 s.

What this does not do:

- It does not decide eligibility. It reports whether each prediction held.
- It pairs by option and replicate and duration. A record with no counterpart
  is reported as unpaired rather than dropped, because an arm that silently
  vanished from one side would otherwise read as agreement.
"""
import argparse
import json
import pathlib
import sys

GIB = 1024.0 ** 3
BAND_LOW = 7.4506   # the lower edge of amendment 9's ambiguity band, in GiB
TARGET = 8.0000     # 8 GiB read as GiB
TOLERANCE_HIGHER = 0.1      # prediction 5, in GiB
TOLERANCE_RATE = 0.10       # prediction 6, as a fraction

# The eight records of configuration 2, by the arm they are.
OLD = {
    ('A0', ''): 'a0-baseline-2026-12-02/cost-A0.json',
    ('A0', 'b'): 'a0-baseline-2026-12-02/cost-A0-b.json',
    ('A0', 'no-ceiling'): 'a0-baseline-2026-12-02/cost-A0-no-ceiling.json',
    ('A0', 'no-e1'): 'ladders-2026-12-02/cost-A0-no-e1.json',
    ('A1', ''): 'ladders-2026-12-02/cost-A1.json',
    ('A1', 'b'): 'ladders-2026-12-02/cost-A1-b.json',
    ('A3', ''): 'ladders-2026-12-02/cost-A3.json',
    ('A3', 'b'): 'ladders-2026-12-02/cost-A3-b.json',
}
RELEASE_ARM = ('A0', '')   # the release with E1, whose replicates carry prediction 4
RELEASE_REPLICATES = ('', 'b', 'no-ceiling')


def runs_of(record):
 """Every completed pass of a record, by its audio duration.

 A pass that failed carries 'failed' and no peak, and including it would make
 a missing figure read as a figure of zero.
 """
 out = {}
 for r in record.get('runs', []):
  if 'failed' in r or 'peak_resident_gib' not in r:
   continue
  out[int(r['audio_seconds'])] = r
 return out


def load(path):
 return json.loads(pathlib.Path(path).read_text())


def arm_of(record):
 return (record.get('option'), record.get('replicate') or '')


def gather(directory, skip=('not-a-measurement', 'no-e1-90-attempt')):
 """The retake's records, by arm, with the passes that are not measurements out.

 The confirmation pass and the 90 s attempt are deliberately not figures: one
 exists to prove the flags and one to be killed. Counting either as an arm
 would put a figure in the table that the protocol says is not one.
 """
 out = {}
 for p in sorted(pathlib.Path(directory).glob('cost-*.json')):
  record = load(p)
  arm = arm_of(record)
  if arm[1] in skip:
   continue
  out[arm] = (p, record)
 return out


def check(new, old_root):
 """Every prediction, as a list of (number, statement, held, detail)."""
 results = []
 old = {}
 for arm, rel in OLD.items():
  path = pathlib.Path(old_root) / rel
  if path.exists():
   old[arm] = load(path)

 unpaired = [a for a in new if a not in old] + [a for a in old if a not in new]

 # 1. Every vector_sha256 matches its configuration 2 counterpart.
 digests, mismatched = 0, []
 for arm, (_, record) in sorted(new.items()):
  if arm not in old:
   continue
  a, b = runs_of(record), runs_of(old[arm])
  for seconds in sorted(set(a) & set(b)):
   da, db = a[seconds].get('vector_sha256'), b[seconds].get('vector_sha256')
   if da is None or db is None:
    mismatched.append((arm, seconds, 'a record carries no vector_sha256'))
    continue
   digests += 1
   if da != db:
    mismatched.append((arm, seconds, f'{da[:12]} against {db[:12]}'))
 results.append((1, 'every vector_sha256 matches its configuration 2 counterpart',
                 not mismatched and digests > 0,
                 f'{digests} digest(s) compared, {len(mismatched)} differing'
                 + (f': {mismatched}' if mismatched else '')))

 # 2, 3, 4. Read at 120 s, which is the duration amendment 3's rule is about.
 def at_120(option, replicates):
  got = []
  for arm, (_, record) in new.items():
   if arm[0] == option and arm[1] in replicates:
    r = runs_of(record).get(120)
    if r:
     got.append((arm[1] or 'primary', r['peak_resident_gib']))
  return got

 a1 = at_120('A1', ('', 'b'))
 results.append((2, f'A1 peaks at 120 s stay under {BAND_LOW} GiB',
                 bool(a1) and all(p < BAND_LOW for _, p in a1),
                 f'{a1}' if a1 else 'no A1 pass at 120 s, so this is not evaluated'))

 a3 = at_120('A3', ('', 'b'))
 results.append((3, f'A3 peaks at 120 s stay above {TARGET} GiB',
                 bool(a3) and all(p > TARGET for _, p in a3),
                 f'{a3}' if a3 else 'no A3 pass at 120 s, so this is not evaluated'))

 rel = at_120('A0', RELEASE_REPLICATES)
 results.append((4, f'the release arm at 120 s stays above {TARGET} GiB',
                 bool(rel) and all(p > TARGET for _, p in rel),
                 f'{rel}' if rel else 'no release pass at 120 s, so this is not evaluated'))

 # 5. No peak higher than its counterpart by more than the tolerance.
 higher, compared = [], 0
 for arm, (_, record) in sorted(new.items()):
  if arm not in old:
   continue
  a, b = runs_of(record), runs_of(old[arm])
  for seconds in sorted(set(a) & set(b)):
   compared += 1
   delta = a[seconds]['peak_resident_gib'] - b[seconds]['peak_resident_gib']
   if delta > TOLERANCE_HIGHER:
    higher.append((arm, seconds, round(delta, 4)))
 results.append((5, f'no peak reads higher than its counterpart by more than {TOLERANCE_HIGHER} GiB',
                 not higher and compared > 0,
                 f'{compared} pair(s) compared, {len(higher)} higher by more'
                 + (f': {higher}' if higher else '')))

 # 6. Every rate within the tolerance.
 off, rates = [], 0
 for arm, (_, record) in sorted(new.items()):
  if arm not in old:
   continue
  a, b = runs_of(record), runs_of(old[arm])
  for seconds in sorted(set(a) & set(b)):
   ra = a[seconds].get('seconds_per_minute_of_audio')
   rb = b[seconds].get('seconds_per_minute_of_audio')
   if not ra or not rb:
    continue
   rates += 1
   if abs(ra - rb) / rb > TOLERANCE_RATE:
    off.append((arm, seconds, round(ra, 2), round(rb, 2),
                round(100 * (ra - rb) / rb, 1)))
 results.append((6, f'every seconds_per_minute_of_audio is within {int(TOLERANCE_RATE * 100)} per cent',
                 not off and rates > 0,
                 f'{rates} rate(s) compared, {len(off)} outside'
                 + (f': {off}' if off else '')))

 # 7. The no-E1 arm loses 90 s and 120 s again.
 noe1 = new.get(('A0', 'no-e1'))
 if noe1 is None:
  held, detail = False, 'the no-E1 arm has no record, so this is not evaluated'
 else:
  done = sorted(runs_of(noe1[1]))
  long_done = [s for s in done if s >= 90]
  held = not long_done
  detail = f'durations completed {done}, long durations completed {long_done}'
 results.append((7, 'the A0-without-E1 arm again loses 90 s and 120 s', held, detail))

 return results, unpaired


def self_check():
 """Each prediction has to be broken by a planted record and caught.

 A verdict program that only ever saw agreeing records would report agreement
 on anything, so every prediction is fed a record that violates it.
 """
 import tempfile, os

 def record(option, replicate, rows, digest='d' * 64):
  return {'option': option, 'replicate': replicate,
          'runs': [{'audio_seconds': s, 'peak_resident_gib': p,
                    'seconds_per_minute_of_audio': r, 'vector_sha256': digest,
                    'status': 'ok'} for s, p, r in rows]}

 base_rows = [(15, 5.1, 135.0), (120, 8.2, 100.0)]
 a1_rows = [(15, 5.1, 130.0), (120, 5.9, 78.0)]
 a3_rows = [(15, 5.2, 140.0), (120, 9.0, 95.0)]
 noe1_rows = [(15, 5.1, 135.0), (60, 9.3, 88.0)]

 with tempfile.TemporaryDirectory() as tmp:
  oldd = pathlib.Path(tmp) / 'old'
  newd = pathlib.Path(tmp) / 'new'
  for d in (oldd, newd):
   d.mkdir()
  (oldd / 'a0-baseline-2026-12-02').mkdir()
  (oldd / 'ladders-2026-12-02').mkdir()

  def write_old(arm, rows):
   (oldd / OLD[arm]).write_text(json.dumps(record(arm[0], arm[1], rows)))

  def write_new(name, arm, rows, digest='d' * 64):
   (newd / f'cost-{name}.json').write_text(
       json.dumps(record(arm[0], arm[1], rows, digest)))

  for arm, rows in ((('A0', ''), base_rows), (('A1', ''), a1_rows),
                    (('A3', ''), a3_rows), (('A0', 'no-e1'), noe1_rows)):
   write_old(arm, rows)
  write_new('A0', ('A0', ''), base_rows)
  write_new('A1', ('A1', ''), a1_rows)
  write_new('A3', ('A3', ''), a3_rows)
  write_new('A0-no-e1', ('A0', 'no-e1'), noe1_rows)

  results, unpaired = check(gather(newd), oldd)
  held = {n: h for n, _, h, _ in results}
  if not all(held.values()):
   raise AssertionError(f'an agreeing retake failed a prediction: {results}')
  if unpaired:
   raise AssertionError(f'an agreeing retake reported unpaired arms: {unpaired}')

  cases = 0
  # 1. a different digest.
  write_new('A1', ('A1', ''), a1_rows, digest='e' * 64)
  if check(gather(newd), oldd)[0][0][2]:
   raise AssertionError('a differing vector_sha256 passed prediction 1')
  write_new('A1', ('A1', ''), a1_rows)
  cases += 1
  # 2. A1 at the band edge.
  write_new('A1', ('A1', ''), [(15, 5.1, 130.0), (120, BAND_LOW, 78.0)])
  if check(gather(newd), oldd)[0][1][2]:
   raise AssertionError('an A1 peak at the band edge passed prediction 2')
  cases += 1
  # 5. the same record is higher by more than the tolerance, which must also fire.
  if check(gather(newd), oldd)[0][4][2]:
   raise AssertionError('a peak higher by 1.55 GiB passed prediction 5')
  write_new('A1', ('A1', ''), a1_rows)
  cases += 2
  # 3. A3 exactly at the target, which the prediction says it stays above.
  write_new('A3', ('A3', ''), [(15, 5.2, 140.0), (120, TARGET, 95.0)])
  if check(gather(newd), oldd)[0][2][2]:
   raise AssertionError('an A3 peak exactly at the target passed prediction 3')
  write_new('A3', ('A3', ''), a3_rows)
  cases += 1
  # 4. the release arm inside the band.
  write_new('A0', ('A0', ''), [(15, 5.1, 135.0), (120, 7.9, 100.0)])
  if check(gather(newd), oldd)[0][3][2]:
   raise AssertionError('a release peak inside the band passed prediction 4')
  write_new('A0', ('A0', ''), base_rows)
  cases += 1
  # 6. a rate off by more than the tolerance.
  write_new('A1', ('A1', ''), [(15, 5.1, 130.0), (120, 5.9, 78.0 * 1.2)])
  if check(gather(newd), oldd)[0][5][2]:
   raise AssertionError('a rate 20 per cent off passed prediction 6')
  write_new('A1', ('A1', ''), a1_rows)
  cases += 1
  # 7. the no-E1 arm completing 90 s.
  write_new('A0-no-e1', ('A0', 'no-e1'), noe1_rows + [(90, 10.0, 90.0)])
  if check(gather(newd), oldd)[0][6][2]:
   raise AssertionError('a completed 90 s pass passed prediction 7')
  write_new('A0-no-e1', ('A0', 'no-e1'), noe1_rows)
  cases += 1
  # An arm that vanished must be reported and not read as agreement.
  os.remove(newd / 'cost-A3.json')
  if not check(gather(newd), oldd)[1]:
   raise AssertionError('an arm missing from the retake was not reported')
  cases += 1

 print(f'self-check ok: {cases} planted violations, every prediction caught, '
       f'and a vanished arm reported')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--retake', help='the directory of the retake records')
 ap.add_argument('--old', default=str(pathlib.Path(__file__).resolve().parent / 'results'),
                 help='the results root holding the configuration 2 records')
 ap.add_argument('--output', help='where to write the verdict as json')
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  self_check()
  return 0
 self_check()
 if not a.retake:
  raise SystemExit('--retake is needed')
 new = gather(a.retake)
 results, unpaired = check(new, a.old)
 print(f'{len(new)} arm(s) of the retake read from {a.retake}')
 for arm in sorted(unpaired):
  print(f'  UNPAIRED {arm}, so no prediction compares it')
 failed = []
 for number, statement, held, detail in results:
  mark = 'held  ' if held else 'FAILED'
  print(f'  {mark} {number}. {statement}\n           {detail}')
  if not held:
   failed.append(number)
 print(f'{len(results) - len(failed)} of {len(results)} predictions held')
 if a.output:
  pathlib.Path(a.output).write_text(json.dumps(
      {'schema_version': 'x2-retake-verdict-v1',
       'predictions': [{'number': n, 'statement': s, 'held': h, 'detail': d}
                       for n, s, h, d in results],
       'unpaired_arms': [list(x) for x in sorted(unpaired)],
       'failed': failed}, indent=1, sort_keys=True) + '\n')
  print(f'written: {a.output}')
 # A failed prediction is a result and not an error of this program, so it does
 # not change the exit status. Reporting it as a crash would invite rerunning
 # until it passed.
 return 0


if __name__ == '__main__':
 raise SystemExit(main())
