#!/usr/bin/env python3
"""X7: the pause block P_ref rebuilt from pauses inside the aligned speech.

Amendment 4, clause 2, fixes this run. D1 calls a silence internal when it
neither begins at 0 nor ends at the end of the recording, and the count in
`results/pauses-in-speech-2026-12-07/` says that 829 of its 1,715 internal
pauses at the primary setting lie wholly in the region the D2 forced alignment
calls non-speech. This program rebuilds the block counting only a silence that
lies wholly inside the speech interval, which runs from the leading silence the
alignment reports to the duration minus its trailing silence.

A silence that straddles an edge is excluded. That is the conservative choice of
the two available and the amendment fixes it before this ran.

Nothing else changes. The same six columns, the same phonation-time definition
of the protocol, which is the total minus EVERY detected silence and not minus
the restricted pauses, and the same rates p5 and p6 from the canonical phones the
corpus gives the reference text in resource/text-phone. The output has the shape `fit_arms.py` reads, so the arms
can be refitted on it with no change to the fitter.

A recording the alignment could not reach has no speech interval, and this
refuses rather than inventing one. None of the 1,979 covered training rows or
the 499 covered development rows is such a recording, so the restriction applies
to every row of the fit, and the output records that count so a reader does not
have to take it on trust.
"""
import argparse, gzip, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pauses_in_speech import read  # noqa: E402

COLUMNS = ('p1_pauses_per_total_second', 'p2_pauses_per_phonation_second',
           'p3_mean_log_pause_duration', 'p3_no_pause_indicator',
           'p4_phonation_time_ratio', 'p5_articulation_rate',
           'p6_mean_length_of_run')


def inside(pauses, start, end):
 """The pauses that lie wholly inside the speech interval."""
 return [[low, high] for low, high in pauses if low >= start and high <= end]


def cell(pauses, silences, duration, phones):
 """The six features of one recording, from the pauses that count.

 THE PHONATION TIME IS THE PROTOCOL'S AND NOT THE RESTRICTION'S. It is the
 total minus every detected silence, leading and trailing included, which is
 what the protocol fixed and what every published figure of this module used.
 Recomputing it from the restricted pauses would change two definitions at
 once and the run would answer neither question.
 """
 import math
 pause_time = float(sum(high - low for low, high in pauses))
 silence_time = float(sum(high - low for low, high in silences))
 phonation = max(duration - silence_time, 1e-6)
 count = len(pauses)
 logs = [math.log(high - low) for low, high in pauses]
 return {
  'p1_pauses_per_total_second': count / duration,
  'p2_pauses_per_phonation_second': count / phonation,
  'p3_mean_log_pause_duration': sum(logs) / count if count else 0.0,
  'p3_no_pause_indicator': 0.0 if count else 1.0,
  'p4_phonation_time_ratio': phonation / duration,
  'p5_articulation_rate': phones / phonation,
  'p6_mean_length_of_run': phones / (count + 1),
  'pause_time_s': pause_time,
  'silence_time_s': silence_time,
  'phonation_time_s': phonation,
  'pauses': count,
 }


def restricted(intervals, d1, d2):
 """The whole block, every setting the D1 record carries."""
 edges = {r['recording_id']: (r['leading_silence_s'], r['trailing_silence_s'])
          for r in d2['rows']}
 no_align = set(d2['not_alignable'])
 settings = sorted(d1['rows'][0]['by_setting'])
 rows, dropped, kept_pauses, all_pauses = [], [], {}, {}
 for row in d1['rows']:
  one = row['recording_id']
  if one in no_align or one not in edges:
   dropped.append(one)
   continue
  lead, trail = edges[one]
  start, end = lead, row['duration_s'] - trail
  out = {'recording_id': one, 'duration_s': row['duration_s'],
         'speaker_id': row['speaker_id'],
         'reference_phones': row['reference_phones'],
         'speech_from_s': start, 'speech_to_s': end,
         'by_setting': {}}
  for setting in settings:
   found = intervals['by_recording'][one][setting]
   counted = inside(found['internal_pauses'], start, end)
   out['by_setting'][setting] = cell(counted, found['silences'],
                                     row['duration_s'],
                                     row['reference_phones'])
   kept_pauses[setting] = kept_pauses.get(setting, 0) + len(counted)
   all_pauses[setting] = (all_pauses.get(setting, 0)
                          + len(found['internal_pauses']))
  rows.append(out)
 return {
  'columns': list(COLUMNS),
  'rows': rows,
  'recordings': len(rows),
  'recordings_without_an_alignment': sorted(dropped),
  'pauses_counted': kept_pauses,
  'pauses_d1_called_internal': all_pauses,
 }


def self_check():
 """Proves the restriction and the two things it must not change."""
 bad = []
 if inside([[0.1, 0.4], [3.0, 3.4], [0.9, 1.2]], 1.0, 8.0) != [[3.0, 3.4]]:
  bad.append('the restriction kept a pause outside the speech or dropped one '
             'inside it')
 # A PAUSE THAT TOUCHES AN EDGE FROM INSIDE IS INSIDE, and one that straddles
 # is not. These two cases are the whole content of the conservative choice.
 if inside([[1.0, 2.0], [7.0, 8.0]], 1.0, 8.0) != [[1.0, 2.0], [7.0, 8.0]]:
  bad.append('a pause flush with an edge from inside was dropped')
 if inside([[0.9, 2.0]], 1.0, 8.0) != []:
  bad.append('a pause straddling the start was counted')
 # THE PHONATION TIME COMES FROM EVERY SILENCE. A block whose p4 changed when
 # only the pause set was restricted would be changing two definitions, and
 # every published figure of this module would be incomparable with it.
 silences = [[0.0, 1.0], [3.0, 3.5], [9.0, 10.0]]
 whole = cell([[3.0, 3.5]], silences, 10.0, 30)
 restricted_set = cell([], silences, 10.0, 30)
 if abs(whole['p4_phonation_time_ratio']
        - restricted_set['p4_phonation_time_ratio']) > 1e-12:
  bad.append('restricting the pauses moved the phonation time ratio, so two '
             'definitions changed at once')
 if whole['p1_pauses_per_total_second'] <= \
    restricted_set['p1_pauses_per_total_second']:
  bad.append('restricting the pauses did not lower the pause rate, so the '
             'restriction reached nothing')
 if restricted_set['p3_no_pause_indicator'] != 1.0:
  bad.append('a recording left with no pause inside the speech did not get '
             'the no-pause indicator')
 if abs(restricted_set['p3_mean_log_pause_duration']) > 0:
  bad.append('the mean log duration of an empty pause set is not zero')
 # AND p6 FALLS BACK TO THE PHONE COUNT when nothing is counted, which is the
 # same convention the published block uses.
 if abs(restricted_set['p6_mean_length_of_run'] - 30.0) > 1e-12:
  bad.append('with no pause the mean length of run is not the phone count')
 # THE WHOLE BLOCK, including a recording with no alignment, which has to be
 # refused rather than given a speech interval of the whole file.
 intervals = {'by_recording': {
  'a': {'35dB_250ms': {'internal_pauses': [[0.1, 0.4], [3.0, 3.4]],
                       'silences': [[0.0, 0.4], [3.0, 3.4]]}},
  'b': {'35dB_250ms': {'internal_pauses': [[2.0, 2.4]],
                       'silences': [[2.0, 2.4]]}},
 }}
 d1 = {'rows': [{'recording_id': 'a', 'duration_s': 10.0, 'speaker_id': '1',
                 'reference_phones': 30,
                 'by_setting': {'35dB_250ms': {}}},
                {'recording_id': 'b', 'duration_s': 10.0, 'speaker_id': '2',
                 'reference_phones': 30,
                 'by_setting': {'35dB_250ms': {}}}]}
 d2 = {'rows': [{'recording_id': 'a', 'leading_silence_s': 1.0,
                 'trailing_silence_s': 1.0},
                {'recording_id': 'b', 'leading_silence_s': 1.0,
                 'trailing_silence_s': 1.0}],
       'not_alignable': ['b']}
 got = restricted(intervals, d1, d2)
 if got['recordings'] != 1 or got['recordings_without_an_alignment'] != ['b']:
  bad.append('a recording with no alignment was not set aside: %d kept, %r '
             'set aside' % (got['recordings'],
                            got['recordings_without_an_alignment']))
 if got['pauses_counted']['35dB_250ms'] != 1 or \
    got['pauses_d1_called_internal']['35dB_250ms'] != 2:
  bad.append('the two pause counts of the output read %r and %r'
             % (got['pauses_counted'], got['pauses_d1_called_internal']))
 if list(got['columns']) != list(COLUMNS):
  bad.append('the output names columns the fitter does not expect')
 for one in bad:
  print(' - %s' % one, file=sys.stderr)
 if bad:
  return False
 print('self-check ok: a pause outside the speech leaves and one flush with '
       'an edge from inside stays, a straddling pause leaves, the phonation '
       'time is still the total minus every silence so only one definition '
       'moved, a recording left with no pause gets the no-pause indicator and '
       'the phone count as its length of run, a recording with no alignment is '
       'set aside rather than given the whole file, and the output carries '
       'both pause counts and the columns the fitter reads')
 return True


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--intervals', type=Path, help='pauses_d1_intervals.json.gz')
 ap.add_argument('--d1', type=Path, help='pauses_d1.json.gz')
 ap.add_argument('--d2', type=Path, help='pauses_d2.json.gz')
 ap.add_argument('--output', type=Path)
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  raise SystemExit(0 if self_check() else 1)
 for needed in ('intervals', 'd1', 'd2', 'output'):
  if getattr(a, needed) is None:
   ap.error('--%s is needed unless --self-check is passed' % needed)

 out = restricted(read(a.intervals), read(a.d1), read(a.d2))
 out['schema_version'] = 1
 out['variant'] = 'P_ref restricted to the aligned speech'
 out['fixed_by'] = 'AMENDMENT-4.md clause 2'
 out['what'] = ('the pause block P_ref with a silence counted only when it '
                'lies wholly inside the speech interval of the D2 alignment, '
                'a straddling silence excluded')
 out['phonation_time_definition'] = ("the protocol's: the total duration minus "
                                     'every detected silence, leading and '
                                     'trailing included, unchanged by the '
                                     'restriction')
 a.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
 for setting in sorted(out['pauses_counted']):
  print('%s: %d of the %d pauses D1 calls internal are inside the speech'
        % (setting, out['pauses_counted'][setting],
           out['pauses_d1_called_internal'][setting]))
 print('%d recording(s) written, %d set aside for having no alignment'
       % (out['recordings'], len(out['recordings_without_an_alignment'])))


if __name__ == '__main__':
 main()
