#!/usr/bin/env python3
"""X7: how many of D1's internal pauses fall outside the aligned speech.

D1 calls a silence internal when it neither starts at 0 nor ends at the end of
the recording. That is a statement about the file and not about the speech: a
recording whose speaker begins half a second late and whose last word is a
second before the end has a leading and a trailing silence that D1 may split
into several silences, and every piece after the first and before the last is
internal by that definition while none of it is inside the speech.

The forced alignment of D2 gives an interval that is the speech: it reports a
leading silence and a trailing silence, so what lies between them is where the
aligner placed tokens. This program counts how many of D1's internal pauses are
entirely outside that interval, how many straddle one of its edges, and how many
are wholly inside it, at both minimum durations the protocol fixes.

It reads committed records and fits nothing. It takes no setting from a command
line and makes no choice after seeing a result: the two settings are the ones
the protocol names and both are reported.
"""
import argparse, gzip, json, sys
from pathlib import Path

SETTINGS = ('35dB_250ms', '35dB_300ms')


def read(path):
 """A record of this module, gzipped or not."""
 raw = Path(path).read_bytes()
 if raw[:2] == b'\x1f\x8b':
  raw = gzip.decompress(raw)
 return json.loads(raw)


def classify(pauses, start, end):
 """Each pause as outside the speech interval, straddling an edge, or inside."""
 outside = straddling = inside = 0
 for low, high in pauses:
  if high <= start or low >= end:
   outside += 1
  elif low < start or high > end:
   straddling += 1
  else:
   inside += 1
 return outside, straddling, inside


def census(intervals, d1, d2):
 """The counts per setting, over the recordings both detectors could measure."""
 duration = {r['recording_id']: r['duration_s'] for r in d1['rows']}
 edges = {r['recording_id']: (r['leading_silence_s'], r['trailing_silence_s'])
          for r in d2['rows']}
 both = sorted(set(duration) & set(edges) - set(d2['not_alignable']))
 out = {'recordings': len(both), 'by_setting': {}}
 for setting in SETTINGS:
  outside = straddling = inside = 0
  no_pause_inside = 0
  for one in both:
   low, high = edges[one]
   start, end = low, duration[one] - high
   found = intervals['by_recording'][one][setting]['internal_pauses']
   a, b, c = classify(found, start, end)
   outside += a
   straddling += b
   inside += c
   if not c:
    no_pause_inside += 1
  out['by_setting'][setting] = {
   'internal_pauses': outside + straddling + inside,
   'entirely_outside_the_aligned_speech': outside,
   'straddling_an_edge': straddling,
   'wholly_inside_the_aligned_speech': inside,
   'recordings_with_no_pause_inside_the_speech': no_pause_inside,
  }
 return out


def self_check():
 """Proves the classification on cases a wrong answer would pass silently."""
 bad = []
 # A pause before the speech starts, one after it ends, one straddling the
 # start, one straddling the end, and one inside. The straddling cases are
 # the ones a naive midpoint test gets wrong.
 got = classify([[0.1, 0.4], [9.0, 9.5], [0.9, 1.2], [7.8, 8.4], [3.0, 3.4]],
                1.0, 8.0)
 if got != (2, 2, 1):
  bad.append('the five cases of the classification read %r and not (2, 2, 1)'
             % (got,))
 # A pause that ends exactly at the start and one that begins exactly at the
 # end are outside: the aligner placed no token there.
 if classify([[0.5, 1.0], [8.0, 8.5]], 1.0, 8.0) != (2, 0, 0):
  bad.append('a pause touching an edge from outside was not counted outside')
 # AND A SPEECH INTERVAL THAT IS THE WHOLE FILE, which is what a recording
 # with no leading or trailing silence gives. Nothing can be outside it.
 if classify([[1.0, 2.0], [3.0, 4.0]], 0.0, 5.0) != (0, 0, 2):
  bad.append('with no leading or trailing silence a pause was still called '
             'outside the speech')
 # THE CENSUS OVER A TINY CORPUS, including a recording D2 could not align,
 # which has to be left out of every count rather than counted as having no
 # pause inside.
 intervals = {'by_recording': {
  'a': {s: {'internal_pauses': [[0.1, 0.4], [3.0, 3.4]]} for s in SETTINGS},
  'b': {s: {'internal_pauses': [[2.0, 2.4]]} for s in SETTINGS},
  'c': {s: {'internal_pauses': [[0.2, 0.9]]} for s in SETTINGS},
 }}
 d1 = {'rows': [{'recording_id': 'a', 'duration_s': 10.0},
                {'recording_id': 'b', 'duration_s': 10.0},
                {'recording_id': 'c', 'duration_s': 10.0}]}
 d2 = {'rows': [{'recording_id': 'a', 'leading_silence_s': 1.0,
                 'trailing_silence_s': 1.0},
                {'recording_id': 'b', 'leading_silence_s': 1.0,
                 'trailing_silence_s': 1.0},
                {'recording_id': 'c', 'leading_silence_s': 1.0,
                 'trailing_silence_s': 1.0}],
       'not_alignable': ['c']}
 got = census(intervals, d1, d2)
 if got['recordings'] != 2:
  bad.append('a recording D2 could not align was counted: %d recording(s)'
             % got['recordings'])
 cell = got['by_setting']['35dB_250ms']
 if (cell['internal_pauses'], cell['entirely_outside_the_aligned_speech'],
     cell['wholly_inside_the_aligned_speech']) != (3, 1, 2):
  bad.append('the census of the tiny corpus reads %r' % cell)
 if cell['recordings_with_no_pause_inside_the_speech'] != 0:
  bad.append('a recording with a pause inside the speech was counted as '
             'having none')
 # AND IT HAS TO BE ABLE TO REPORT ONE. A corpus where every pause is in the
 # leading silence gives a recording with no pause inside.
 only_edge = {'by_recording': {
  'a': {s: {'internal_pauses': [[0.1, 0.4]]} for s in SETTINGS}}}
 one = census(only_edge, {'rows': [{'recording_id': 'a', 'duration_s': 10.0}]},
              {'rows': [{'recording_id': 'a', 'leading_silence_s': 1.0,
                         'trailing_silence_s': 1.0}],
               'not_alignable': []})
 if one['by_setting']['35dB_250ms'][
   'recordings_with_no_pause_inside_the_speech'] != 1:
  bad.append('a recording whose only pause is in the leading silence was not '
             'reported as having no pause inside the speech')
 for one in bad:
  print(' - %s' % one, file=sys.stderr)
 if bad:
  return False
 print('self-check ok: a pause before the speech, after it, straddling either '
       'edge and inside it are told apart, an edge touched from outside is '
       'outside, a file with no leading or trailing silence puts nothing '
       'outside, a recording D2 could not align is left out of the census, '
       'and a recording whose only pause is in the leading silence is '
       'reported as having none inside')
 return True


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--intervals', type=Path,
                 help='pauses_d1_intervals.json.gz')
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

 out = census(read(a.intervals), read(a.d1), read(a.d2))
 out['schema_version'] = 1
 out['what'] = ('how many of D1 internal pauses fall outside the speech '
                'interval the D2 alignment gives, per setting, over the '
                'recordings both detectors could measure')
 out['speech_interval'] = ('from the leading silence of the D2 alignment to '
                           'the duration minus its trailing silence')
 out['fits_nothing'] = True
 a.output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
 for setting, cell in sorted(out['by_setting'].items()):
  print('%s: %d internal pause(s), %d entirely outside the aligned speech, '
        '%d straddling an edge, %d wholly inside, and %d of the %d recordings '
        'have no pause inside the speech'
        % (setting, cell['internal_pauses'],
           cell['entirely_outside_the_aligned_speech'],
           cell['straddling_an_edge'],
           cell['wholly_inside_the_aligned_speech'],
           cell['recordings_with_no_pause_inside_the_speech'],
           out['recordings']))


if __name__ == '__main__':
 main()
