#!/usr/bin/env python3
"""X7 detector D1 and the pause block P_ref, the variant with no exposure.

D1 is the FFmpeg energy criterion, run on the binary that imageio-ffmpeg
provides, after peak normalization, at the levels the protocol fixes: 35 dB
below the peak as the primary and 30 and 40 dB as sensitivity analyses, with a
minimum pause of 250 ms and 300 ms.

P_ref is the variant the protocol makes primary on the test partition. It uses
D1 alone, which reads the waveform and no model output, and it takes the rates
p5 and p6 from the number of canonical phones the corpus gives the reference
text in resource/text-phone, rather than from recognizer tokens, so nothing in the block carries the exposure of the
phonetic checkpoint. Arm F4, which pairs it with XEUS alone, is the control for
exactly that reason.

The sensitivity analysis does not move in one direction, and the reason is in the
definition rather than in the detector. A more permissive level lengthens each
silence, and a silence that grows until it reaches the end of the recording stops
being internal and leaves the block entirely. On the first training utterance the
trailing silence ends at 2.456 s at 35 dB below the peak and at 2.580 s, the end
of the file, at 30 dB, so the utterance has one internal pause at the stricter
level and none at the looser one. The output counts how often that happens, so a
reader comparing the rows is not left to guess why a looser threshold found fewer
pauses.

One definition the protocol does not fix is named here rather than chosen in
silence. Phonation time is taken as the total duration minus every detected
silence, leading and trailing included, which is the usual definition in the
fluency literature. The alternative, subtracting only the internal pauses, is
written to the output as a second column, so a reader can see what the choice
costs without a second run.

What this writes, and why in three files rather than one. `pauses_d1.json.gz`
holds
the block and the aggregates. `pauses_d1_intervals.json.gz` holds the raw
detector output that PROTOCOL.md line 111 requires to be saved with the
features, every silence found and the subset the block counts as internal, per
recording and per setting, so that each value can be checked against the audio
and so that the step from silences to internal pauses is checkable and not only
its result. `pauses_d1_silences_primary.json` holds the primary setting alone as
a plain mapping, because that is what the D2 detector reads through its
--silences argument and that reader takes plain text.

The intervals are written rather than discarded because protocol line 111 asks
for them and the confirmation D2 is defined by cannot run without them.
"""
import argparse, gzip, json, re, subprocess, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech')]
from pronunciation.phone_features import canonical_references               # noqa: E402

LEVELS_DB = (35, 30, 40)
MINIMUM_PAUSE_S = (0.250, 0.300)
COLUMNS = ('p1_pauses_per_total_second', 'p2_pauses_per_phonation_second',
           'p3_mean_log_pause_duration', 'p3_no_pause_indicator',
           'p4_phonation_time_ratio', 'p5_articulation_rate',
           'p6_mean_length_of_run')


# The stderr of four real runs of the detector over the first utterance of the
# training split, recording 000010011, kept as the detector wrote it so that the
# parse is checked against real output and not against a shape invented here.
# The one substitution is the absolute path of the audio, which clean_paths.py
# would mark anyway. That recording has a peak of -4.3 dBFS and runs 2.58 s, so
# the three levels of the protocol are thresholds of -39.30, -34.30 and -44.30
# dBFS. Of the silencedetect stderr only the lines the parse reads are kept.
VOLUMEDETECT_STDERR = """[aist#0:0/pcm_s16le @ 0x31b34f80] Guessed Channel Layout: mono
Input #0, wav, from '<repo>/work/corpus/extracted/speechocean762/WAVE/SPEAKER0001/000010011.WAV':
  Duration: 00:00:02.58, bitrate: 256 kb/s
  Stream #0:0: Audio: pcm_s16le ([1][0][0][0] / 0x0001), 16000 Hz, mono, s16, 256 kb/s
[Parsed_volumedetect_0 @ 0x31b3d5c0] n_samples: 0
Stream mapping:
  Stream #0:0 -> #0:0 (pcm_s16le (native) -> pcm_s16le (native))
[Parsed_volumedetect_0 @ 0x7fac68002a40] n_samples: 41280
[Parsed_volumedetect_0 @ 0x7fac68002a40] mean_volume: -19.6 dB
[Parsed_volumedetect_0 @ 0x7fac68002a40] max_volume: -4.3 dB
[Parsed_volumedetect_0 @ 0x7fac68002a40] histogram_4db: 6
size=N/A time=00:00:02.58 bitrate=N/A speed=68.4x
"""

SILENCEDETECT_STDERR = {
 35: """[silencedetect @ 0x7fd290002ec0] silence_start: 0
[silencedetect @ 0x7fd290002ec0] silence_end: 0.375 | silence_duration: 0.375
[silencedetect @ 0x7fd290002ec0] silence_start: 2.091687
[silencedetect @ 0x7fd290002ec0] silence_end: 2.456375 | silence_duration: 0.364687
""",
 30: """[silencedetect @ 0x7fd290002ec0] silence_start: 0
[silencedetect @ 0x7fd290002ec0] silence_end: 0.37525 | silence_duration: 0.37525
[silencedetect @ 0x7fd290002ec0] silence_start: 2.05025
[silencedetect @ 0x7fd290002ec0] silence_end: 2.58 | silence_duration: 0.52975
""",
 40: """[silencedetect @ 0x7fd290002ec0] silence_start: 2.168063
[silencedetect @ 0x7fd290002ec0] silence_end: 2.456375 | silence_duration: 0.288313
""",
 # The same primary reading with the trailing silence left unterminated, which
 # is how the detector announces a silence that runs to the end of the file.
 'unterminated': """[silencedetect @ 0x7fd290002ec0] silence_start: 0
[silencedetect @ 0x7fd290002ec0] silence_end: 0.375 | silence_duration: 0.375
[silencedetect @ 0x7fd290002ec0] silence_start: 2.091687
""",
}
FIRST_UTTERANCE_DURATION = 2.58
FIRST_UTTERANCE_PEAK_DBFS = -4.3

def ffmpeg_binary():
 import imageio_ffmpeg
 return imageio_ffmpeg.get_ffmpeg_exe()


def parse_peak(stderr, name):
 """The peak level in dBFS and the duration in seconds, from volumedetect.

 This is a function of its own rather than three lines inside the subprocess
 call so that the self-check can feed it the stderr ffmpeg really writes. A
 missing peak stops the run instead of standing in a zero: a level 35 dB below
 a peak of zero is a different threshold from a level 35 dB below the peak of
 the recording, and on the first training utterance the two are -35.00 and
 -39.30 dBFS.
 """
 match = re.search(r'max_volume: (-?[\d.]+) dB', stderr)
 if not match:
  raise RuntimeError(f'no peak level reported for {name}, so a level relative to '
                     f'the peak cannot be set')
 duration = None
 stamp = re.search(r'Duration: (\d+):(\d+):([\d.]+)', stderr)
 if stamp:
  h, m, s = stamp.groups()
  duration = int(h) * 3600 + int(m) * 60 + float(s)
 return float(match.group(1)), duration


def parse_silences(stderr, duration):
 """The silence intervals the detector reported, in seconds.

 A silence that runs to the end of the file is announced with a start and no
 end, so the last interval is closed at the duration. Zipping the two lists
 without that fill would drop that silence entirely, and it is the trailing
 silence of a recording that ends quietly, which is the ordinary case in this
 corpus.
 """
 starts = [float(m) for m in re.findall(r'silence_start: (-?[\d.]+)', stderr)]
 ends = [float(m) for m in re.findall(r'silence_end: (-?[\d.]+)', stderr)]
 if len(ends) < len(starts):
  ends = ends + [duration]
 return list(zip(starts, ends))


def peak_db(binary, path):
 """The peak level of the recording in dBFS, from the volume detector."""
 result = subprocess.run(
     [binary, '-hide_banner', '-nostats', '-i', str(path), '-af', 'volumedetect',
      '-f', 'null', '-'], capture_output=True, text=True, check=False)
 if result.returncode != 0:
  raise RuntimeError(f'ffmpeg failed on {path.name}: {result.stderr.strip()[-300:]}')
 return parse_peak(result.stderr, path.name)


def detect_silence(binary, path, level_db, minimum_s, peak, duration):
 """Silence intervals at a level the protocol states relative to the peak.

 The protocol asks for a level 35 dB below the peak, after peak normalization.
 Normalizing the waveform and then thresholding at -35 dBFS gives the same
 intervals as thresholding the original at 35 dB below its measured peak, and
 the second form is done here: it needs no filter that rewrites the samples, and
 the absolute threshold it used is written to the output.

 Two filters were tried first and both were wrong for this. `dynaudnorm` and
 `speechnorm` change the dynamics over time, so the level would no longer be a
 fixed distance below the peak of the recording.
 """
 threshold = peak - level_db
 result = subprocess.run(
     [binary, '-hide_banner', '-nostats', '-i', str(path), '-af',
      f'silencedetect=noise={threshold:.2f}dB:d={minimum_s}', '-f', 'null', '-'],
     capture_output=True, text=True, check=False)
 if result.returncode != 0:
  raise RuntimeError(f'ffmpeg failed on {path.name}: {result.stderr.strip()[-300:]}')
 return parse_silences(result.stderr, duration), threshold


def internal_pauses(intervals, duration, edge_tolerance=0.02):
 """Only the silences that do not touch either edge of the recording."""
 out = []
 for start, end in intervals:
  if start <= edge_tolerance:
   continue
  if duration is not None and end >= duration - edge_tolerance:
   continue
  out.append((start, end))
 return out


def block(pauses, all_silence, duration, tokens):
 """The six features, with the two phonation definitions side by side."""
 pause_time = float(sum(e - s for s, e in pauses))
 silence_time = float(sum(e - s for s, e in all_silence))
 phonation = max(duration - silence_time, 1e-6)
 phonation_internal_only = max(duration - pause_time, 1e-6)
 count = len(pauses)
 durations = np.array([e - s for s, e in pauses], float)
 return {
  'p1_pauses_per_total_second': count / duration,
  'p2_pauses_per_phonation_second': count / phonation,
  'p3_mean_log_pause_duration': float(np.log(durations).mean()) if count else 0.0,
  'p3_no_pause_indicator': 0.0 if count else 1.0,
  'p4_phonation_time_ratio': phonation / duration,
  'p5_articulation_rate': tokens / phonation,
  'p6_mean_length_of_run': tokens / (count + 1),
  'pause_time_s': pause_time,
  'silence_time_s': silence_time,
  'phonation_time_s': phonation,
  'phonation_time_internal_only_s': phonation_internal_only,
  'pauses': count,
 }


def self_check():
 """Six properties of this detector block, each shown able to fail."""
 print('self-check')

 # 1. The parse of the peak and the duration, on real output, and the refusal
 # that keeps a missing peak from becoming a peak of zero.
 peak, duration = parse_peak(VOLUMEDETECT_STDERR, '000010011.WAV')
 assert peak == FIRST_UTTERANCE_PEAK_DBFS, peak
 assert abs(duration - FIRST_UTTERANCE_DURATION) < 1e-9, duration
 try:
  parse_peak(VOLUMEDETECT_STDERR.replace('max_volume', 'mean_volume'), 'x.WAV')
  raise AssertionError('a stderr with no peak was not refused')
 except RuntimeError as problem:
  assert 'no peak level reported' in str(problem), problem
 print('  the peak reads %+.1f dBFS and the duration %.2f s from the stderr the '
       'detector wrote, and a stderr with no peak stops the run rather than '
       'standing in a zero, which would put the primary level at %.2f dBFS '
       'instead of %.2f' % (peak, duration, 0 - LEVELS_DB[0], peak - LEVELS_DB[0]))

 # 2. A silence that runs to the end of the file is closed at the duration.
 filled = parse_silences(SILENCEDETECT_STDERR['unterminated'], duration)
 starts = re.findall(r'silence_start: (-?[\d.]+)',
                     SILENCEDETECT_STDERR['unterminated'])
 ends = re.findall(r'silence_end: (-?[\d.]+)', SILENCEDETECT_STDERR['unterminated'])
 naive = list(zip(starts, ends))
 assert len(filled) == 2 and len(naive) == 1, (filled, naive)
 assert filled[-1][1] == duration, filled
 print('  an unterminated last silence is closed at %.2f s, so the reading keeps '
       '%d silences where zipping the two lists keeps %d and loses the trailing '
       'one' % (duration, len(filled), len(naive)))

 # 3. The edge test is of the recording and not of the position in the list.
 reading = parse_silences(SILENCEDETECT_STDERR[35], duration)
 assert len(reading) == 2, reading
 inside = internal_pauses(reading, duration)
 longer = internal_pauses(reading, duration + 1.0)
 assert len(inside) == 1 and inside[0] == reading[1], (inside, reading)
 assert len(longer) == 1 and longer[0] == reading[1], longer
 at_start = internal_pauses(reading, None)
 assert len(at_start) == 1, at_start
 moved = internal_pauses([(s + 0.5, e + 0.5) for s, e in reading], duration + 1.0)
 assert len(moved) == 2, moved
 print('  of the %d silences at the primary level only the %d that touches '
       'neither edge is an internal pause, and the same two silences moved half '
       'a second into a recording a second longer give %d, so the test is of the '
       'edge and not of the list' % (len(reading), len(inside), len(moved)))

 # 4. The pause count is not monotone in the level, on the real readings of the
 # three levels the protocol fixes.
 counts = {level: len(internal_pauses(
     parse_silences(SILENCEDETECT_STDERR[level], duration), duration))
     for level in LEVELS_DB}
 silences = {level: len(parse_silences(SILENCEDETECT_STDERR[level], duration))
             for level in LEVELS_DB}
 assert counts == {35: 1, 30: 0, 40: 1}, counts
 assert silences == {35: 2, 30: 2, 40: 1}, silences
 assert parse_silences(SILENCEDETECT_STDERR[30], duration)[-1][1] == duration
 print('  the looser level finds a longer trailing silence that reaches the end '
       'of the file and leaves the block, so this utterance has %d internal '
       'pause at %d dB below the peak, %d at %d dB and %d at %d dB, from %d, %d '
       'and %d silences: the count is not monotone in the level'
       % (counts[35], 35, counts[30], 30, counts[40], 40,
          silences[35], silences[30], silences[40]))

 # 5. The two phonation definitions, which the protocol does not fix, differ by
 # exactly the silences at the edges, and p4 is built on the first of them.
 measured = block(inside, reading, duration, tokens=20)
 edge = measured['silence_time_s'] - measured['pause_time_s']
 assert abs(measured['phonation_time_s'] - (duration - measured['silence_time_s'])) < 1e-12
 assert abs(measured['phonation_time_internal_only_s']
            - (duration - measured['pause_time_s'])) < 1e-12
 assert abs(measured['phonation_time_internal_only_s']
            - measured['phonation_time_s'] - edge) < 1e-12
 assert abs(measured['p4_phonation_time_ratio']
            - measured['phonation_time_s'] / duration) < 1e-12
 all_inside = block(reading, reading, duration, tokens=20)
 assert (all_inside['phonation_time_s']
         == all_inside['phonation_time_internal_only_s']), all_inside
 print('  phonation time reads %.6f s against %.6f s under the other definition, '
       'a difference of %.6f s which is exactly the silence at the edges, and p4 '
       'is built on the first; a reading whose silences are all internal gives '
       'the two the same value'
       % (measured['phonation_time_s'],
          measured['phonation_time_internal_only_s'], edge))

 # 6. Why p3 needs an indicator beside it: zero is a value it can measure.
 one_second = block([(1.0, 2.0)], [(1.0, 2.0)], 4.0, tokens=20)
 none_at_all = block([], [], 4.0, tokens=20)
 assert one_second['p3_mean_log_pause_duration'] == 0.0
 assert none_at_all['p3_mean_log_pause_duration'] == 0.0
 assert one_second['p3_no_pause_indicator'] == 0.0
 assert none_at_all['p3_no_pause_indicator'] == 1.0
 print('  p3 reads 0.0 both for one pause of exactly a second and for no pause '
       'at all, which is why the indicator is beside it: the indicator reads '
       '%.1f and %.1f and is the only thing that separates the two'
       % (one_second['p3_no_pause_indicator'],
          none_at_all['p3_no_pause_indicator']))
 print('self-check ok')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--features', type=Path, help='the assembled X4 store')
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--output', type=Path)
 ap.add_argument('--limit', type=int, default=0)
 ap.add_argument('--self-check', action='store_true',
                 help='state the properties of this block and show each one able '
                      'to fail, on the detector output of one real recording, '
                      'then exit. It calls no binary')
 a = ap.parse_args()

 if a.self_check:
  self_check()
  return
 for need in ('features', 'corpus', 'output'):
  if getattr(a, need) is None:
   ap.error('--%s is required unless --self-check' % need)

 binary = ffmpeg_binary()
 version = subprocess.run([binary, '-version'], capture_output=True, text=True
                          ).stdout.splitlines()[0]
 manifest = json.loads((a.features / 'manifest.json').read_text())
 rows = manifest['rows'][:a.limit] if a.limit else manifest['rows']
 allowed = {r['recording_id'] for r in rows}
 phones = canonical_references(a.corpus / 'resource' / 'text-phone', allowed)

 report = {'schema_version': 'x7-d1-pauses-v1', 'variant': 'P_ref',
           'detector': 'D1, the FFmpeg energy criterion after peak normalization',
           'ffmpeg': version, 'levels_db': list(LEVELS_DB),
           'minimum_pause_s': list(MINIMUM_PAUSE_S), 'columns': list(COLUMNS),
           'rates_from': ('the number of canonical phones the corpus gives the '
                          'reference text in resource/text-phone, not recognizer '
                          'tokens, so the block carries no exposure'),
           'phonation_time': ('total duration minus every detected silence. The '
                              'protocol does not fix this, and the column '
                              'phonation_time_internal_only_s carries the alternative'),
           'utterances': len(rows), 'smoke_test': bool(a.limit),
           'non_monotone_note': ('a looser level can lengthen a silence until it '
                                 'reaches an edge of the recording, where it stops '
                                 'being internal and leaves the block, so the pause '
                                 'count is not monotone in the level'),
           'without_coverage': [], 'rows': []}

 raw = {}
 for i, r in enumerate(rows, 1):
  rid = r['recording_id']
  tokens = len(phones.get(rid, ()))
  if not tokens or not r.get('reference_complete'):
   report['without_coverage'].append(rid)
  path = Path(r['audio_path'])
  if not path.is_absolute():
   path = a.corpus / path
  peak, measured_duration = peak_db(binary, path)
  duration = measured_duration or float(r['duration_s'])
  entry = {'recording_id': rid, 'speaker_id': r['speaker_id'],
           'reference_phones': tokens, 'duration_s': duration,
           'peak_dbfs': peak, 'by_setting': {}}
  for level in LEVELS_DB:
   for minimum in MINIMUM_PAUSE_S:
    intervals, threshold = detect_silence(binary, path, level, minimum, peak,
                                          duration)
    pauses = internal_pauses(intervals, duration)
    measured = block(pauses, intervals, duration, tokens)
    measured['absolute_threshold_dbfs'] = threshold
    key = f'{level}dB_{int(minimum * 1000)}ms'
    entry['by_setting'][key] = measured
    # The raw detector output, which PROTOCOL.md line 111 requires to be saved
    # with the features so that each value can be checked against the audio.
    # Both lists are kept: every silence the detector found, and the subset the
    # block counts as internal, so the step between them is checkable too and
    # not only its result.
    raw.setdefault(rid, {})[key] = {
     'silences': [[float(s), float(e)] for s, e in intervals],
     'internal_pauses': [[float(s), float(e)] for s, e in pauses],
    }
  report['rows'].append(entry)
  if i % 25 == 0 or i == len(rows):
   print(f"{i}/{len(rows)}  without coverage {len(report['without_coverage'])}",
         flush=True)

 if not report['rows']:
  raise ValueError('no utterance was measured, so there is no pause block to write')
 primary = [e['by_setting']['35dB_250ms'] for e in report['rows']]
 # How often the looser level finds fewer internal pauses than the primary one,
 # which is the effect the note describes, counted rather than asserted.
 looser_finds_fewer = sum(
     1 for e in report['rows']
     if e['by_setting']['30dB_250ms']['pauses'] < e['by_setting']['35dB_250ms']['pauses'])
 stricter_finds_fewer = sum(
     1 for e in report['rows']
     if e['by_setting']['40dB_250ms']['pauses'] < e['by_setting']['35dB_250ms']['pauses'])
 report['primary_summary'] = {
  'mean_pauses': float(np.mean([p['pauses'] for p in primary])),
  'utterances_with_no_internal_pause': int(sum(1 for p in primary if not p['pauses'])),
  'mean_phonation_time_ratio': float(np.mean([p['p4_phonation_time_ratio']
                                              for p in primary])),
  'looser_level_finds_fewer_pauses': looser_finds_fewer,
  'stricter_level_finds_fewer_pauses': stricter_finds_fewer,
 }
 a.output.mkdir(parents=True, exist_ok=True)
 # GZIPPED. The aggregate table is 8.1 MiB of JSON for 2,500 rows and 523 KiB
 # compressed, which is what a reader of the branch has to fetch. The raw
 # intervals beside it were already written this way.
 with gzip.open(a.output / 'pauses_d1.json.gz', 'wt') as handle:
  handle.write(
     json.dumps(report, indent=1, sort_keys=True, default=float) + '\n')
 # The raw output goes to a compressed file of its own rather than into the
 # aggregates, because it is an order of magnitude larger than them and nothing
 # reads it row by row. The uncompressed mapping beside it holds the primary
 # setting alone, because that is the shape and the setting the D2 detector
 # reads through its --silences argument, and that reader takes plain text.
 archive = a.output / 'pauses_d1_intervals.json.gz'
 with gzip.open(archive, 'wt') as handle:
  json.dump({'schema_version': 'x7-d1-intervals-v1',
             'detector': report['detector'],
             'what': 'every silence the detector found and the subset the block '
                     'counts as internal, per recording and per setting, in seconds',
             'by_recording': raw}, handle, sort_keys=True, default=float)
 primary_key = '35dB_250ms'
 (a.output / 'pauses_d1_silences_primary.json').write_text(
     json.dumps({rid: settings[primary_key]['silences']
                 for rid, settings in raw.items()},
                sort_keys=True, default=float) + '\n')
 print('raw detector output: %s and the primary mapping beside it'
       % archive.name)
 print(f"\nlooser level finds fewer pauses in {looser_finds_fewer} utterances, "
       f"stricter in {stricter_finds_fewer}")
 print(f"\nmeasured {len(report['rows'])} utterances at {len(LEVELS_DB)} levels and "
       f"{len(MINIMUM_PAUSE_S)} minimum durations, "
       f"{report['primary_summary']['utterances_with_no_internal_pause']} with no "
       f"internal pause at the primary setting")
 print(f"written: {a.output / 'pauses_d1.json.gz'}")


if __name__ == '__main__':
 main()
