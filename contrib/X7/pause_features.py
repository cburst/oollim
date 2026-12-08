#!/usr/bin/env python3
"""X7 detector D2. Pauses from a CTC forced alignment of the saved logits.

Runs on the PhoneticXeus logits that module X4 saved, with no audio and no new
extraction. Detector D1, which needs FFmpeg over the waveform, is a separate
script. D2 can take the D1 intervals and require that each gap it found is also
silent by the energy criterion, which is the confirmation the protocol asks
for.

Alignment uses `torchaudio.functional.forced_align` over the log softmax of the
logits, with the reference token identifiers that X4 saved beside them. Frame
timing comes from the extraction itself, `stride_samples` over `sample_rate` in
`vocabulary.json`, which is 320 over 16000, that is 20 ms per frame.

The feature block P of the protocol has six named features. It is written here
as seven columns, because p3 carries its no-pause indicator as a column of its
own. The column names are in the output, so nothing depends on reading the
order right.
"""
import argparse, hashlib, json, sys
from pathlib import Path

import numpy as np
import torch
import torchaudio.functional as AF

COLUMNS = ('p1_pauses_per_second_total', 'p2_pauses_per_second_phonation',
           'p3_mean_log_pause_duration', 'p3_no_pause_indicator',
           'p4_phonation_time_ratio', 'p5_articulation_rate',
           'p6_mean_length_of_run')
PRIMARY_MINIMUM_PAUSE_S = 0.250
SENSITIVITY_MINIMUM_PAUSE_S = 0.300


def token_spans(logits, token_ids, blank_id):
 """Frame span of every reference token, from the forced alignment."""
 log_probs = torch.log_softmax(torch.from_numpy(logits).double(), dim=-1).float().unsqueeze(0)
 targets = torch.from_numpy(np.asarray(token_ids, dtype=np.int64)).unsqueeze(0)
 if targets.numel() == 0:
  return []
 if targets.shape[1] > log_probs.shape[1]:
  raise ValueError('More reference tokens than frames, so no alignment exists')
 path, scores = AF.forced_align(log_probs, targets, blank=blank_id)
 return AF.merge_tokens(path[0], scores[0], blank=blank_id)


def greedy_token_count(logits, blank_id):
 """The release definition: collapse repeats in the argmax path, drop the blanks.

 `phone_features.phone_evidence` builds its greedy sequence as
 `path.unique_consecutive()` with the blank removed, so this reproduces it.
 """
 if len(logits) == 0:
  return 0
 path = logits.argmax(-1)
 keep = np.concatenate(([True], path[1:] != path[:-1]))
 return int((path[keep] != blank_id).sum())


def internal_gaps(spans, seconds_per_frame):
 """Gaps between consecutive token spans. Leading and trailing time is excluded.

 TokenSpan.end IS EXCLUSIVE. torchaudio documents it as "the end time
 (exclusive) in emission time axis", its __len__ is end - start, and
 merge_tokens averages the score over the half-open slice scores[start:end].
 So a token covers the frames start up to end - 1, and the frames between two
 tokens are a.end up to b.start - 1. The gap therefore OPENS at a.end, not at
 a.end + 1.

 It was written as a.end + 1, which took end for the last frame of the token.
 That shortened every gap by one frame, 0.02 s at the frame rate of these
 features, and dropped a gap of exactly one frame altogether, since the test
 below it is strict.
 """
 if len(spans) < 2:
  return []
 gaps = []
 for a, b in zip(spans[:-1], spans[1:]):
  start = a.end * seconds_per_frame
  end = b.start * seconds_per_frame
  if end > start:
   gaps.append((start, end, end - start))
 return gaps


def overlaps_silence(gap, silences, fraction=0.5):
 """True when at least `fraction` of the gap lies inside a D1 silent interval."""
 start, end, duration = gap
 covered = 0.0
 for s, e in silences:
  lo, hi = max(start, s), min(end, e)
  if hi > lo:
   covered += hi - lo
 return covered >= fraction * duration


def edge_silence(spans, duration_s, seconds_per_frame):
 """The silence before the first token and after the last one, as two numbers.

 They are returned separately because the detector record stores them as two
 columns, and a reader checking one of them against the other needs both.

 start is INCLUSIVE, so the speech begins at start * seconds_per_frame and the
 leading silence is exactly that. end is EXCLUSIVE, so the speech ends at
 end * seconds_per_frame and the trailing silence is what follows.

 The trailing term was written with end + 1, which made it one frame shorter
 and so made phonation time one frame longer. It lived inside the loop of
 main(), where no self-check could reach it, which is why the same off-by-one
 was caught in internal_gaps and not here.
 """
 if not spans:
  return 0.0, 0.0
 leading = spans[0].start * seconds_per_frame
 trailing = max(duration_s - spans[-1].end * seconds_per_frame, 0.0)
 return leading, trailing


def features(gaps, duration_s, greedy_tokens, seconds_per_frame,
             edge_silence_s, phonation_definition):
 """The six features of block P, as seven columns.

 Phonation time removes every silence, including the leading and trailing
 silence that the alignment exposes, because p5 is an articulation rate and an
 articulation rate that still contained silence would be a speech rate. The
 card records that choice. The alternative, which keeps the edges inside
 phonation time, is available for a sensitivity run.
 """
 pause_total = float(sum(g[2] for g in gaps))
 removed = pause_total + (edge_silence_s if phonation_definition == 'total-minus-all-silence' else 0.0)
 phonation = max(duration_s - removed, seconds_per_frame)
 n = len(gaps)
 if n:
  mean_log = float(np.mean(np.log([g[2] for g in gaps])))
  indicator = 0.0
 else:
  mean_log = 0.0
  indicator = 1.0
 return np.array([
     n / duration_s,
     n / phonation,
     mean_log,
     indicator,
     phonation / duration_s,
     greedy_tokens / phonation,
     greedy_tokens / (n + 1),
 ], float)


def self_check():
 """Seven properties of the pure functions of block P, each able to fail.

 silence_pauses.py and fit_arms.py each take --self-check and this did not,
 so nothing established that the gap arithmetic, the overlap rule or the two
 phonation definitions are what the card says they are.
 """
 # 1. GAPS ARE BETWEEN SPANS AND NEVER AT THE EDGES. Three spans with one gap
 #    between the first two: the leading and trailing frames are not gaps.
 class Span(object):
  def __init__(self, start, end):
   self.start, self.end = start, end

 step = 0.02
 # The second and third tokens TOUCH, since end is exclusive: the second
 # covers frames 20 to 23 and the third starts at 24. So there is exactly one
 # gap, the frames 9 to 19 between the first two.
 spans = [Span(5, 9), Span(20, 24), Span(24, 29)]
 gaps = internal_gaps(spans, step)
 assert len(gaps) == 1, ('three spans with one gap between them gave %d gap(s), '
                         'so the edges or a token boundary are being counted'
                         % len(gaps))
 start, end, span = gaps[0]
 assert abs(start - 9 * step) < 1e-12 and abs(end - 20 * step) < 1e-12, gaps
 assert abs(span - (end - start)) < 1e-12, 'the gap duration is not its own span'
 assert internal_gaps(spans[:1], step) == [], 'one span produced a gap'
 assert internal_gaps([], step) == [], 'no span produced a gap'

# 2. ADJACENT SPANS LEAVE NO GAP, and adjacent means end == start, because
 #    end is exclusive. A token covering frames 5 to 8 has end 9, and the next
 #    token starting at 9 touches it.
 assert internal_gaps([Span(5, 9), Span(9, 14)], step) == [], (
  'spans that touch, the first ending exclusively where the second starts, '
  'produced a gap, so every token boundary would be a pause')
 # And one frame between them IS a gap. Written with end as the last frame of
 # the token this came out as nothing at all.
 one_frame = internal_gaps([Span(5, 9), Span(10, 14)], step)
 assert len(one_frame) == 1 and abs(one_frame[0][2] - step) < 1e-12, (
  'a single frame between two tokens gave %r, and it is a gap of exactly one '
  'frame' % (one_frame,))

 # 2b. THE SEMANTICS COME FROM THE LIBRARY AND NOT FROM THIS COMMENT. A case
 #     is built where the frames of each token are known, forced through the
 #     same forced_align and merge_tokens the module calls, and the gap this
 #     function reports has to be exactly the frames between them. Asserting
 #     the convention by hand would fix whatever this file happens to do: the
 #     + 1 that was here passed a hand-written test of its own.
 plan = [0, 1, 1, 1, 0, 0, 0, 2, 2, 0]
 built = np.full((len(plan), 3), -20.0, dtype=np.float32)
 for frame, token in enumerate(plan):
  built[frame, token] = 20.0
 lp = torch.log_softmax(torch.from_numpy(built).double(), dim=-1).float().unsqueeze(0)
 aligned, scored = AF.forced_align(lp, torch.tensor([[1, 2]]), blank=0)
 real = AF.merge_tokens(aligned[0], scored[0], blank=0)
 assert [s.token for s in real] == [1, 2], [s.token for s in real]
 first, second = real
 # Token 1 is planted on frames 1, 2 and 3 and token 2 on frames 7 and 8, so
 # the frames between them are 4, 5 and 6: three frames.
 assert first.start == 1 and second.start == 7, (first, second)
 assert len(first) == 3 and len(second) == 2, (
  'merge_tokens gives len() as end - start, and the planted tokens are 3 and '
  '2 frames long, so a length of %r and %r means the plan is not what this '
  'test thinks' % (len(first), len(second)))
 got = internal_gaps(real, step)
 assert len(got) == 1, 'two tokens with frames between them gave %r' % (got,)
 assert abs(got[0][0] - 4 * step) < 1e-12, (
  'the gap opens at %.4f and the frames between the tokens begin at frame 4, '
  'which is %.4f. end is exclusive, so the gap opens AT end and not after it'
  % (got[0][0], 4 * step))
 assert abs(got[0][1] - 7 * step) < 1e-12, got
 assert abs(got[0][2] - 3 * step) < 1e-12, (
  'the gap is %.4f long and the three frames between the tokens are %.4f'
  % (got[0][2], 3 * step))

 # 2c. THE EDGE SILENCE IS THE FRAMES OUTSIDE THE TOKENS, both ends. With a
 #     recording of 10 frames and tokens on frames 1 to 3 and 7 to 8, the
 #     edges are frame 0 and frame 9: two frames.
 edges = sum(edge_silence(real, 10 * step, step))
 assert abs(edges - 2 * step) < 1e-12, (
  'the edge silence of a 10-frame recording whose tokens cover frames 1 to 3 '
  'and 7 to 8 is frames 0 and 9, which is %.4f, and it came out %.4f. With '
  'end taken as the last frame of the token the trailing term loses a frame'
  % (2 * step, edges))
 assert edge_silence([], 1.0, step) == (0.0, 0.0), 'no span gave a non-zero edge'
 # And the two are the right way round: the leading silence is one frame and
 # the trailing one is one frame, so a swap would not show in the sum.
 lead, trail = edge_silence(real, 10 * step, step)
 assert abs(lead - 1 * step) < 1e-12 and abs(trail - 1 * step) < 1e-12, (lead, trail)
 lead_only, trail_only = edge_silence(real, 9 * step, step)
 assert abs(lead_only - 1 * step) < 1e-12 and trail_only == 0.0, (
  'a recording ending exactly where the last token ends has no trailing '
  'silence and a leading one of a frame, and it gave %r and %r'
  % (lead_only, trail_only))
 # A recording that ends exactly where the last token ends has no trailing
 # silence and never a negative one.
 assert min(edge_silence(real, 5 * step, step)) >= 0.0, 'a negative edge silence'

 # 3. THE OVERLAP RULE IS A HALF AND IT IS NOT STRICT. A gap exactly half
 #    covered counts, since the card states at least half.
 gap = (1.0, 2.0, 1.0)
 assert overlaps_silence(gap, [(1.0, 1.5)]), 'exactly half covered was refused'
 assert not overlaps_silence(gap, [(1.0, 1.49)]), 'just under half was accepted'
 assert overlaps_silence(gap, [(1.0, 1.3), (1.7, 2.0)]), (
  'two silences covering 0.6 of the gap together were refused, so coverage is '
  'being read from one interval instead of summed')
 assert not overlaps_silence(gap, [(5.0, 9.0)]), 'a silence outside the gap counted'

 # 4. THE TWO PHONATION DEFINITIONS DIFFER BY THE EDGE SILENCE, and only there.
 one = features(gaps, 1.0, 10, step, 0.25, 'total-minus-all-silence')
 two = features(gaps, 1.0, 10, step, 0.25, 'total-minus-internal-pauses')
 assert one[4] < two[4], ('removing every silence has to leave a smaller '
                          'phonation share than removing only the pauses: '
                          '%.4f against %.4f' % (one[4], two[4]))
 same = features(gaps, 1.0, 10, step, 0.0, 'total-minus-all-silence')
 also = features(gaps, 1.0, 10, step, 0.0, 'total-minus-internal-pauses')
 assert np.allclose(same, also), ('with no edge silence the two definitions '
                                  'have to agree and they give %r and %r'
                                  % (same, also))

 # 5. NO PAUSE SETS THE INDICATOR AND LEAVES THE MEAN LOG AT ZERO, because the
 #    log of no pause is not a number and the indicator is what carries it.
 empty = features([], 1.0, 10, step, 0.0, 'total-minus-all-silence')
 assert empty[3] == 1.0 and empty[2] == 0.0, empty
 assert one[3] == 0.0, 'the indicator is set with a pause present'

 # 6. PHONATION NEVER REACHES ZERO. A single pause as long as the utterance
 #    would divide by zero in p2, p5 and p6.
 swallowed = features([(0.0, 1.0, 1.0)], 1.0, 10, step, 0.0,
                      'total-minus-all-silence')
 assert np.all(np.isfinite(swallowed)), (
  'a pause as long as the utterance gave %r' % swallowed)

 # 7. THE GREEDY COUNT COLLAPSES REPEATS AND DROPS BLANKS, which is the
 #    release definition. The path below is 2 2 0 3 3 0 with blank 0, so the
 #    collapsed path is 2 0 3 0 and the count is 2.
 logits = np.zeros((6, 4), float)
 for frame, token in enumerate([2, 2, 0, 3, 3, 0]):
  logits[frame, token] = 1.0
 assert greedy_token_count(logits, 0) == 2, greedy_token_count(logits, 0)
 assert greedy_token_count(np.zeros((0, 4), float), 0) == 0, 'no frame counted'
 # Collapsing before dropping the blank matters: 2 0 0 2 would be one token if
 # the blanks were dropped first and two if repeats are collapsed first.
 split = np.zeros((4, 4), float)
 for frame, token in enumerate([2, 0, 0, 2]):
  split[frame, token] = 1.0
 assert greedy_token_count(split, 0) == 2, (
  'a token repeated across a blank counted as %d, so the blanks are being '
  'dropped before the repeats are collapsed'
  % greedy_token_count(split, 0))
 print('self-check ok: 7 properties, gaps only between spans and none at the '
       'edges or between adjacent ones, the half-overlap rule summed over '
       'silences, the two phonation definitions differing only by the edge '
       'silence, the no-pause indicator, phonation floored off zero, and the '
       'greedy count collapsing repeats before dropping blanks')


def main():
 if '--self-check' in sys.argv[1:]:
  self_check()
  return 0
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--features', type=Path, required=True,
                 help='Assembled X4 store, with manifest.json, vocabulary.json and logits/')
 ap.add_argument('--output', type=Path, required=True)
 ap.add_argument('--silences', type=Path,
                 help='JSON from the D1 detector, recording id to a list of [start, end] in seconds')
 ap.add_argument('--minimum-pause', type=float, default=PRIMARY_MINIMUM_PAUSE_S)
 ap.add_argument('--phonation',
                 choices=('total-minus-all-silence', 'total-minus-internal-pauses'),
                 default='total-minus-all-silence',
                 help='Which silence the phonation time removes. The default is the '
                      'one the card fixes. Recorded in the output either way.')
 ap.add_argument('--limit', type=int, default=0, help='Smoke test: first N utterances')
 a = ap.parse_args()

 manifest = json.loads((a.features / 'manifest.json').read_text())
 vocabulary = json.loads((a.features / 'vocabulary.json').read_text())
 blank_id = int(vocabulary['blank_id'])
 seconds_per_frame = float(vocabulary['stride_samples']) / float(vocabulary['sample_rate'])
 silences = json.loads(a.silences.read_text()) if a.silences else {}

 rows = manifest['rows'][:a.limit] if a.limit else manifest['rows']
 block = np.full((len(rows), len(COLUMNS)), np.nan)
 details, skipped = [], []
 for i, r in enumerate(rows):
  rid = r['recording_id']
  key = hashlib.sha256(rid.encode()).hexdigest()
  with np.load(a.features / 'logits' / f'{key}.npz') as f:
   logits = f['logits']
   token_ids = f['token_ids']
  if not r.get('ctc_alignable', True) or len(token_ids) == 0:
   skipped.append(rid)
   continue
  spans = token_spans(logits, token_ids, blank_id)
  gaps = [g for g in internal_gaps(spans, seconds_per_frame)
          if g[2] >= a.minimum_pause]
  confirmed = gaps
  if silences:
   intervals = silences.get(rid)
   if intervals is None:
    raise ValueError(f'No D1 intervals for {rid}, so D2 cannot be confirmed')
   confirmed = [g for g in gaps if overlaps_silence(g, intervals)]
  greedy_tokens = greedy_token_count(logits, blank_id)
  leading, trailing = edge_silence(spans, float(r['duration_s']),
                                   seconds_per_frame)
  block[i] = features(confirmed, float(r['duration_s']), greedy_tokens, seconds_per_frame,
                      leading + trailing, a.phonation)
  details.append({'recording_id': rid, 'tokens': int(len(token_ids)),
                  'greedy_tokens': greedy_tokens, 'gaps_found': len(gaps),
                  'gaps_confirmed': len(confirmed),
                  'pause_seconds': float(sum(g[2] for g in confirmed)),
                  'leading_silence_s': leading, 'trailing_silence_s': trailing})

 report = {'schema_version': 'x7-d2-pauses-v1', 'detector': 'D2',
           'minimum_pause_s': a.minimum_pause,
           'phonation_definition': a.phonation,
           'seconds_per_frame': seconds_per_frame,
           'confirmed_against_d1': bool(silences),
           'columns': list(COLUMNS), 'utterances': len(rows),
           'not_alignable': skipped, 'smoke_test': bool(a.limit),
           'rows': details}
 a.output.mkdir(parents=True, exist_ok=True)
 np.savez_compressed(a.output / 'pause_block.npz',
                     recording_ids=np.array([r['recording_id'] for r in rows]),
                     columns=np.array(COLUMNS), block=block.astype(np.float32))
 (a.output / 'pauses.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
 finite = int(np.isfinite(block[:, 0]).sum())
 print(f"utterances {len(rows)}  with features {finite}  not alignable {len(skipped)}")
 print(f"written: {a.output / 'pause_block.npz'} and {a.output / 'pauses.json'}")


if __name__ == '__main__':
 main()
