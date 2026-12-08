"""Arm A5: fixed windows with exact aggregation, as a run-time installation.

PROTOCOL.md line 58 fixes the arm: fixed windows of 5, 10 and 20 s with exact
aggregation, carrying the count, the sum and the sum of squares so the pooled
mean and standard deviation are exact rather than approximated, and the heads
refitted. This module is the extraction side of it. The refit goes through
refit.py, unchanged.

Nothing in the release is edited. The encoders the release builds are wrapped at
run time, by the same mechanism the other arms use, so that a figure measured
here and a figure measured there describe the same intervention.

Two things about the arithmetic, both measured rather than assumed.

The release pools in two passes over the frames: a mean, then the centred sum of
squares, with an epsilon of 1e-5 inside the square root. Pooling the windows'
pooled statistics would be an approximation, which is why the protocol asks for
the count, the sum and the sum of squares. Concatenating the windows' output
frames and letting the release pool them once is not an approximation at all,
and it is the release's own arithmetic, so that is what produces the features
here. The accumulator the protocol names runs beside it in float64 and the two
are compared on every block of every utterance. A disagreement beyond the
tolerance stops the run. This also gives the arm its control: with a window
longer than the recording there is one window, the concatenation is the original
sequence, and the features are the release's bit for bit.

Windowing loses frames at every boundary, and that is a property of the arm and
not of this code. A window of n samples yields (n - 400) // 320 + 1 frames, so k
windows yield fewer frames than one pass over the same audio. The count is
reported for every utterance, because a saving bought by dropping frames has to
be read next to how many were dropped.
"""
import json
from dataclasses import replace


# Relative to the magnitude of the values, not absolute. The two aggregations
# differ by float32 cancellation over the frames, so the gap scales with the
# values: the xlsr block reaches 138 in magnitude where the synthetic case this
# tolerance was first set on reached 4. An absolute 1e-4 stopped three correct
# runs at 994 frames, where the gap was 1.78e-4, which is 1.3e-6 of the scale
# and about nine float32 ulps. For a sum of n terms the error grows like
# sqrt(n) * eps * scale, which at 994 frames and eps of 1.2e-7 is 3.8e-6 of the
# scale, so 1e-5 leaves room for that and still catches an error of one part in
# a hundred thousand.
TOLERANCE = 1e-5
MIN_SAMPLES = 400
STRIDE = 320


def frames_for(samples, receptive=MIN_SAMPLES, stride=STRIDE):
 """Frames a window of this many samples yields.

 The defaults are the 25 ms window and 10 ms stride that both encoders of this
 branch use at 16 kHz, and they are what `cut` reasons with because it has to
 decide boundaries before any encoder exists. Where a block's own figures are
 available they are passed in, so a block with a different front end is counted
 by its own arithmetic and not by XEUS's.
 """
 if samples < receptive:
  return 0
 return (samples - receptive) // stride + 1


def cut(total, window_samples):
 """Window boundaries over `total` samples, as a list of (start, stop) pairs.

 The last window is merged into the one before it when it is too short to yield
 a frame, rather than dropped or padded. Dropping it would lose audio and
 padding it would invent some, and both would be silent. With one window the
 result is the whole recording, which is the case that has to reproduce the
 release.
 """
 if window_samples < MIN_SAMPLES:
  raise ValueError(f'a window of {window_samples} samples cannot yield a frame, '
                   f'which needs at least {MIN_SAMPLES}')
 bounds = []
 start = 0
 while start < total:
  stop = min(start + window_samples, total)
  bounds.append((start, stop))
  start = stop
 if len(bounds) > 1 and frames_for(bounds[-1][1] - bounds[-1][0]) == 0:
  last = bounds.pop()
  bounds[-1] = (bounds[-1][0], last[1])
 kept = sum(frames_for(b - a) for a, b in bounds)
 if kept <= 0:
  raise ValueError(f'the windowing of {total} samples kept no frame at all')
 return bounds


class Accumulator:
 """Count, sum and sum of squares in float64, the aggregation the protocol names."""

 def __init__(self):
  self.n = 0
  self.total = None
  self.squares = None

 def add(self, frames):
  import numpy as np
  x = np.asarray(frames, dtype=np.float64)
  if x.ndim != 2:
   raise ValueError(f'expected frames of shape (time, width), got {x.shape}')
  self.n += x.shape[0]
  self.total = x.sum(0) if self.total is None else self.total + x.sum(0)
  self.squares = (x * x).sum(0) if self.squares is None else self.squares + (x * x).sum(0)

 def pooled(self):
  """Mean and standard deviation, in the release's definition including epsilon."""
  import numpy as np
  if not self.n:
   raise ValueError('nothing was accumulated, so there is no pooled statistic')
  mean = self.total / self.n
  variance = self.squares / self.n - mean * mean
  # The subtraction can go a little below zero on constant features. Clipping at
  # zero is the only safe reading and it is recorded where it happens.
  negative = int((variance < 0).sum())
  variance = np.maximum(variance, 0.0)
  std = np.sqrt(variance + 1e-5)
  return np.concatenate([mean, std]), negative


def install(window_seconds, record=None):
 """Wrap the encoders the release builds so each sees one window at a time.

 Returns the record and a function that restores everything. The record carries
 the frame counts and the agreement between the two aggregations, so a caller
 can refuse a run whose arithmetic did not hold.
 """
 import numpy as np
 import torch
 import pronunciation.encoders as encoders
 import pronunciation.fusion as fusion
 import pronunciation.phonetic as phonetic
 from pronunciation.audio import batch_audio

 original_build = encoders.build_encoder
 if original_build is not fusion.build_encoder:
  raise ValueError('the two bindings of build_encoder already differ, so one of '
                   'them is someone else\'s patch and wrapping both would nest it')
 original_phonetic = phonetic.PhoneticXeus.forward

 state = {'window_seconds': float(window_seconds), 'blocks': {},
          'largest_disagreement': 0.0, 'negative_variances': 0,
          'calls': 0} if record is None else record
 state.setdefault('window_seconds', float(window_seconds))
 state.setdefault('blocks', {})
 state.setdefault('largest_disagreement', 0.0)
 state.setdefault('negative_variances', 0)
 state.setdefault('calls', 0)

 def windows_of(batch):
  n = int(batch.lengths[0])
  window_samples = int(round(state['window_seconds'] * batch.sample_rate))
  bounds = cut(n, window_samples)
  audio = batch.waveforms[0, :n]
  return bounds, [batch_audio([audio[a:b]], batch.sample_rate) for a, b in bounds]

 def note(label, bounds, kept, whole):
  entry = state['blocks'].setdefault(label, {})
  entry['windows'] = len(bounds)
  entry['frames_kept'] = int(kept)
  entry['frames_in_one_pass'] = int(whole)
  entry['frames_dropped'] = int(whole - kept)
  entry['share_dropped'] = (whole - kept) / whole if whole else None

 def pooled_pair(label, pieces, bounds, whole_frames):
  """Concatenate the windows and also accumulate, then compare the two."""
  acc = Accumulator()
  for piece in pieces:
   acc.add(piece)
  joined = np.concatenate(pieces, 0)
  n = joined.shape[0]
  # The release form, in the release's own precision. Computing it in float64
  # would hide the cancellation the comparison exists to report: the release
  # centres before squaring, the accumulator subtracts the square of the mean,
  # and in float32 the two differ in the last bits. A timing pass records the same
  # choice for the same reason.
  mean = joined.sum(0) / np.float32(n)
  centred = joined - mean
  std = np.sqrt((centred * centred).sum(0) / np.float32(n) + np.float32(1e-5))
  two_pass = np.concatenate([mean, std]).astype(np.float64)
  one_pass, negative = acc.pooled()
  gap = float(np.abs(one_pass - two_pass).max())
  scale = float(max(np.abs(two_pass).max(), 1.0))
  relative = gap / scale
  state['largest_disagreement'] = max(state['largest_disagreement'], gap)
  state['largest_relative_disagreement'] = max(
      state.get('largest_relative_disagreement', 0.0), relative)
  state['negative_variances'] += negative
  note(label, bounds, n, whole_frames)
  if relative > TOLERANCE:
   raise ValueError(
       f'the two aggregations of {label} differ by {gap:.3e} on values reaching '
       f'{scale:.3g}, which is {relative:.3e} of the scale, over the tolerance of '
       f'{TOLERANCE:.0e}. One concatenates the windows and pools once, the other '
       f'carries the count, the sum and the sum of squares. They are the same '
       f'quantity and they differ by float32 cancellation over the frames, so a '
       f'gap this large relative to the values is more than cancellation can '
       f'account for')
  return two_pass

 class Windowed:
  """One encoder, fed one window at a time, with the release's pooling after.

  The frames of the windows are concatenated and handed back as an ordinary
  FrameBatch, so the release's own `masked_pool` runs on them in its own
  arithmetic. That is what makes the one-window case reproduce the release bit
  for bit, which is the control this arm needs. The accumulator the protocol
  names runs alongside as a check and never as the published figure.
  """

  def __init__(self, inner, label):
   self.inner = inner
   self.label = label

  def eval(self):
   self.inner.eval()
   return self

  def __call__(self, batch):
   state['calls'] += 1
   bounds, pieces = windows_of(batch)
   frames, meta = [], None
   for piece in pieces:
    out = self.inner(piece)
    frames.append(out.frames[0, :int(out.lengths[0])])
    meta = meta or out
    del out
   # The reference count is recomputed with this block's own front end, now
   # that an output exists to read it from.
   whole = frames_for(int(batch.lengths[0]), meta.receptive_field_samples,
                      meta.stride_samples)
   pooled_pair(self.label, [f.numpy() for f in frames], bounds, whole)
   joined = torch.cat(frames, 0)[None]
   lengths = torch.tensor([joined.shape[1]], dtype=torch.long)
   mask = torch.arange(joined.shape[1])[None] < lengths[:, None]
   return encoders.FrameBatch(joined, lengths, mask, meta.sample_rate,
                              meta.stride_samples, meta.receptive_field_samples)

 def build_encoder(cfg, *args, **kwargs):
  inner = original_build(cfg, *args, **kwargs)
  label = str(getattr(cfg, 'directory', 'encoder')).rstrip('/').split('/')[-1]
  return Windowed(inner, label)

 def windowed_phonetic(self, batch):
  """PhoneticXeus over one window at a time, outputs concatenated.

  The release reads `frames` and `logits` off this output, pools the first and
  passes the second to `phone_evidence`. Both are concatenated here, so the
  release's own code runs on them unchanged. `tokens` and `token_ids` are
  recomputed from the concatenated logits rather than joined from the windows,
  because the collapse of repeats is not associative across a boundary and the
  quantity the release would compute is the one over the whole sequence.
  """
  state['calls'] += 1
  bounds, pieces = windows_of(batch)
  frames, logits, first = [], [], None
  for piece in pieces:
   out = original_phonetic(self, piece)[0]
   first = first or out
   frames.append(out.frames)
   logits.append(out.logits)
  joined_frames = torch.cat(frames, 0)
  joined_logits = torch.cat(logits, 0)
  whole = frames_for(int(batch.lengths[0]), MIN_SAMPLES, first.stride_samples)
  pooled_pair('phoneticxeus', [f.numpy() for f in frames], bounds, whole)
  ids = joined_logits.argmax(-1).unique_consecutive().tolist()
  ids = [i for i in ids if i != first.blank_id]
  tokens = [first.vocabulary[i] for i in ids]
  return [replace(first, frames=joined_frames, logits=joined_logits,
                  tokens=tokens, token_ids=ids)]

 # No patch of masked_pool. Both the plain blocks and PhoneticXeus hand back
 # concatenated frames, so the release pools them with its own code and its own
 # arithmetic, and one window reproduces the release exactly.
 encoders.build_encoder = build_encoder
 fusion.build_encoder = build_encoder
 phonetic.PhoneticXeus.forward = windowed_phonetic

 def close():
  encoders.build_encoder = original_build
  fusion.build_encoder = original_build
  phonetic.PhoneticXeus.forward = original_phonetic
  if not state['calls']:
   raise ValueError('no encoder was fed a window, so this run measured the '
                    'release and must not be published as A5')
  return state

 return state, close


def describe():
 return json.dumps({'arm': 'A5', 'windows_seconds': [5, 10, 20],
                    'tolerance': TOLERANCE,
                    'frames_per_window': 'floor((samples - 400) / 320) + 1'},
                   indent=1, sort_keys=True)
