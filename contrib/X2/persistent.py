"""Build the three encoders once per process and reuse them, for our own passes.

The release builds and discards each encoder inside every scoring call. The first
line of `UnifiedScorer.extract`'s docstring says why: "One encoder resident at a
time. No downloads and no transcription fallback." That is a deliberate choice
for an application scoring one recording in 8 GB, and this module undoes it, for
our passes only and never for a figure about the application.

What it trades. The weights are 2.15 GiB for XEUS, 1.18 for XLS-R and 2.14 for
PhoneticXeus, so holding all three resident costs about 5.47 GiB that the
release never holds at once. The release's measured peak is 5.1 GiB at 15 s and
7.6 at 120 s with one encoder resident, so the persistent path raises the floor
by roughly the weights of the two encoders that would otherwise be absent. On
the corpus, where the median recording is 3.53 s and activations are small, that
is a peak of about 6 GiB and it fits. On a 120 second recording it is not
expected to fit at all, and that is measured rather than assumed before any pass
uses it.

What it must not change. The features, bit for bit. The encoders are frozen and
in eval mode, so a second forward through the same instance should give the same
output as a forward through a fresh one, and `install` exists to let that be
proved rather than argued. The proof is in `check_identity`, over twenty fixed
recordings and every block, and a pass using this path re-checks one recording
in every two hundred and refuses if it ever differs.

Why reuse works at all, mechanically. `extract` holds its own reference and does
`del model; gc.collect()` at the end of each block, which drops that reference
and nothing more. While this module holds another reference the instance
survives, so no edit to the release is needed and the same run-time patching the
other options use is enough.
"""
import gc

WEIGHTS_GIB = {'xeus': 2.15, 'xlsr': 1.18, 'phoneticxeus': 2.14}
CHECK_EVERY = 200


def install():
 """Cache the encoders across calls. Returns the record and a close function."""
 import pronunciation.encoders as encoders
 import pronunciation.fusion as fusion
 import pronunciation.phonetic as phonetic

 original_build = encoders.build_encoder
 if original_build is not fusion.build_encoder:
  raise ValueError('the two bindings of build_encoder already differ, so one of '
                   'them is someone else\'s patch and wrapping both would nest it')
 original_phonetic = phonetic.PhoneticXeus
 kept = {}
 state = {'builds_avoided': 0, 'builds_done': 0, 'encoders_held': kept,
          'phonetic_builds_avoided': 0, 'phonetic_builds_done': 0}

 def key_of(cfg):
  # Everything the release's own checks treat as part of the encoder's identity.
  return (getattr(cfg, 'name', None), str(getattr(cfg, 'directory', '')),
          getattr(cfg, 'layer', None), getattr(cfg, 'sample_rate', None))

 def build_encoder(cfg, *args, **kwargs):
  key = key_of(cfg)
  if key in kept:
   state['builds_avoided'] += 1
   return kept[key]
  state['builds_done'] += 1
  kept[key] = original_build(cfg, *args, **kwargs)
  return kept[key]

 held_phonetic = {}

 def phonetic_factory(directory, *args, **kwargs):
  key = str(directory)
  if key in held_phonetic:
   state['phonetic_builds_avoided'] += 1
   return held_phonetic[key]
  state['phonetic_builds_done'] += 1
  held_phonetic[key] = original_phonetic(directory, *args, **kwargs)
  return held_phonetic[key]

 encoders.build_encoder = build_encoder
 fusion.build_encoder = build_encoder
 phonetic.PhoneticXeus = phonetic_factory

 def close():
  encoders.build_encoder = original_build
  fusion.build_encoder = original_build
  phonetic.PhoneticXeus = original_phonetic
  if not state['builds_done'] and not state['phonetic_builds_done']:
   raise ValueError('no encoder was built through this path, so nothing was held '
                    'and a pass labelled persistent was not one')
  if not state['builds_avoided'] and not state['phonetic_builds_avoided']:
   raise ValueError(
       f"every build went through, {state['builds_done']} of them, and none was "
       f'avoided. Either only one recording was processed, in which case there '
       f'was nothing to reuse, or the cache key is distinguishing instances the '
       f'release treats as the same encoder.')
  held = {'encoders': len(kept), 'phonetic': len(held_phonetic)}
  kept.clear()
  held_phonetic.clear()
  gc.collect()
  return dict(state, held_at_the_end=held,
              weights_held_gib=sum(WEIGHTS_GIB.values()))

 return state, close


def countable(state):
 """A receipt a json file can hold: a set becomes its size."""
 if state is None:
  return None
 return {key: (len(value) if isinstance(value, (set, frozenset)) else value)
         for key, value in state.items()}


def hashing_problem(stats):
 """What is wrong with the stats of the hashing cache, or nothing.

 A flag that did nothing would make the proof say the pair of deviations is
 harmless on the strength of one of them, so the stats are read rather than
 trusted: the cache has to be on, it has to have been asked, and it has to have
 hashed something.
 """
 if not stats.get('enabled'):
  return (f'the test path was given the hashing cache and its stats say it is '
          f'off: {stats}')
 if not stats.get('calls'):
  return (f'the hashing cache was never asked for a digest, {stats}, so the '
          f'test path did not carry the second deviation and this proof would '
          f'say the pair is harmless on the strength of one of them')
 if not stats.get('misses') or not stats.get('bytes'):
  return (f'the hashing cache answered {stats.get("calls")} times and hashed '
          f'nothing, {stats}, so it was answering from a cache it never filled')
 return None


def check_identity(extract_one, scorer, rows, resources, log=print, option=None,
                   touched_field=None, hash_once_on_the_test_path=None):
 """The same recordings through both paths, compared bit for bit per block.

 The release path first, with this module not installed, then the persistent
 path. Returns the comparison and raises on any difference, because a pass that
 uses this path rests on it.

 `option` installs one of the options of this module, in the shape of the
 installers of the pass runner: a callable returning a handle with `remove` and
 a record. It is installed once for each path and removed after it, because a
 pass of either path installs it once, and the record of each end is returned.

 `hash_once_on_the_test_path` is the second deviation a pass carries. A pass
 runs `--persistent --verify-once`, so the thing to prove is that pair against
 the release path, and the flag belongs on the test side alone: the reference
 has to verify its assets the way the release does or it is not the reference.
 It is a callable returning the stats dict of `extract_option.verify_once`, and
 the stats are refused when they show the cache never ran, because a flag that
 did nothing would make this proof say the pair is harmless on the strength of
 half of it.

 Why the option matters here. The identity of this path was proved for the
 release path alone. The options act where the encoder is built: A1 sets a flag
 per instance and A3 replaces layers in the instance it is given. Building once
 and reusing changes how often that happens, and whether it still happens at
 all, so the proof has to be made again for each option that will use this
 path. That was required on 18 November 2026, and it is right: an
 option whose remedy fires once on a held encoder and once per utterance on a
 fresh one is two different options until the features say otherwise.

 The comparison is in float64, which is the dtype the release emits: it
 concatenates the pooled blocks, which are float32, with the phone
 diagnostics, which are float64, so numpy promotes the vector. An earlier form
 of this function compared in float32 and a difference in the last bits of the
 wider blocks would have passed it.
 """
 import numpy as np
 receipts = {}
 problems = []

 def walk(into):
  for row in rows:
   vector, _ = extract_one(scorer, row['audio_path'], row['reference_text'],
                           resources)
   into[row['recording_id']] = np.asarray(vector, dtype=np.float64).ravel()

 release = {}
 handle = state = None
 if option is not None:
  handle, state = option()
 try:
  walk(release)
 finally:
  if handle is not None:
   handle.remove()
   receipts['per_call'] = countable(state)
 log(f'the release path gave {len(release)} vectors of '
     f'{len(next(iter(release.values())))} features')

 handle = state = None
 if option is not None:
  handle, state = option()
 hashing = None
 if hash_once_on_the_test_path is not None:
  hashing = hash_once_on_the_test_path()
 held, close = install()
 try:
  persistent = {}
  walk(persistent)
 finally:
  record = close()
  if handle is not None:
   handle.remove()
   receipts['persistent'] = countable(state)
 if hashing is not None:
  receipts['verify_once_on_the_test_path'] = dict(hashing)
  trouble = hashing_problem(hashing)
  if trouble:
   problems.append(trouble)
  else:
   log(f"the test path hashed {hashing['misses']} assets once over "
       f"{hashing['calls']} verifications, {hashing['bytes'] / 2**30:.3f} GiB")
 log(f"the persistent path avoided {record['builds_avoided']} encoder builds and "
     f"{record['phonetic_builds_avoided']} phonetic builds")

 widths, start = [], 0
 for name in scorer.blocks:
  widths.append((name, start, start + scorer.widths[name]))
  start += scorer.widths[name]
 if start != scorer.width:
  raise ValueError(f'the blocks sum to {start} and the scorer is {scorer.width} '
                   f'wide, so a per-block figure would name the wrong encoder')

 by_block = {name: {'width': stop - begin, 'max_abs_difference': 0.0,
                    'recordings_that_differ': 0}
             for name, begin, stop in widths}
 differing = []
 for recording_id, mine in persistent.items():
  theirs = release[recording_id]
  if mine.shape != theirs.shape:
   raise ValueError(f'{recording_id} came out {mine.shape} through one path and '
                    f'{theirs.shape} through the other')
  for name, begin, stop in widths:
   gap = float(np.abs(mine[begin:stop].astype(np.float64)
                      - theirs[begin:stop].astype(np.float64)).max())
   row = by_block[name]
   row['max_abs_difference'] = max(row['max_abs_difference'], gap)
   if gap > 0:
    row['recordings_that_differ'] += 1
  if mine.tobytes() != theirs.tobytes():
   differing.append(recording_id)

 # A comparison that cannot fail proves nothing: one flipped bit has to show.
 probe = next(iter(persistent.values())).copy()
 probe[0] = np.nextafter(probe[0], np.float32(np.inf))
 if probe.tobytes() == next(iter(persistent.values())).tobytes():
  raise ValueError('the comparison does not see a one-bit change, so a verdict '
                   'of identical from it would mean nothing')

 out = {'recordings': len(rows), 'recording_ids': sorted(persistent),
        'identical': not differing, 'recordings_that_differ': differing,
        'by_block': by_block, 'persistent_record': record,
        'one_bit_probe_detected': True,
        'option_receipts': receipts or None}

 # How often the option acted, per encoder build. The two paths cannot agree on
 # the total: one builds three encoders and the other builds three per
 # utterance, so an option that acts at the build acts once here and sixty
 # times there. What has to agree is the figure per build, and the number of
 # build calls comes from the persistent record itself, since a build it
 # avoided is a build the other path performed.
 if touched_field and receipts.get('per_call') and receipts.get('persistent'):
  builds_held = record['builds_done'] + record['phonetic_builds_done']
  build_calls = (builds_held + record['builds_avoided']
                 + record['phonetic_builds_avoided'])
  per_call = receipts['per_call'].get(touched_field)
  held = receipts['persistent'].get(touched_field)
  if per_call is None or held is None:
   raise ValueError(f'{touched_field} is not in the record of both paths, so '
                    f'the figure per build cannot be compared: '
                    f'{sorted(receipts["per_call"])} and '
                    f'{sorted(receipts["persistent"])}')
  if not build_calls or not builds_held:
   raise ValueError(f'the persistent record gives {build_calls} build calls and '
                    f'{builds_held} builds held, so the figure per build cannot '
                    f'be formed')
  one = per_call / build_calls
  other = held / builds_held
  out['touched_per_build'] = {
      'field': touched_field, 'per_call_total': per_call,
      'persistent_total': held, 'build_calls': build_calls,
      'builds_held': builds_held, 'per_call_per_build': one,
      'persistent_per_build': other, 'agree': abs(one - other) < 1e-9}
  log(f'{touched_field}: {per_call} over {build_calls} builds by call, '
      f'{held} over {builds_held} held, which is {one:.3f} against {other:.3f} '
      f'per build')
  if abs(one - other) >= 1e-9:
   problems.append(
       f'the option acted {one:.3f} times per encoder build through the call '
       f'path and {other:.3f} times through the persistent one. The features '
       f'may still agree, but the option is not the same option on the two '
       f'paths and a pass labelled with it would be labelled wrongly.')
 if differing:
  problems.append(
      f'{len(differing)} of {len(rows)} recordings differ between the release '
      f'path and the persistent one: {differing[:5]}. Per block, the largest '
      f'differences are '
      f'{ {k: v["max_abs_difference"] for k, v in by_block.items()} }. No pass '
      f'may use the persistent path until this is nil.')
 # The problems are returned and not raised. Both passes have already run, and
 # the first form of this raised here and threw the whole comparison away: the
 # per-build figures disagreed for A1, the file was never written, and the
 # per-block differences the twenty recordings had just produced were lost with
 # it. The caller writes the report and then refuses, so a run that fails still
 # leaves behind what it measured.
 out['problems'] = problems
 out['passes'] = not problems
 if problems:
  for problem in problems:
   log(f'PROBLEM: {problem}')
 else:
  log(f'identical on all {len(rows)} recordings and all {len(widths)} blocks')
 return out
