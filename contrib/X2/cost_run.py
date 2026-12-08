#!/usr/bin/env python3
"""X2. The cost of one option on the fixed recordings, from 15 to 120 seconds.

Peak resident memory, time per minute of audio and disk footprint, measured
with the code in `options.py`, which is the code the memory module used.

The recordings are the fixed ones that the memory module built, so a cost
figure here is comparable with the figures that module published. Their sha256
values are recorded in its `recordings.json`, and this script verifies every
file against that record before measuring anything. A cost measured on a
different waveform than the one the record names would be a number without a
subject, so a mismatch refuses rather than warns.

Each option runs in its own process, which the driver arranges, because the
peak of a process that already loaded another option is not the peak of this
one. That code resets the peak before the measured work for the same reason.

Nothing here chooses anything. The profile is chosen by the worst group on
training predictions, elsewhere.
"""
import argparse, hashlib, json, sys, os, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import host                                                       # noqa: E402
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech'), str(HERE)]
import machine
import options as O                                                          # noqa: E402

WEIGHTS = ('xeus', 'phoneticxeus', 'xlsr-300m')
# What the protocol names. A measured set smaller than this has to say why, in
# the artifact, or nothing is written.
PROTOCOL_SECONDS = (15, 30, 45, 60, 90, 120)


def digest(path, chunk=1 << 20):
 h = hashlib.sha256()
 with Path(path).open('rb') as f:
  while True:
   block = f.read(chunk)
   if not block:
    break
   h.update(block)
 return h.hexdigest()


def verify_recordings(directory, record):
 """Every wav against the sha256 the memory module recorded. Refuses on a gap."""
 wanted = {int(r['seconds']): r for r in record['recordings']}
 checked = {}
 for seconds, entry in sorted(wanted.items()):
  path = Path(directory) / f'so-{seconds:03d}s.wav'
  if not path.exists():
   raise FileNotFoundError(
       f'{path} is missing. Rebuild the fixed recordings with the memory module '
       f'make_recordings.py before measuring cost, so the figures stay comparable.')
  got = digest(path)
  if got != entry['wav_sha256']:
   raise ValueError(f'{path} has sha256 {got}, while the record names '
                    f"{entry['wav_sha256']}. A cost measured on another waveform "
                    f'would not be comparable with the published figures.')
  checked[seconds] = {'path': str(path), 'sha256': got, 'samples': int(entry['samples']),
                      'frames': int(entry['frames'])}
 return checked


def install_option(option):
 """Turns an option on for the encoders this process will build, inside it.

 The dead end this replaces took a mapping of already built encoders and
 patched them. The release call builds and discards the three encoders inside
 `extract`, once per utterance, so at the moment an option would be applied
 there is nothing to patch. That function was also never called from `main`,
 so a run asked for A1 or A3 measured the unmodified release and wrote a file
 that differed from A0 only by a label.

 The installers of `extract_option.py` are used instead of a second mechanism.
 They register global forward pre-hooks, which reach modules built later, and
 they are the same ones that produced the features, so a cost figure and a
 feature figure describe the same intervention.

 Returns the handle, the mutable record the installer keeps, and a function
 that reads how much of the option has been applied so far.
 """
 if option == 'A0':
  class Nothing:
   def remove(self):
    return None
  return Nothing(), {'option': 'A0', 'changed': 'nothing'}, lambda: None
 import extract_option as E
 installers = {'A1': E.install_a1, 'A3': E.install_a3}
 if option not in installers:
  raise ValueError(f'{option} is not applied by this script. '
                   f'Only A0 and {sorted(installers)} are.')
 handle, seen = installers[option]()
 field = {'A1': 'patched', 'A3': 'layers_replaced'}[option]
 return handle, seen, lambda: int(seen[field])


def install_e1_with_guard(install_the_hook=True):
 """The release hook of this branch, plus a counter that proves it ran.

 Returns the two handles and the record. The record counts attention modules
 that still held a tensor in `attn` after the release hook had its turn, which
 has to be zero. The modules live only inside an extract call, so the count is
 taken during the pass rather than after it.

 With `install_the_hook` false the counter is registered on its own, which is
 the arm without E1. The counter is what makes that arm provable instead of
 asserted, and `check_e1` below reads it differently for each arm.
 """
 import torch
 from pronunciation.inference_memory import (install, ATTENTION_MODULES as E1_MODULES,
                                             ATTENTION_CLASSES as E1_CLASSES)
 e1 = install() if install_the_hook else None
 seen = {'attention_forwards': 0, 'retained_after_e1': 0,
         'hook': 'installed' if install_the_hook else 'not installed'}

 def counter(module, inputs, output):
  # `inputs` and `output` are required by the hook signature and unused here.
  if (type(module).__module__ in E1_MODULES
          and type(module).__name__ in E1_CLASSES):
   seen['attention_forwards'] += 1
   if isinstance(getattr(module, 'attn', None), torch.Tensor):
    seen['retained_after_e1'] += 1
  return None

 guard = torch.nn.modules.module.register_module_forward_hook(counter)
 return e1, guard, seen


def check_e1(seen, where, option='A0'):
 """Raises if the arm the run claims is not the arm it measured.

 Both arms need the same first refusal: no attention module ran at all means
 the counter observed nothing and can say nothing about either arm.

 With the hook installed, a retained map is a contradiction, because that is
 what the hook releases.

 Without the hook, a retained map is what proves the hook is really absent, so
 zero retained is the suspicious reading and not the clean one. The exception is
 an option that stops the maps from being materialized in the first place: A1
 sends the attention through the scaled dot product path, which never builds the
 map, so A1 without the hook reads zero retained and that zero is the finding
 rather than a defect. Any other option reading zero retained without the hook
 is a run whose arm is not what it says, and the sign that the hook was
 installed after all.
 """
 if seen['attention_forwards'] == 0:
  raise ValueError(
      f'no attention module ran during {where}, so the E1 guard observed nothing '
      f'and cannot say whether the hook works. Either the module paths of this '
      f'build are not the ones E1 accepts, or no encoder was reached.')
 if seen['hook'] == 'installed':
  if seen['retained_after_e1']:
   raise ValueError(
       f"{seen['retained_after_e1']} of {seen['attention_forwards']} attention "
       f'modules still held a retained map after the release hook during {where}. '
       f'The protocol calls this the release with E1 applied, and it is not.')
  return {'attention_forwards': seen['attention_forwards'], 'retained_after_e1': 0,
          'e1_active': True}
 if not seen['retained_after_e1'] and option != 'A1':
  raise ValueError(
      f'{where} ran without the release hook and not one of the '
      f"{seen['attention_forwards']} attention modules held a retained map. "
      f'Without the hook the maps are what stay behind, so this arm measured '
      f'something else, and the likeliest cause is that the hook was installed. '
      f'Only A1 may read zero here, because it never materializes the map.')
 return {'attention_forwards': seen['attention_forwards'],
         'retained_after_e1': seen['retained_after_e1'],
         'e1_active': False,
         'maps_were_there_to_retain': bool(seen['retained_after_e1'])}


def self_check():
 """The six readings of check_e1, each one able to fail.

 This runner had no self check, because it is a runner and its figures come
 from the machine. The arm logic is different: it decides which of two arms a
 file is allowed to claim, from counters alone, and that is arithmetic that can
 be tested without a model and therefore has to be.
 """
 cases = []

 def should_pass(name, seen, option, expect_active, expect_retained):
  got = check_e1(seen, name, option)
  if got['e1_active'] is not expect_active:
   raise AssertionError(f'{name}: e1_active {got["e1_active"]}, '
                        f'expected {expect_active}')
  if got['retained_after_e1'] != expect_retained:
   raise AssertionError(f'{name}: retained {got["retained_after_e1"]}, '
                        f'expected {expect_retained}')
  cases.append(f'{name}: accepted, as it should be')

 def should_raise(name, seen, option, because):
  try:
   check_e1(seen, name, option)
  except ValueError as why:
   if because not in str(why):
    raise AssertionError(f'{name}: refused for the wrong reason: {why}')
   cases.append(f'{name}: refused, {because}')
   return
  raise AssertionError(f'{name}: accepted, and it must not be')

 installed = {'hook': 'installed'}
 absent = {'hook': 'not installed'}

 should_pass('the hook installed and nothing retained',
             dict(installed, attention_forwards=38, retained_after_e1=0),
             'A0', True, 0)
 should_raise('the hook installed and a map retained',
              dict(installed, attention_forwards=38, retained_after_e1=7),
              'A0', 'and it is not')
 should_pass('no hook and the maps retained, which is A0 without E1',
             dict(absent, attention_forwards=38, retained_after_e1=38),
             'A0', False, 38)
 should_raise('no hook, A0, and nothing retained',
              dict(absent, attention_forwards=38, retained_after_e1=0),
              'A0', 'Only A1 may read zero here')
 should_pass('no hook, A1, and nothing retained, which is the finding',
             dict(absent, attention_forwards=38, retained_after_e1=0),
             'A1', False, 0)
 should_raise('no attention ran at all, with the hook',
              dict(installed, attention_forwards=0, retained_after_e1=0),
              'A0', 'observed nothing')
 should_raise('no attention ran at all, without the hook',
              dict(absent, attention_forwards=0, retained_after_e1=0),
              'A1', 'observed nothing')

 # A fixture that cannot tell two behaviours apart is not testing either, so
 # the same counters are read in both arms above and give opposite verdicts:
 # 38 forwards with 0 retained is accepted under A0 with the hook and refused
 # under A0 without it, and the only thing that differs is the arm.
 for line in cases:
  print(' ', line)
 print(f'{len(cases)} readings of check_e1, all as written')
 return 0


def main():
 if '--self-check' in sys.argv:
  return self_check()
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--blocks', type=Path, default=HERE / 'results',
                 help='the directory whose committed host blocks a figure is filed '
                      'under. The run refuses if none of them is this machine.')
 ap.add_argument('--option', required=True)
 ap.add_argument('--recordings', type=Path, required=True)
 ap.add_argument('--record', type=Path, required=True,
                 help="recordings.json of the memory module, which carries the sha256 values")
 ap.add_argument('--resources', type=Path, required=True)
 ap.add_argument('--output', type=Path, required=True)
 ap.add_argument('--seconds', type=int, nargs='+', default=[15, 30, 45, 60, 90, 120])
 ap.add_argument('--threads', type=int, default=4)
 ap.add_argument('--extractor', type=Path, default=ROOT / 'configs/extractor.json',
                 help='the same file whose hash the test module records')
 ap.add_argument('--no-warmup', action='store_true',
                 help='measure the first duration with the weights cold, which is a '
                      'property of the measurement order and not of the option')
 ap.add_argument('--no-e1', action='store_true',
                 help='measure without the release hook of this branch. The '
                      'protocol defines A0 as the release with E1 applied, so a '
                      'file from this arm is not A0 and says so in its own arm '
                      'field. It exists because the arm the other measurement is '
                      'compared against was assembled by hand and had no runner, '
                      'which cost-without-e1.json records and A1-A3-SUPERSEDED.md '
                      'asks to redo')
 ap.add_argument('--trim-between-phases', action='store_true',
                 help='call malloc_trim at every phase boundary, without probing '
                      'the high-water mark, so the figure stays the peak of the '
                      'whole call')
 ap.add_argument('--replicate', default='',
                 help='a label for this measurement, when the same duration is '
                      'measured more than once in separate processes')
 ap.add_argument('--reason-for-missing', default='',
                 help='why a duration the protocol names is not measured here')
 a = ap.parse_args()

 if a.option not in O.OPTIONS:
  raise ValueError(f'{a.option} is not an option of this module')
 spec = O.OPTIONS[a.option]

 # Judged before the thirty seconds of hashing and model building, so a dirty
 # machine costs nothing rather than costing the setup of a run it will refuse.
 machine.refuse_if_our_work_is_running('cost_run of ' + a.option)
 machine.refuse_unless_clean(f'{a.option} at {a.seconds} s')

 record = json.loads(a.record.read_text())
 checked = verify_recordings(a.recordings, record)
 print(f"{len(checked)} recordings verified against the record", flush=True)

 import torch
 torch.set_num_threads(a.threads)
 torch.set_num_interop_threads(a.threads)

 handle, seen, applied = install_option(a.option)
 e1_handle, e1_guard, e1_seen = install_e1_with_guard(not a.no_e1)
 trimmer = None
 if a.trim_between_phases:
  import phase_peaks
  _, trimmer = phase_peaks.trim_between_phases()

 # The release scorer leaves __new__ instances without the fields extract
 # reads, which is why build_scorer exists and why its docstring says so. This
 # script built one that way and then measured the AttributeError, on every
 # duration of every option, so no cost figure has ever come out of it. The
 # build is a JSON read and is outside the measured work. The model load is
 # not: the release builds and discards the three encoders inside each call, so
 # it lands in the fixed part of every duration, which is where the projection
 # reads it from.
 import extract_option as E
 build_started = time.perf_counter()
 scorer, extractor_meta = E.build_scorer(a.extractor)
 build_seconds = time.perf_counter() - build_started
 print(f'scorer built from {a.extractor.name}, blocks {scorer.blocks}, '
       f'width {scorer.width}, in {build_seconds:.3f} s', flush=True)

 report = {'schema_version': 'x2-cost-v1', 'option': a.option,
           'title': spec.title, 'mechanism': spec.mechanism, 'device': spec.device,
           'recordings_verified': checked, 'environment': O.environment(),
           'weights_footprint': O.disk_footprint([a.resources / w for w in WEIGHTS]),
           'applied': seen, 'e1': None,
           'scorer': {'extractor': str(a.extractor),
                      'extractor_sha256': hashlib.sha256(
                          Path(a.extractor).read_bytes()).hexdigest(),
                      'blocks': list(scorer.blocks), 'width': int(scorer.width),
                      'build_seconds': build_seconds,
                      'build_is_outside_the_measured_work': True,
                      'model_load_is_inside_each_call': True},
           'runs': []}

 # The release call re-reads 7.6 GiB of weights per call, so the first measured
 # duration of each option pays for filling the page cache and the rest do not.
 # Uncorrected, A0 spent 61.2 s on its 15 s recording and 48.8 s on its 30 s
 # one, and A1 spent 121.4 s against 44.5 s, which is a measurement order
 # showing up as an option difference. One discarded call before the loop
 # removes it, and the report says it happened.
 report['warmup'] = {'done': not a.no_warmup}
 if not a.no_warmup:
  first = min(checked)
  warm_wav = Path(checked[first]['path'])
  warm_text = warm_wav.with_suffix('.txt').read_text().strip()
  warm_started = time.perf_counter()
  E.extract_one(scorer, warm_wav, warm_text, a.resources)
  report['warmup'] = {'done': True, 'seconds': time.perf_counter() - warm_started,
                      'on_duration_s': first, 'discarded': True,
                      'why': 'the weights are read from disk once per call, so without '
                             'this the first measured duration carries the cost of '
                             'filling the page cache'}
  print(f"warmed up on the {first} s recording in "
        f"{report['warmup']['seconds']:.1f} s, discarded", flush=True)

 for seconds in a.seconds:
  if seconds not in checked:
   raise ValueError(f'{seconds} s is not among the verified recordings')
  wav = Path(checked[seconds]['path'])
  text = wav.with_suffix('.txt').read_text().strip()
  before_run = applied()
  # The machine has to be clean before the measurement, not after it. A peak of
  # 7 to 8 GiB drives MemAvailable below any floor while it runs, so the end
  # reading is recorded and never refuses.
  started_clean = machine.refuse_unless_clean(f'{a.option} at {seconds} s')

  def work():
   return E.extract_one(scorer, wav, text, a.resources)

  try:
   (vector, status), cost = O.measure(work, audio_seconds=seconds,
                                      label=f'{a.option} at {seconds} s')
   cost['vector_width'] = int(np.asarray(vector).size)
   cost['status'] = {k: v for k, v in status.items() if not hasattr(v, 'shape')} \
       if hasattr(status, 'items') else str(status)
   cost['vector_sha256'] = hashlib.sha256(np.asarray(vector).tobytes()).hexdigest()
   cost['machine_before'] = started_clean
   cost['machine_after'] = machine.conditions()
   now = applied()
   if now is not None:
    cost['option_touched_here'] = now - (before_run or 0)
    cost['option_touched_so_far'] = now
    if now <= 0:
     raise ValueError(
         f'{a.option} touched nothing during the {seconds} s run, so this figure '
         f'would be the unmodified release under another name. The option has to '
         f'be applied inside the measured process, not around it.')
   report['runs'].append(cost)
   print(f"{a.option} {seconds:3d} s  peak {cost['peak_resident_gib']:.3f} GiB  "
         f"{cost['seconds']:.1f} s  {cost['seconds_per_minute_of_audio']:.1f} s per minute",
         flush=True)
  except Exception as exc:
   report['runs'].append({'label': f'{a.option} at {seconds} s', 'failed': repr(exc)})
   print(f"{a.option} {seconds:3d} s  FAILED {exc!r}", flush=True)
   break

 # A run that produces no row is a failure, not an empty result. A smoke run of
 # the segment module once reported the utterances it had handled and wrote a
 # file whose row list was empty, and nothing in it complained.
 handle.remove()
 e1_guard.remove()
 if e1_handle is not None:
  e1_handle.remove()
 report['trim_between_phases'] = bool(a.trim_between_phases)
 # The arm names the option, not only the base. This field used to read "the
 # release with E1 applied" on every ladder of every option, which is true of
 # the base and says nothing about what was measured, so a reader of
 # cost-A1.json was told the file was A0 by the one field named after the arm.
 # option, applied and mechanism always carried the truth. The field that
 # invited the wrong reading is the one that had to change.
 base = ('the release with E1 applied' if not a.no_e1 else
         'without the release hook, so this file is not the protocol arm')
 report['arm'] = ('%s, on %s' % (spec.title, base) if a.option != 'A0'
                  else base)
 report['e1_installed'] = not a.no_e1
 report['replicate'] = a.replicate
 if trimmer is not None:
  report['trim'] = trimmer()
 completed = [r for r in report['runs'] if 'failed' not in r]
 if completed:
  report['e1'] = check_e1(e1_seen, f'the cost run of {a.option}', a.option)
 if not completed:
  failures = [r.get('failed') for r in report['runs']]
  raise ValueError(
      f'no duration completed for {a.option}, so there is no cost to report. '
      f'The runs list is not empty, it holds {len(report["runs"])} failures: '
      f'{failures[:2]}. An earlier version of this check tested whether the list '
      f'was empty, which a list of failures passes, and A0 wrote a cost file '
      f'holding no measurement at all and exited zero.')
 report['durations_completed'] = len(completed)
 report['protocol_durations'] = list(PROTOCOL_SECONDS)
 measured = sorted(int(r['audio_seconds']) for r in completed)
 missing = [s for s in PROTOCOL_SECONDS if s not in measured]
 if missing and not a.reason_for_missing:
  raise ValueError(
      f'the protocol names {list(PROTOCOL_SECONDS)} and this run measured {measured}. '
      f'Pass --reason-for-missing so the artifact carries why {missing} are absent. '
      f'A cost file that quietly covers four of six durations reads as the protocol '
      f'measurement and is not one.')
 report['durations_missing'] = {'durations': missing,
                                'reason': a.reason_for_missing or None}
 if a.option != 'A0' and not applied():
  raise ValueError(f'{a.option} never touched the model, so these figures belong '
                   f'to the unmodified release and must not be published as '
                   f'{a.option}')
 # The host guard, which this runner did not have. host.py has refused a result
 # filed under a block that is not the measuring machine since 1 December 2026,
 # and persistent_timing.py and a GPU timing pass elsewhere both call it, but
 # this file never did. So the one measurement the guard exists for, the cost
 # ladder, was the one it did not cover, and a note of this project claimed the
 # order was mechanical and did not depend on remembering. It did.
 #
 # It runs after the measurement and before the file is written, on purpose: a
 # refusal here costs the time of a run, and a refusal before the run would cost
 # the same time later when the figure turned out to be unfilable.
 facts, host_block = host.committed_block(a.blocks)
 report['host_block'] = host_block
 report['host_digest'] = facts['digest']
 a.output.mkdir(parents=True, exist_ok=True)
 # The name carries the arm and the replicate, because a replicate that
 # overwrites the file of the one before it is not a replicate.
 name = (f'cost-{a.option}'
         + ('-trim' if a.trim_between_phases else '')
         + (f'-{a.replicate}' if a.replicate else '') + '.json')
 target = a.output / name
 if target.exists():
  raise ValueError(f'{target} already exists. Measuring over it would destroy a '
                   f'replicate, so the run refuses rather than overwrite.')
 target.write_text(
     json.dumps(report, indent=1, sort_keys=True, default=str) + '\n')
 print(f'\nwritten: {target}')


if __name__ == '__main__':
 main()
