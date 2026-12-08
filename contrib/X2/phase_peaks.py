#!/usr/bin/env python3
"""Which phase of one scoring call sets the peak.

The release call runs its blocks one at a time, as `fusion.extract` shows:
for each plain encoder it builds the model, runs it, pools, then deletes it and
collects, and afterwards it does the same for PhoneticXeus. So the peak of the
call belongs to one of those phases, or to what the process failed to give back
between them, and nothing in the cost figures says which.

This separates them the way the memory module separates the two phases of one
encoder: read the resident high-water mark at each boundary, record it against
the phase that just ended, and reset it so the next phase starts from the
current resident size rather than from the whole history of the process.

Two numbers per boundary. `hwm` is the high-water mark of the phase that just
ended, which is what sets the peak of the call. `rss` is what the process still
holds at that moment, after the delete and the collect, which is what the next
phase starts from. A phase whose hwm is modest while the rss before it is large
did not cause the peak, it inherited it, and the difference between the rss
after a phase and the rss before it is memory the phase did not give back.

The probes are wrappers on the two constructors, so they need no change to the
release source. A boundary that never fires is a refusal rather than a missing
row: a phase table with a hole reads as a measurement and is not one.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / 'speech') not in sys.path:
 sys.path[:0] = [str(ROOT), str(ROOT / 'speech')]
import options as O  # noqa: E402

STATUS = Path('/proc/self/status')


def read_rss_kb():
 """What the process holds right now.

 Not VmHWM. The first version of this module read the high-water mark for
 this column, immediately after resetting it, so every row came back as zero.
 The high-water mark answers which phase set the peak; the resident size
 answers what the previous phase did not give back, and they are different
 fields of the same file. The memory module reads both for the same reason.
 """
 for line in STATUS.read_text().splitlines():
  if line.startswith('VmRSS:'):
   return int(line.split()[1])
 raise RuntimeError('VmRSS is not in /proc/self/status, so the resident size '
                    'cannot be read and the retention column would be empty')


def install(expected, counters=None, trim=False):
 """Wrap the constructors and return the record plus a function to close it.

 `expected` names the phases in the order the release builds them, without
 PhoneticXeus, which is always last and is detected by its own constructor.
 """
 import pronunciation.encoders as encoders
 import pronunciation.fusion as fusion
 import pronunciation.phonetic as phonetic

 state = {'order': list(expected) + ['phoneticxeus'], 'index': 0,
          'phases': {}, 'boundaries': 0, 'closed': False}
 # Counters read at every boundary, so a figure can be attributed to a phase
 # rather than to the call. Each is a name and a callable returning an integer
 # that only grows. The per-phase value is the difference across the phase.
 counters = dict(counters or {})
 # `malloc_trim(0)` asks glibc to return free heap to the kernel. It is resolved
 # once, here, so a run asked for the trim arm fails at the start if the symbol
 # is not there rather than producing a table labelled as trimmed. A return of
 # zero is not a failure: it means glibc found nothing to give back, which is an
 # answer to the question and is counted separately.
 malloc_trim = None
 if trim:
  import ctypes
  libc = ctypes.CDLL('libc.so.6', use_errno=True)
  if not hasattr(libc, 'malloc_trim'):
   raise RuntimeError('this libc has no malloc_trim, so the trim arm cannot be '
                      'measured on this host and must not be labelled as if it were')
  malloc_trim = libc.malloc_trim
  malloc_trim.argtypes = [ctypes.c_size_t]
  malloc_trim.restype = ctypes.c_int
 state_trim = {'calls': 0, 'said_released': 0}
 # fusion.py line 8 does `from .encoders import build_encoder`, so the caller
 # holds its own binding and patching the encoders module alone never reaches
 # it, which is one boundary seen where there are three. close() refuses on
 # that count rather than reporting it. extract_option.py documents the same
 # trap for sha256 and solves it the same way: patch both names.
 original_build = encoders.build_encoder
 original_fusion_build = fusion.build_encoder
 if original_build is not original_fusion_build:
  raise ValueError('the two bindings of build_encoder already differ, so one of '
                   'them is someone else\'s patch and wrapping both would nest it')
 original_init = phonetic.PhoneticXeus.__init__

 def boundary(label):
  """Close the phase that just ended and start the next one."""
  hwm = O.read_peak_kb()
  state['boundaries'] += 1
  if label is not None:
   # update, not assign. A plain assignment here replaced the dict that the
   # start of that phase had already filled with its resident size, so every
   # retention row came back empty a second time, for a different reason than
   # the first. The refusal in close() caught both.
   state['phases'].setdefault(label, {}).update(
       {'hwm_kb': hwm, 'hwm_gib': hwm / (1024 ** 2)})
  reading = {name: int(fn()) for name, fn in counters.items()}
  if label is not None:
   entry = state['phases'].setdefault(label, {})
   for name, value in reading.items():
    opened = entry.get(f'{name}_at_start')
    if opened is None:
     raise ValueError(f'the phase {label} is being closed with no opening value '
                      f'for the counter {name}, so a difference across the phase '
                      f'cannot be formed and the column would be a running total '
                      f'presented as a per-phase figure')
    if value < opened:
     raise ValueError(f'the counter {name} went from {opened} to {value} across '
                      f'the phase {label}. It is read as a running total and a '
                      f'total that falls is not one')
    entry[f'{name}_in_this_phase'] = value - opened
  state['pending_counters'] = reading
  O.reset_peak()
  rss = read_rss_kb()
  if malloc_trim is not None:
   before_trim = rss
   released = int(malloc_trim(0))
   rss = read_rss_kb()
   state_trim['calls'] += 1
   state_trim['said_released'] += released
   if label is not None:
    state['phases'].setdefault(label, {}).update({
        'rss_before_trim_kb': before_trim,
        'rss_after_trim_kb': rss,
        'returned_by_trim_gib': (before_trim - rss) / (1024 ** 2),
        'malloc_trim_said_released': released})
  if rss <= 0:
   raise ValueError('the resident size read as zero, which no running process has, '
                    'so this column would be empty and the retention question '
                    'unanswerable')
  return rss

 def before(name):
  """Called as a phase is about to start: close the previous one."""
  previous = state['order'][state['index'] - 1] if state['index'] else None
  rss = boundary(previous)
  entry = state['phases'].setdefault(name, {})
  entry['rss_before_kb'] = rss
  entry['rss_before_gib'] = rss / (1024 ** 2)
  for counter_name, value in state.get('pending_counters', {}).items():
   entry[f'{counter_name}_at_start'] = value
  state['index'] += 1

 def build_encoder(cfg, *args, **kwargs):
  name = state['order'][state['index']] if state['index'] < len(state['order']) else '?'
  before(name)
  return original_build(cfg, *args, **kwargs)

 def phonetic_init(self, *args, **kwargs):
  # PhoneticXeus is always the last phase, whatever the block order is.
  state['index'] = len(state['order']) - 1
  before('phoneticxeus')
  return original_init(self, *args, **kwargs)

 encoders.build_encoder = build_encoder
 fusion.build_encoder = build_encoder
 phonetic.PhoneticXeus.__init__ = phonetic_init

 def close():
  """Close the last phase and put the release source back."""
  if not state['closed']:
   boundary(state['order'][state['index'] - 1] if state['index'] else None)
   encoders.build_encoder = original_build
   fusion.build_encoder = original_fusion_build
   phonetic.PhoneticXeus.__init__ = original_init
   state['closed'] = True
  missing = [p for p in state['order'] if 'hwm_kb' not in state['phases'].get(p, {})]
  if missing:
   raise ValueError(
       f'no boundary closed the phases {missing}, so the table has holes and would '
       f'read as a measurement. Phases seen: {sorted(state["phases"])}, boundaries '
       f'crossed: {state["boundaries"]}.')
  if state['boundaries'] < len(state['order']):
   raise ValueError(f"{state['boundaries']} boundaries for {len(state['order'])} "
                    f'phases, so at least one phase was never entered')
  empty = [p for p in state['order']
           if not state['phases'][p].get('rss_before_gib', 0) > 0]
  if empty:
   raise ValueError(f'the resident size before {empty} read as zero or missing, so '
                    f'the retention column is empty. The first version of this '
                    f'module had exactly that defect, reading VmHWM after resetting '
                    f'it, and every row came back zero.')
  for name in counters:
   blank = [p for p in state['order']
            if f'{name}_in_this_phase' not in state['phases'][p]]
   if blank:
    raise ValueError(f'the counter {name} produced no per-phase figure for '
                     f'{blank}, so that column has holes')
  if malloc_trim is not None:
   if state_trim['calls'] < len(state['order']):
    raise ValueError(f"the trim was called {state_trim['calls']} times for "
                     f"{len(state['order'])} phases, so at least one boundary ran "
                     f"untrimmed and the arm is not what it is named")
   missing = [p for p in state['order']
              if 'returned_by_trim_gib' not in state['phases'][p]]
   if missing:
    raise ValueError(f'no trim figure for {missing}, so that column has holes')
  peak = max(state['phases'][p]['hwm_gib'] for p in state['order'])
  winner = [p for p in state['order'] if state['phases'][p]['hwm_gib'] == peak]
  out = {'phases': {p: state['phases'][p] for p in state['order']},
         'peak_gib': peak, 'phase_that_sets_the_peak': winner[0],
         'boundaries_crossed': state['boundaries']}
  if malloc_trim is not None:
   out['trim'] = {'calls': state_trim['calls'],
                  'boundaries_where_glibc_said_it_released':
                      state_trim['said_released'],
                  'returned_in_total_gib': sum(
                      state['phases'][p]['returned_by_trim_gib']
                      for p in state['order'])}
  # No derived alias of rss_before here. An earlier version copied it into a field
  # called not_given_back_before_this_phase_gib, which asserts in its own name that
  # the number is memory the process failed to release. It is not: it is the resident
  # size at the boundary, and it includes the interpreter, torch, the audio and the
  # scorer, all of which are supposed to be resident. Naming is not measurement.
  return out

 return state, close

def trim_between_phases():
 """Call malloc_trim at every phase boundary and leave the high-water mark alone.

 The trim arm of fact 3 lives inside `install`, which also resets the mark at
 every boundary, so its peak is the maximum over the phases and a lower bound on
 the peak of the whole call. Measured against the release without probes the
 difference is 0.145 GiB, which is larger than the margin the eligibility
 question turns on, so that arm cannot answer it.

 This installs the trim and nothing else. No reset, no reading, no attribution
 to a phase, so a runner that measures the peak of the whole call keeps measuring
 exactly that, with the heap of the previous phase returned before the next one
 starts. The boundaries inside a call are the same ones `install` uses, the
 three encoder builds. The totals are not comparable: this installs once for the
 process and therefore also trims through a discarded warm-up call, reporting
 seven calls where the fact 3 arm reports four, and the measured call is trimmed
 at the same three boundaries in both.

 Returns the record and a function that restores the release's own bindings and
 performs the closing trim.
 """
 import ctypes
 import pronunciation.encoders as encoders
 import pronunciation.fusion as fusion
 import pronunciation.phonetic as phonetic

 libc = ctypes.CDLL('libc.so.6', use_errno=True)
 if not hasattr(libc, 'malloc_trim'):
  raise RuntimeError('this libc has no malloc_trim, so the arm cannot be measured '
                     'on this host and must not be labelled as if it were')
 malloc_trim = libc.malloc_trim
 malloc_trim.argtypes = [ctypes.c_size_t]
 malloc_trim.restype = ctypes.c_int

 original_build = encoders.build_encoder
 original_fusion_build = fusion.build_encoder
 if original_build is not original_fusion_build:
  raise ValueError('the two bindings of build_encoder already differ, so one of '
                   'them is someone else\'s patch and wrapping both would nest it')
 original_init = phonetic.PhoneticXeus.__init__
 state = {'calls': 0, 'said_released': 0, 'closed': False}

 def trim():
  state['calls'] += 1
  state['said_released'] += int(malloc_trim(0))

 def build_encoder(cfg, *args, **kwargs):
  trim()
  return original_build(cfg, *args, **kwargs)

 def phonetic_init(self, *args, **kwargs):
  trim()
  return original_init(self, *args, **kwargs)

 encoders.build_encoder = build_encoder
 fusion.build_encoder = build_encoder
 phonetic.PhoneticXeus.__init__ = phonetic_init

 def close():
  if not state['closed']:
   trim()
   encoders.build_encoder = original_build
   fusion.build_encoder = original_fusion_build
   phonetic.PhoneticXeus.__init__ = original_init
   state['closed'] = True
  if state['calls'] < 2:
   raise ValueError(f"the trim was called {state['calls']} times, so no phase "
                    f'boundary was crossed and this arm is a label and not an arm')
  return {'malloc_trim_calls': state['calls'],
          'boundaries_where_glibc_said_it_released': state['said_released']}

 return state, close
