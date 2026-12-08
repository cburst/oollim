#!/usr/bin/env python3
"""X2. The options, what each one changes, and the code that measures them.

One place says what every option is, so a runner cannot invent one. Each entry
records the mechanism, whether it needs a new extraction pass, and which
amendment or protocol section fixes it. The protocol is the source: an option
that is not here does not exist for X2.

`needs_extraction` means a new pass over the corpus to produce features. It is
not about the cost runs: every option, A0 included, is scored on the fixed
recordings from 15 to 120 seconds to give its peak memory, its time per minute
of audio and its disk footprint. A0 needs no extraction and still needs those
runs, because it is the baseline the others are compared against.

The cost side follows the measurement code of E1 rather than inventing a
second one. Peak
resident memory comes from `VmHWM` in `/proc/self/status`, which the kernel
maintains for the process, and it is reset before the measured work so the peak
belongs to that work and not to loading the interpreter. Time is wall time per
minute of audio. Disk is the footprint of the weights an option needs.

Nothing here loads a model or scores anything. The runners do that and call
`measure` around their own work, so the measurement stays the same for every
option
and the numbers stay comparable.
"""
import json, os, time
from dataclasses import dataclass, asdict, field
from pathlib import Path

STATUS = Path('/proc/self/status')
CLEAR_REFS = Path('/proc/self/clear_refs')


@dataclass(frozen=True)
class Option:
 key: str
 title: str
 mechanism: str
 needs_extraction: bool
 fixed_by: str
 device: str = 'cpu'
 depends_on: tuple = field(default_factory=tuple)


OPTIONS = {o.key: o for o in (
 Option('A0', 'The release with E1 applied',
        'nothing is changed. It is the baseline every other option is measured against.',
        False, 'protocol, Arms'),
 Option('A1', 'Scaled dot product attention at inference',
        'a run-time patch sets the flag on the vendored PhoneticXeus class and binds a '
        'replacement forward on the pinned ESPnet class. No checksummed file is edited.',
        True, 'protocol, Arms, and amendment 4'),
 Option('A2', 'One encoder per construct',
        'XEUS alone, with the phone diagnostics for accuracy, refitted on the saved '
        'features. No new extraction.',
        False, 'protocol, Arms'),
 Option('A3', 'Dynamic int8 quantization of the linear layers',
        'two paths are measured separately, the deprecated quantize_dynamic with fbgemm '
        'and torchao, and only Linear layers are quantized.',
        True, 'protocol, Arms and A3 quantization paths'),
 Option('A4', 'One intermediate layer',
        'the layer is chosen on development data from the per-layer features the '
        'extraction already saved. No new extraction.',
        False, 'protocol, Arms'),
 Option('A5', 'The window choice of the context module',
        'the cost of the window that the context module selects, with its agreement '
        'taken from that module.',
        True, 'amendment 1', depends_on=('a GPU timing pass',)),
 Option('A6', 'Scoring on a 6 GiB consumer GPU',
        'fp32 and fp16 on the device recorded with the results, one encoder at a time, '
        'with pooling, diagnostics and heads in fp32.',
        True, 'amendment 1', device='cuda'),
 Option('A7', 'Compact encoders',
        'optional, and specified in the encoder comparison module.',
        True, 'amendment 1', depends_on=('an encoder comparison',)),
)}


def cgroup_limit(name='memory.max'):
 """The named limit of the cgroup this process runs in, read and not assumed.

 X2_MEMORY_CAP records a cap this process was told about. It says nothing about
 a limit imposed from outside, and under `systemd-run --scope -p MemoryMax=` the
 limit is real while that variable is unset, so a run under the ceiling recorded
 itself as having none. A reading elsewhere lost the ability to explain an anomaly in its
 own profile for exactly this reason: it recorded threads and repeats and not
 the ceiling, and afterwards there was no way to tell which it had run under.

 Under cgroup v2 the page cache is charged to the cgroup, so this limit bounds
 what the process can keep resident including the files it reads. It belongs
 beside the thread count as a condition of the figure.

 `memory.swap.max` is read as well, and it is not a detail. The standing
 ceiling of this module is `MemoryMax=11G` with `MemorySwapMax=0`, and the
 second half decides what the first half measures. With swap denied the
 anonymous pages of the cgroup cannot be evicted, so a peak is a peak. With
 swap allowed the same ceiling lets anonymous pages leave memory and the peak
 becomes a lower bound. Every cost record of this module written before 5
 December 2026 carries only `memory.max`, so whether its swap was denied has to
 be read from the prose of its result note rather than from the record, and
 that is the gap this closes.
 """
 try:
  path = None
  for line in Path('/proc/self/cgroup').read_text().splitlines():
   parts = line.split(':', 2)
   if len(parts) == 3 and parts[1] == '':
    path = parts[2]
  if not path:
   return 'no cgroup v2 entry'
  f = Path('/sys/fs/cgroup') / path.lstrip('/') / name
  return f.read_text().strip() if f.exists() else 'no %s' % name
 except OSError as problem:
  return 'unreadable: %s' % problem


def read_peak_kb():
 for line in STATUS.read_text().splitlines():
  if line.startswith('VmHWM:'):
   return int(line.split()[1])
 raise RuntimeError('VmHWM is not in /proc/self/status, so the peak cannot be read')


def reset_peak():
 """Resets VmHWM so the next reading belongs to the measured work.

 Writing 5 to clear_refs is what the kernel offers for this. If it is not
 permitted the caller is told, because a peak that still carries the loading of
 the interpreter is not the quantity the protocol asks for.
 """
 try:
  CLEAR_REFS.write_text('5\n')
  return True
 except OSError as exc:
  raise RuntimeError(f'the peak could not be reset: {exc}. The measured peak would '
                     f'include everything this process did before.') from exc


def measure(work, audio_seconds, label=''):
 """Runs `work` once and returns the cost figures around it.

 `work` is a callable with no arguments. Its return value travels back
 untouched, so a runner can measure its own scoring call without restructuring.
 """
 reset_peak()
 before = read_peak_kb()
 # Calibrated against a known allocation before use: a deliberate 320 MB array
 # came back as a 0.330 GiB peak with 0.032 GiB standing before the work.
 started = time.perf_counter()
 result = work()
 elapsed = time.perf_counter() - started
 peak = read_peak_kb()
 return result, {'label': label,
                 'peak_resident_kb': peak,
                 'peak_resident_gib': peak / (1024 ** 2),
                 'peak_before_work_kb': before,
                 'seconds': elapsed,
                 'audio_seconds': audio_seconds,
                 'seconds_per_minute_of_audio': (elapsed * 60 / audio_seconds)
                 if audio_seconds else None}


def disk_footprint(paths):
 """Bytes of the files an option needs, with the per-file figures kept."""
 out, total = {}, 0
 for p in paths:
  p = Path(p)
  if not p.exists():
   out[str(p)] = None
   continue
  size = sum(f.stat().st_size for f in ([p] if p.is_file() else p.rglob('*')) if f.is_file())
  out[str(p)] = size
  total += size
 return {'total_bytes': total, 'total_gib': total / (1024 ** 3), 'per_path': out}


def host_facts():
 """The card, the processor and the memory, which a cost figure belongs to.

 This used to be absent and the absence was not visible: a record carried the
 python version, the thread count and the cgroup ceiling, which made it look
 complete, while two configurations with different cards and different memory
 had both run this corpus. Attributing the figures afterwards took a digest
 where one was recorded and the date of a commit where one was not, and
 `COST-FIGURE-HOSTS.md` is that reconstruction. A record written from here on
 says which machine it came from.

 The digest is included so a record attributes itself without a reader needing
 the table. A reading that fails returns the reason under `host_unreadable`
 rather than nothing, because a missing key reads as a record that never needed
 one.
 """
 try:
  import host
 except ImportError as why:
  return {'host_unreadable': f'the host reader did not import, {why}'}
 try:
  facts = host.read(require_gpu=False)
 except Exception as why:                                     # noqa: BLE001
  return {'host_unreadable': f'{type(why).__name__}, {why}'}
 gpu = facts.get('gpu', {})
 cards = gpu.get('cards') or []
 out = {'card': ', '.join(str(c.get('name', '?')) for c in cards) or 'none read',
        'card_memory_total_mib': [c.get('memory_total_mib') for c in cards] or None,
        'compute_capability': [c.get('compute_capability') for c in cards] or None,
        'cpu': facts.get('cpu', {}).get('model', 'not read'),
        'memory_total_gib': facts.get('memory', {}).get('total_gib'),
        'swap_total_gib': facts.get('memory', {}).get('swap_total_gib'),
        'host_digest': facts.get('digest')}
 # The cards live under gpu.cards and their memory under memory_total_mib. The
 # first version of this read facts.cards and memory_mib, so it reported "none
 # read" for the card beside a digest that matched the host exactly. The digest
 # covers the card, so a valid digest and no card cannot both be true, and that
 # contradiction is what caught it. It is checked here rather than trusted,
 # because the wrong answer was the quiet kind: a record that names no card
 # reads as a machine without one.
 if gpu.get('read') and not cards:
  out['card'] = ('UNREADABLE: the host reader reports it read a GPU and this'
                 ' extraction found no card in it, so the two disagree about'
                 ' where a card is recorded and neither may be trusted')
 return out


def environment():
 """What has to travel with any cost figure for it to mean anything."""
 import torch
 out = {'python': os.sys.version.split()[0], 'torch': torch.__version__,
        'threads': torch.get_num_threads(),
        'interop_threads': torch.get_num_interop_threads(),
        'cuda_available': bool(torch.cuda.is_available()),
        'omp_num_threads': os.environ.get('OMP_NUM_THREADS'),
        'memory_cap': os.environ.get('X2_MEMORY_CAP', 'not set by this process'),
        'cgroup_memory_max': cgroup_limit('memory.max'),
        'cgroup_memory_swap_max': cgroup_limit('memory.swap.max')}
 out.update(host_facts())
 return out


def describe():
 return {'schema_version': 'x2-options-v1',
         'options': {k: asdict(v) for k, v in OPTIONS.items()}}


if __name__ == '__main__':
 print(json.dumps(describe(), indent=1, default=list))
