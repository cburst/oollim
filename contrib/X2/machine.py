"""Is the machine clean enough to measure memory and time on?

Fixed on 13 November 2026, after a measurement of the peak
at 120 s ran beside an unrelated workload and the host went into swap. A run
refuses to start when any of three readings says the machine is shared, and
records all three at the start and at the end of every replicate, so that a
figure can be read against the conditions it was taken under.

The thresholds are here and only here, so that relaxing one is a visible edit
and not a flag someone passes.

The end reading is recorded and never refuses. A measurement of a peak of 7 to 8
GiB necessarily drives MemAvailable below any sensible floor while it runs, so a
refusal at the end would fire on every correct run.
"""
import os
import re
from pathlib import Path

# Pages written to swap per second, sampled over a short interval. Not the level
# of swap in use, which is a historical reading the kernel never lowers on its
# own: with 1.6 GiB of some idle process's pages on disk, a level threshold
# refuses every measurement for ever on a machine with room to spare. The
# threshold was set at 100 MB above zero on 13 November 2026, to
# keep a measurement off a machine that is paging, and the rate is what reports
# that. The level is still recorded, as context for a figure.
MAX_SWAP_OUT_PAGES_PER_SECOND = 200          # 800 KiB/s, sustained
SWAP_RATE_SAMPLE_SECONDS = 2.0
MIN_MEMORY_AVAILABLE_KB = 10 * 1024 * 1024   # 10 GiB
MAX_FOREIGN_RSS_KB = 1024 * 1024             # 1 GiB
MEMINFO = Path('/proc/meminfo')

def _ours():
 """Command-line markers of this module's own work: every script beside this one.

 Read from the directory and not written out, because a hand-kept list goes
 stale the moment a runner is added. It already had: persistent_check.py came
 up as a foreign process of 5.81 GiB, and the same list is what the overlap
 guard reads, so a new runner would not have been seen by it at all, which is
 the dangerous direction of that mistake.
 """
 here = Path(__file__).resolve().parent
 names = tuple(sorted(path.name for path in here.glob('*.py')))
 if len(names) < 2:
  raise RuntimeError(f'only {names} were found beside this module, so the list '
                     f'of this module\'s own work is empty or nearly so and '
                     f'every run of ours would count as foreign')
 return names


OURS = _ours()


def meminfo():
 values = {}
 for line in MEMINFO.read_text().splitlines():
  name, _, rest = line.partition(':')
  parts = rest.split()
  if parts:
   values[name] = int(parts[0])
 for needed in ('SwapTotal', 'SwapFree', 'MemAvailable'):
  if needed not in values:
   raise RuntimeError(f'{needed} is not in /proc/meminfo, so the machine cannot '
                      f'be judged clean or dirty and a measurement must not '
                      f'proceed on an unknown condition')
 return values


def describe_foreign(argv):
 """Enough of a foreign command to recognise it, without its paths or flags.

 The whole command line was stored until 4 December 2026, when a pass on a
 shared machine wrote an unrelated program's path, its flags and a home
 directory into this module's provenance. Three things are wrong with that. The
 record is meant for a reader of this request, a home path belongs to the
 machine that ran the pass and not to the reading, and another program's
 internals are not this module's to carry into a paper record.

 What the field is for is telling a reader that the machine was not quiet and
 roughly what held it. A program name and an argument count do that, and the
 pid and the resident size beside it carry the quantity that matters.

 Takes the argument vector and not the joined command line. The first version
 split the joined line on spaces, and the path of the process that caused this
 carries two of them, in a directory name of two words: it read the program as
 the first of those two words, which both leaked part of the path and counted
 eleven arguments where there are seven. Its own self-check caught that. /proc separates arguments with NUL for
 exactly this reason, so the boundaries come from there and are never rebuilt
 from a joined string.
 """
 argv = [token for token in argv if token]
 if not argv:
  return 'a process with no command line'
 program = argv[0].rsplit('/', 1)[-1]
 if not program:
  return 'a process with no command line'
 return f'{program} with {len(argv) - 1} argument(s)'


def foreign_processes(threshold_kb=MAX_FOREIGN_RSS_KB):
 """Processes above the threshold that are not this module's own work.

 Read from /proc rather than by running ps, so that the reader is not itself a
 process the reader might count. The current process and its parents are
 excluded: during a measurement this process is the largest thing on the
 machine, and its own size is the quantity being measured.
 """
 mine = set()
 pid = os.getpid()
 while pid > 1:
  mine.add(pid)
  try:
   stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
   pid = int(stat[1])
  except (OSError, IndexError, ValueError):
   break
 found = []
 for entry in Path('/proc').iterdir():
  if not entry.name.isdigit():
   continue
  other = int(entry.name)
  if other in mine:
   continue
  try:
   rss_kb = int((entry / 'statm').read_text().split()[1]) * (os.sysconf('SC_PAGE_SIZE') // 1024)
   raw = (entry / 'cmdline').read_bytes()
   argv = [token.decode('utf-8', 'replace') for token in raw.split(b'\0') if token]
   cmdline = ' '.join(argv)
  except (OSError, IndexError, ValueError):
   continue
  if rss_kb < threshold_kb or any(marker in cmdline for marker in OURS):
   continue
  found.append({'pid': other, 'rss_kb': rss_kb, 'rss_gib': rss_kb / (1024 ** 2),
                'command': describe_foreign(argv)})
 return sorted(found, key=lambda row: -row['rss_kb'])


def own_rss_kb():
 """This process's own resident size, which the floor must not count against it."""
 page_kb = os.sysconf('SC_PAGE_SIZE') // 1024
 return int(Path('/proc/self/statm').read_text().split()[1]) * page_kb


def conditions():
 """The three readings, plus the foreign processes that explain a refusal.

 The floor is applied to MemAvailable plus this process's own resident size,
 which is the machine as it would be without us. Applied to MemAvailable alone
 the floor is unsatisfiable: importing torch costs about 0.5 GiB and a measured
 peak costs 7 to 8, so a correct run would refuse itself partway through.
 """
 values = meminfo()
 swap_in_use_kb = values['SwapTotal'] - values['SwapFree']
 ours = own_rss_kb()
 without_us = values['MemAvailable'] + ours
 return {'swap_in_use_kb': swap_in_use_kb,
         'swap_in_use_mib': swap_in_use_kb / 1024,
         'memory_available_kb': values['MemAvailable'],
         'memory_available_gib': values['MemAvailable'] / (1024 ** 2),
         'own_rss_kb': ours,
         'own_rss_gib': ours / (1024 ** 2),
         'memory_available_without_us_kb': without_us,
         'memory_available_without_us_gib': without_us / (1024 ** 2),
         'foreign_processes_above_1_gib': foreign_processes()}


def why_not_clean(state=None):
 """The reasons this machine is not fit to measure on, as a list."""
 state = state or conditions()
 reasons = []
 rate = state.get('swap_out_pages_per_second')
 if rate is not None and rate > MAX_SWAP_OUT_PAGES_PER_SECOND:
  reasons.append(
      f"{rate:.0f} pages per second are going out to swap, over the "
      f"{MAX_SWAP_OUT_PAGES_PER_SECOND} this allows. A host that is paging now "
      f"will page the measured process too, and the figure would describe the "
      f"paging rather than the option. {state['swap_in_use_mib']:.0f} MiB is in "
      f"use, which is a level and not a reason on its own.")
 if state['memory_available_without_us_kb'] < MIN_MEMORY_AVAILABLE_KB:
  reasons.append(
      f"MemAvailable would be {state['memory_available_without_us_gib']:.2f} GiB "
      f"without this process, under the "
      f"{MIN_MEMORY_AVAILABLE_KB / (1024 ** 2):.0f} GiB this allows. A peak of 7 "
      f"to 8 GiB does not fit in that with room for the page cache the run needs.")
 for row in state['foreign_processes_above_1_gib']:
  reasons.append(
      f"pid {row['pid']} holds {row['rss_gib']:.2f} GiB and is not this "
      f"module's work: {row['command']}")
 return reasons


def swap_out_rate(seconds=SWAP_RATE_SAMPLE_SECONDS):
 """Pages going out to swap per second, over a short sample."""
 import time
 first = swap_counters()['pswpout']
 time.sleep(seconds)
 second = swap_counters()['pswpout']
 return (second - first) / seconds


def refuse_unless_clean(label='', sample_seconds=SWAP_RATE_SAMPLE_SECONDS):
 """Raises with every reason, and returns the conditions when there are none.

 Samples the paging rate, which takes a couple of seconds and is the only part
 of this that cannot be read instantaneously. That is still a thousand times
 cheaper than the setup of a run it would refuse.
 """
 state = conditions()
 state['swap_out_pages_per_second'] = swap_out_rate(sample_seconds)
 state['swap_rate_sampled_over_seconds'] = sample_seconds
 reasons = why_not_clean(state)
 if reasons:
  joined = '\n  '.join(reasons)
  raise RuntimeError(
      f'the machine is not clean enough to measure {label or "this"} on:\n  '
      f'{joined}\nMeasuring anyway produces a figure that would have to be '
      f'discarded, so the run refuses instead of spending the time.')
 return state


def describe():
 state = conditions()
 state['swap_out_pages_per_second'] = swap_out_rate()
 reasons = why_not_clean(state)
 return {'conditions': state, 'clean': not reasons, 'reasons': reasons,
         'thresholds': {'max_swap_out_pages_per_second':
                            MAX_SWAP_OUT_PAGES_PER_SECOND,
                        'min_memory_available_gib':
                            MIN_MEMORY_AVAILABLE_KB / (1024 ** 2),
                        'max_foreign_rss_gib': MAX_FOREIGN_RSS_KB / (1024 ** 2)}}



# A pass over the corpus is not a measurement of time, so it may run beside an
# unrelated workload. These are the conditions under which it stands aside.
PAUSE_BELOW_AVAILABLE_KB = 3 * 1024 * 1024    # 3 GiB
# Pages written to swap between two checks. 2,000 pages is 8 MiB, which is
# sustained write pressure rather than a stray page.
PAUSE_ABOVE_SWAP_OUT_PAGES = 2000
VMSTAT = Path('/proc/vmstat')


def swap_counters():
 """Cumulative pages swapped in and out since boot."""
 out = {}
 for line in VMSTAT.read_text().splitlines():
  name, _, value = line.partition(' ')
  if name in ('pswpin', 'pswpout'):
   out[name] = int(value)
 if len(out) != 2:
  raise RuntimeError('pswpin and pswpout are not both in /proc/vmstat, so paging '
                     'cannot be measured and a pass must not judge the machine '
                     'by a reading it does not have')
 return out


def should_stand_aside(previous):
 """Why a cooperative pass should pause now, as a list of reasons.

 Paging is judged by its rate and not by its level, and that correction cost a
 pass eleven minutes of standing still. The first version compared swap in use
 against the value at the start of the pass, as the instruction worded it. Swap
 in use is a historical level: the kernel does not bring pages back unprompted,
 so once it has risen it stays risen, and the condition latched. The pass waited
 with MemAvailable at 11.49 GiB, which is a machine with room to spare.

 `previous` carries the counters from the last check. The pressure signal is how
 many pages went out to swap since then, which is zero on a machine that is
 merely holding pages it swapped out an hour ago.
 """
 state = conditions()
 counters = swap_counters()
 reasons = []
 if state['memory_available_kb'] < PAUSE_BELOW_AVAILABLE_KB:
  reasons.append(f"MemAvailable is {state['memory_available_gib']:.2f} GiB, under "
                 f"{PAUSE_BELOW_AVAILABLE_KB / (1024 ** 2):.0f} GiB")
 if previous:
  went_out = counters['pswpout'] - previous['pswpout']
  if went_out > PAUSE_ABOVE_SWAP_OUT_PAGES:
   reasons.append(f'{went_out} pages went out to swap since the last check, '
                  f'{went_out * 4 / 1024:.1f} MiB, over the '
                  f'{PAUSE_ABOVE_SWAP_OUT_PAGES} pages this allows')
 state['swap_counters'] = counters
 return reasons, state


def stand_aside_if_needed(previous, log, every=15.0, limit=3600.0):
 """Wait, between units of work, while the machine is under pressure.

 Cooperative and not SIGSTOP, and the difference matters. A process stopped with
 five gigabytes resident still holds them, so stopping it does not give the
 machine back what it needs. Pausing between utterances, after the heap has been
 trimmed, leaves this process at under a gigabyte, which fact 3 measured. So the
 pause releases memory where a signal would only release the processor.

 Returns a record of the pause, or None when there was nothing to wait for.
 """
 import time
 reasons, state = should_stand_aside(previous)
 if not reasons:
  return state['swap_counters'], None
 started = time.time()
 record = {'from': time.strftime('%Y-%m-%dT%H:%M:%S'), 'reasons': reasons,
           'at_the_start_of_the_pause': state, 'checks': 0}
 log(f'standing aside: {"; ".join(reasons)}')
 while reasons:
  if time.time() - started > limit:
   record['gave_up_after_seconds'] = time.time() - started
   log(f'still under pressure after {limit / 60:.0f} minutes, carrying on so the '
       f'pass does not stall for ever')
   break
  time.sleep(every)
  record['checks'] += 1
  reasons, state = should_stand_aside(state['swap_counters'])
 record['seconds'] = time.time() - started
 record['at_the_end_of_the_pause'] = state
 log(f'resuming after {record["seconds"]:.0f} s paused')
 return state['swap_counters'], record

def read_processes():
 """Every process this user can read, with its command line.

 This process and its ancestors are excluded, so a runner never finds itself.
 """
 mine = set()
 pid = os.getpid()
 while pid > 1:
  mine.add(pid)
  try:
   stat = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
   pid = int(stat[1])
  except (OSError, IndexError, ValueError):
   break
 rows = []
 for entry in Path('/proc').iterdir():
  if not entry.name.isdigit():
   continue
  other = int(entry.name)
  if other in mine:
   continue
  try:
   cmdline = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(
       'utf-8', 'replace').strip()
   # The executable has to be python, not a shell whose command line happens to
   # quote the script. The first version counted the two bash wrappers that had
   # launched the run as two more runs, which is the same family of mistake as
   # matching a pattern that appears in the matcher's own command line.
   comm = (entry / 'comm').read_text().strip()
  except OSError:
   continue
  rows.append({'pid': other, 'executable': comm, 'command': cmdline})
 return rows


def our_other_work(markers=OURS, rows=None):
 """Other processes of this module that are running right now.

 In the program and not in the driver. Every driver of this module has had a
 shell function for this, and twice I launched one that did not, which is how
 two measurements once ran at the same time and drove the host to 106 MB free.
 A check that lives in the runner cannot be forgotten by the next driver.
 """
 rows = read_processes() if rows is None else rows
 return [{**row, 'command': row['command'][:160]} for row in rows
         if 'python' in row['executable']
         and any(marker in row['command'] for marker in markers)]


# A path under a contrib directory, run by an interpreter called python, is a
# runner of this project whatever its name. The marker list above holds the
# names of the files beside this one, which are the files of one module, and
# each module here has its own working tree: so this module could not see a
# runner of another module at all. On 18 November 2026 two measurements started
# two seconds apart under exactly that blindness and contaminated each other,
# because the memory guard can only see a process that has already grown and
# neither had. A name list per module is the wrong shape for this project.
# No leading slash. The drivers change into the working tree and pass the script
# as contrib/X2/extract_option.py, so a pattern anchored on a slash matches the
# absolute form and misses every real runner. The sample below carries both
# forms for that reason.
CONTRIB = re.compile(r'contrib/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+\.py')


def other_work_of_this_project(rows=None):
 """Runners of any module of this project, from the command line alone."""
 rows = read_processes() if rows is None else rows
 return [{**row, 'command': row['command'][:160]} for row in rows
         if 'python' in row['executable'] and CONTRIB.search(row['command'])]


def refuse_if_our_work_is_running(label=''):
 """Raises when another run of this module is already going.

 Two of these at once is a memory problem whatever either one is measuring:
 each builds and discards three encoders and peaks around five gigabytes, so a
 pair of them fills a sixteen gigabyte host and both figures describe the
 contention.
 """
 rows = read_processes()
 found = {row['pid']: row for row in our_other_work(rows=rows)}
 found.update({row['pid']: row for row in other_work_of_this_project(rows=rows)})
 if found:
  listed = '\n  '.join(f"pid {row['pid']}: {row['command']}"
                       for row in found.values())
  raise RuntimeError(
      f'another run of this project is already going, so {label or "this one"} '
      f'would share the machine with it:\n  {listed}\nEach of these peaks '
      f'around five gigabytes. Wait for it, or stop it deliberately.')
 return True


SAMPLE = [
 {'pid': 11, 'executable': 'python3.11',
  'command': '/p/.venv/bin/python -u contrib/X2/extract_option.py --option A5'},
 {'pid': 12, 'executable': 'python3.11',
  'command': '/p/.venv/bin/python -u contrib/Z1/gpu_timing.py --device cuda'},
 {'pid': 13, 'executable': 'bash',
  'command': 'bash /p/work/scripts/run_gpu_timing.sh'},
 {'pid': 14, 'executable': 'python3.11',
  'command': '/usr/bin/python -c import time; time.sleep(600)'},
 {'pid': 15, 'executable': 'python3.11',
  'command': '/p/.venv/bin/python -m jarvis.server'},
 {'pid': 16, 'executable': 'python3.11',
  'command': '/p/.venv/bin/python -u /p/work/other/contrib/Z2/extract_recognizer.py'},
 {'pid': 17, 'executable': 'python3.11',
  'command': '/p/.venv/bin/python -c print("contributions.py")'},
]


def self_check():
 """The two matchers, on a process list this file carries.

 The case that matters is the first row against the markers of another module:
 it is found by the project matcher and missed by the name matcher, which is
 the blindness that cost two measurements on 18 November 2026.
 """
 ok = True
 other_markers = ('cost.py', 'device.py', 'gpu_timing.py', 'host.py',
                  'machine.py', 'windows.py')
 by_name = {row['pid'] for row in our_other_work(markers=other_markers, rows=SAMPLE)}
 by_project = {row['pid'] for row in other_work_of_this_project(rows=SAMPLE)}
 print('with the markers of another reading of this project')
 print(f'  the name matcher finds {sorted(by_name)}')
 print(f'  the project matcher finds {sorted(by_project)}')
 if 11 in by_name:
  print('  FAILED: the sample no longer shows the blindness it was written for')
  ok = False
 if 11 not in by_project:
  print('  FAILED: a runner of another module is still invisible')
  ok = False
 if 12 not in by_name or 12 not in by_project:
  print('  FAILED: a runner of this module is missed by one of the two')
  ok = False
 if 16 not in by_project:
  print('  FAILED: a runner given by its absolute path is invisible')
  ok = False
 else:
  print('  a runner given by its absolute path counts')
 for pid, why in ((13, 'a shell wrapper'), (14, 'a python with no contrib path'),
                  (15, 'a module run with -m'),
                  (17, 'a word that merely begins with contrib')):
  if pid in by_project:
   print(f'  FAILED: {why} counts as a runner')
   ok = False
  else:
   print(f'  {why} does not count')

 # A foreign command is described without its paths or its flags. The case uses
 # the shape of a command that was written into a provenance file on 4 December
 # 2026 by an unrelated program, because a fixture invented for the occasion
 # would not have the shape that caused the problem. The path carries two
 # spaces, which is what broke the first version of this function, so the
 # fixture keeps them and stays an argument vector.
 #
 # Every name in it is a placeholder, and the path is assembled from its parts
 # rather than written as a literal, so no directory of any machine exists in
 # this source. Every property the fixture exists for is kept: the two
 # components that carry spaces, which is what broke the first version, the
 # argument vector form, the module run with -m, and a flag in a language the
 # runner does not expect.
 leaked = [os.path.join('/', 'home', 'someone', 'Shared Work',
                        'Other Local Project', '.venv', 'bin', 'python'),
           '-m', 'pkg_x.sub', '_runs', '--racine',
           'results/pkg_x/run_a', '--epoques', '80']
 described = describe_foreign(leaked)
 # The home prefix is taken out of the fixture path rather than written here,
 # because a literal one would make this file name a home directory.
 home_prefix = leaked[0][:leaked[0].index('/', 1) + 1]
 for forbidden, why in ((home_prefix, 'a home directory'),
                        ('pkg_x', "the other project's module"),
                        ('--epoques', "the other project's flags"),
                        ('Other Local', "the other project's name")):
  if forbidden in described:
   print(f'  FAILED: the description carries {why}: {described}')
   ok = False
 if 'python' not in described:
  print(f'  FAILED: the description does not name the program: {described}')
  ok = False
 else:
  print(f'  a foreign command is described as {described!r}')
 if describe_foreign([]) == describe_foreign(['/usr/bin/python']):
  print('  FAILED: an empty command line reads the same as a named one')
  ok = False
 return ok


if __name__ == '__main__':
 import json
 import sys
 if '--self-check' in sys.argv:
  raise SystemExit(0 if self_check() else 1)
 print(json.dumps(describe(), indent=1, sort_keys=True))
