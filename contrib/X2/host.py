#!/usr/bin/env python3
"""The hardware this host is, read from the kernel and from the driver.

Every time and every cost in this module is a figure for one machine. The
capacity test of the manuscript ran on a processor with the VNNI instructions
and this one does not have them, and one option here was 73 per cent slower for
that reason alone. So a timing file that does not say what read it is not a
figure, it is a number, and the comparison between options is relative to the
host that produced it.

This reads the processor model, its cores and threads, the instruction sets that
matter for this workload, the memory, and the card with its memory. It records
the instruction sets as present or absent rather than as a list of the ones that
are there, because a list leaves the reader to infer the absence and the absence
is the whole point.

The digest covers the facts and not the moment of the reading, so two readings
of the same machine agree. That is what lets a result file carry the block
inline and a checker compare it against the committed one.

Parsing is separate from reading so the self-check can feed it a processor
without a model name and a memory without a total, and see it refuse.

This file is the same in every module here that records a time, byte for byte,
so the usage below names no module. Each module ships as its own change, and a
module that imported a file of another would not apply on its own.

 python <module>/host.py --self-check
 python <module>/host.py --write <module>/results/HOST-<date read>.json

A module measures on more than one machine over its life, and the block of the
machine that produced the older results stays where it is under the name it was
filed as. So a result does not ask whether one named file is this host, it asks
which of the committed blocks this host is, and refuses when none of them is.
`committed_block` is that question and the name of the file it picks goes into
the result beside the digest.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = 'host-facts-v1'

# The sets that change the cost of this workload. AVX2 and the AVX-512 family
# widen the matrix multiply, and the VNNI instructions are the ones the capacity
# test of the manuscript had and this host does not.
INSTRUCTION_SETS = ('avx', 'avx2', 'avx512f', 'avx512_vnni', 'avx_vnni', 'f16c', 'fma')

CPUINFO = Path('/proc/cpuinfo')
MEMINFO = Path('/proc/meminfo')


class Unreadable(Exception):
 """A fact that has to be in the record could not be read."""


def parse_cpuinfo(text):
 """Model, sockets, cores and threads, and the instruction sets."""
 blocks = [b for b in text.split('\n\n') if b.strip()]
 if not blocks:
  raise Unreadable('cpuinfo carries no processor block')
 fields = []
 for block in blocks:
  got = {}
  for line in block.splitlines():
   if ':' not in line:
    continue
   key, _, value = line.partition(':')
   got[key.strip()] = value.strip()
  if 'processor' in got:
   fields.append(got)
 if not fields:
  raise Unreadable('cpuinfo carries no processor block')
 models = {f.get('model name', '') for f in fields}
 models.discard('')
 if not models:
  raise Unreadable('cpuinfo carries no model name')
 if len(models) > 1:
  raise Unreadable('cpuinfo carries more than one model name: %s' % sorted(models))
 sockets = {f.get('physical id') for f in fields if f.get('physical id') is not None}
 pairs = {(f.get('physical id'), f.get('core id')) for f in fields if f.get('core id') is not None}
 flags = set(fields[0].get('flags', '').split())
 return {
  'model': models.pop(),
  'sockets': len(sockets) if sockets else 1,
  'cores': len(pairs) if pairs else len(fields),
  'threads': len(fields),
  'instruction_sets': {name: (name in flags) for name in INSTRUCTION_SETS},
 }


def parse_meminfo(text):
 """Total memory and total swap, in GiB, as the kernel reports them."""
 got = {}
 for line in text.splitlines():
  match = re.match(r'^(\w+):\s+(\d+) kB$', line)
  if match:
   got[match.group(1)] = int(match.group(2))
 if 'MemTotal' not in got:
  raise Unreadable('meminfo carries no MemTotal')
 if 'SwapTotal' not in got:
  raise Unreadable('meminfo carries no SwapTotal')
 return {
  'total_gib': round(got['MemTotal'] / 1048576.0, 2),
  'swap_total_gib': round(got['SwapTotal'] / 1048576.0, 2),
 }


def parse_nvidia_smi(text):
 """One card per line, as the query below asks for it."""
 rows = [line.strip() for line in text.splitlines() if line.strip()]
 if not rows:
  raise Unreadable('the driver listed no card')
 cards = []
 for row in rows:
  parts = [p.strip() for p in row.split(',')]
  if len(parts) != 4:
   raise Unreadable('the driver answered a row this reader does not know: %r' % row)
  name, memory, driver, capability = parts
  digits = re.match(r'^(\d+)', memory)
  if not digits:
   raise Unreadable('the driver gave a memory this reader does not know: %r' % memory)
  cards.append({
   'name': name,
   'memory_total_mib': int(digits.group(1)),
   'driver': driver,
   'compute_capability': capability,
  })
 return cards


NVIDIA_QUERY = ('--query-gpu=name,memory.total,driver_version,compute_cap', '--format=csv,noheader')


def read_cards():
 """The cards, or the reason there are none in the record. Never a bare null.

 A field that says null reads as no card. A field that says why reads as a
 failed reading, and the two are not the same thing.
 """
 try:
  done = subprocess.run(('nvidia-smi',) + NVIDIA_QUERY, capture_output=True, text=True, timeout=30)
 except FileNotFoundError:
  return {'read': False, 'reason': 'nvidia-smi is not installed on this host'}
 except subprocess.TimeoutExpired:
  return {'read': False, 'reason': 'nvidia-smi did not answer within 30 s'}
 if done.returncode != 0:
  return {'read': False, 'reason': 'nvidia-smi exited %d' % done.returncode}
 try:
  return {'read': True, 'cards': parse_nvidia_smi(done.stdout)}
 except Unreadable as problem:
  return {'read': False, 'reason': str(problem)}


def digest(facts):
 """Over the facts and not over the moment, so two readings agree."""
 stable = {k: v for k, v in facts.items() if k not in ('read_at', 'digest')}
 return hashlib.sha256(json.dumps(stable, sort_keys=True).encode()).hexdigest()


def read(require_gpu=False, read_at=None):
 """The block a timing file carries. Refuses rather than guessing."""
 for path in (CPUINFO, MEMINFO):
  if not path.exists():
   raise Unreadable('%s does not exist, so this is not a host this reader knows' % path.name)
 facts = {
  'schema_version': SCHEMA,
  'kernel': '%s %s' % (os.uname().sysname, os.uname().release),
  'cpu': parse_cpuinfo(CPUINFO.read_text()),
  'memory': parse_meminfo(MEMINFO.read_text()),
  'gpu': read_cards(),
 }
 if require_gpu and not facts['gpu'].get('read'):
  raise Unreadable('this result is a figure from the card and the card could not be read: %s'
      % facts['gpu'].get('reason'))
 facts['digest'] = digest(facts)
 if read_at is not None:
  facts['read_at'] = read_at
 return facts


def agrees(block, committed):
 """Whether an inline block is the same host as the committed one."""
 return digest(block) == digest(committed)


# The blocks of a module live beside its results, one per machine it measured on.
BLOCKS = 'HOST*.json'


def verify_block(path):
 """The facts of one committed block and their digest, refused if the file moved.

 A hand-edited block, or one whose facts were changed and whose digest was not,
 is refused here. The digest is reported recomputed and not as it was stored, or
 a changed block would print the digest of the machine it no longer describes.
 """
 committed = json.loads(Path(path).read_text())
 recomputed = digest(committed)
 stored = committed.get('digest')
 if stored and stored != recomputed:
  raise Unreadable('%s carries the digest %s and its own facts give %s, so the '
                   'file was changed after it was read'
                   % (path, stored[:16], recomputed[:16]))
 return committed, recomputed


def committed_block(directory, facts=None, read_at=None):
 """Which of the blocks committed in a results directory is this host.

 Returns the live reading of this host and the name of the block it was found
 under. The name is the file name and not a path, because a result file carries
 it and an absolute path would carry this machine into the record.

 Every block in the directory is verified before any of them is matched, so a
 block that was changed after it was read refuses whether or not it is the one
 this host would have picked. Matching after verifying is also what keeps the
 refusal independent of the order the names sort in.

 Refuses when the directory holds no block and when none of the blocks is this
 host. The second refusal names every candidate with its digest, because the
 reader has to decide between writing a block for a new machine and discovering
 they are on a machine they did not expect.

 `facts` is for the self-check, which has to ask this question as a host it is
 not running on.
 """
 if facts is None:
  facts = read(read_at=read_at)
 directory = Path(directory)
 found = sorted(directory.glob(BLOCKS))
 if not found:
  raise Unreadable('%s holds no host block matching %s, so there is nothing to '
                   'file a result under' % (directory, BLOCKS))
 seen = []
 for path in found:
  seen.append((path.name, verify_block(path)[1]))
 for name, recomputed in seen:
  if recomputed == facts['digest']:
   return facts, name
 raise Unreadable('the host reads %s and no block of %s is this machine (%s), '
                  'so a result written here belongs under a block that does not '
                  'exist yet. Write one with --write before anything is filed'
                  % (facts['digest'][:16], directory,
                     ', '.join('%s gives %s' % (n, d[:16]) for n, d in seen)))


def refuse_unless_committed(path, read_at=None):
 """Read this host and refuse unless it is the one committed at this one path.

 A result filed under a hardware block read on another machine is worse than a
 result with no block at all, because the block makes it look checked. The
 committed file is the claim and this is where it is tested.

 This asks about one named file. `committed_block` asks which of several is this
 host, and that is what a module with more than one machine behind it needs.
 """
 facts = read(read_at=read_at)
 recomputed = verify_block(path)[1]
 if recomputed != facts['digest']:
  raise Unreadable('the host reads %s and the facts of %s give %s, so a result '
                   'written here does not belong under that block'
                   % (facts['digest'][:16], path, recomputed[:16]))
 return facts


NOTE = ('These times were measured on one host and do not transfer to other hardware. '
  'The comparison between options is relative to this host.')


GOOD = """processor\t: 0
model name\t: Fake Core 9 at 3.00GHz
physical id\t: 0
core id\t: 0
flags\t\t: fpu avx avx2 f16c fma

processor\t: 1
model name\t: Fake Core 9 at 3.00GHz
physical id\t: 0
core id\t: 0
flags\t\t: fpu avx avx2 f16c fma

processor\t: 2
model name\t: Fake Core 9 at 3.00GHz
physical id\t: 0
core id\t: 1
flags\t\t: fpu avx avx2 f16c fma
"""

# The same host with the instructions the capacity test of the manuscript had.
# Without this second sample the flag reading could return a constant and the
# first sample alone would not tell the difference.
WITH_VNNI = GOOD.replace('f16c fma', 'f16c fma avx512f avx512_vnni')

NO_MODEL = '\n\n'.join(b for b in GOOD.split('\n\n') if b.strip()).replace('model name\t: Fake Core 9 at 3.00GHz\n', '')
NO_PROCESSOR = 'bogomips\t: 1\nvendor_id\t: nobody\n'

GOOD_MEM = 'MemTotal:       16316416 kB\nMemFree:          123456 kB\nSwapTotal:       8388608 kB\n'
NO_TOTAL = 'MemFree:          123456 kB\nSwapTotal:       8388608 kB\n'
NO_SWAP = 'MemTotal:       16316416 kB\nMemFree:          123456 kB\n'

GOOD_SMI = 'NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 580.105.08, 7.5\n'
SHORT_SMI = 'NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, 580.105.08\n'


def refuses(call, what):
 try:
  call()
 except Unreadable as problem:
  print('  refused %s: %s' % (what, problem))
  return True
 print('  FAILED: it accepted %s' % what)
 return False


def self_check():
 """Both directions. A reader that cannot refuse is not a reader."""
 ok = True
 print('a processor this reader knows')
 cpu = parse_cpuinfo(GOOD)
 print('  %s, %d socket, %d cores, %d threads' % (cpu['model'], cpu['sockets'], cpu['cores'], cpu['threads']))
 for field, want in (('sockets', 1), ('cores', 2), ('threads', 3)):
  if cpu[field] != want:
   print('  FAILED: %s read as %r and the sample says %r' % (field, cpu[field], want))
   ok = False
 if not cpu['instruction_sets']['avx2']:
  print('  FAILED: the sample carries avx2 and the reading says it does not')
  ok = False
 if cpu['instruction_sets']['avx512_vnni']:
  print('  FAILED: the sample carries no VNNI and the reading says it does')
  ok = False
 print('the same processor with the instructions this one does not have')
 other = parse_cpuinfo(WITH_VNNI)
 if not other['instruction_sets']['avx512_vnni'] or not other['instruction_sets']['avx512f']:
  print('  FAILED: the reading cannot tell the two samples apart, so it reads nothing')
  ok = False
 else:
  print('  avx512_vnni read as present, and as absent in the other sample')

 print('a memory this reader knows')
 mem = parse_meminfo(GOOD_MEM)
 print('  %.2f GiB with %.2f GiB of swap' % (mem['total_gib'], mem['swap_total_gib']))
 if mem['total_gib'] != 15.56:
  print('  FAILED: the total read as %r and the sample says 15.56' % mem['total_gib'])
  ok = False

 print('a card this reader knows')
 cards = parse_nvidia_smi(GOOD_SMI)
 print('  %s, %d MiB, driver %s, capability %s'
  % (cards[0]['name'], cards[0]['memory_total_mib'], cards[0]['driver'], cards[0]['compute_capability']))

 print('what it refuses')
 ok = refuses(lambda: parse_cpuinfo(NO_MODEL), 'a processor with no model name') and ok
 ok = refuses(lambda: parse_cpuinfo(NO_PROCESSOR), 'a cpuinfo with no processor block') and ok
 ok = refuses(lambda: parse_cpuinfo(''), 'an empty cpuinfo') and ok
 ok = refuses(lambda: parse_meminfo(NO_TOTAL), 'a memory with no total') and ok
 ok = refuses(lambda: parse_meminfo(NO_SWAP), 'a memory with no swap total') and ok
 ok = refuses(lambda: parse_nvidia_smi(''), 'a driver that listed no card') and ok
 ok = refuses(lambda: parse_nvidia_smi(SHORT_SMI), 'a driver row this reader does not know') and ok

 print('the digest ignores the moment and not the facts')
 one = read(read_at='2026-01-01T00:00:00')
 two = read(read_at='2026-12-31T23:59:59')
 if one['digest'] != two['digest']:
  print('  FAILED: two readings of this host disagree')
  ok = False
 else:
  print('  two readings an hour apart agree: %s' % one['digest'][:16])
 moved = json.loads(json.dumps(one))
 moved['cpu']['threads'] = moved['cpu']['threads'] + 1
 if agrees(moved, one):
  print('  FAILED: a block with another thread count passes as this host')
  ok = False
 else:
  print('  a block with another thread count does not pass as this host')

 print('the committed block is tested and not trusted')
 import tempfile
 with tempfile.TemporaryDirectory() as directory:
  same = Path(directory) / 'same.json'
  same.write_text(json.dumps(one))
  refuse_unless_committed(same)
  print('  a committed block of this host is accepted')
  other = Path(directory) / 'other.json'
  moved_with_its_own_digest = json.loads(json.dumps(moved))
  moved_with_its_own_digest['digest'] = digest(moved)
  other.write_text(json.dumps(moved_with_its_own_digest))
  ok = refuses(lambda: refuse_unless_committed(other),
               'a committed block of another machine') and ok
  # The same block with the digest it was read with and facts that moved since.
  # Without this case the check above could be passing on the stored field and
  # a file changed by hand would go through.
  stale = Path(directory) / 'stale.json'
  stale.write_text(json.dumps(moved))
  ok = refuses(lambda: refuse_unless_committed(stale),
               'a committed block whose facts moved and whose digest did not') and ok

 print('which of several committed blocks is this host')
 # The older machine is built from this one by moving the two memory facts, so
 # the two blocks differ in what actually differed between the hosts and the
 # question is the one a module faces: two blocks beside each other, one of them
 # this host.
 older = json.loads(json.dumps(one))
 # DERIVED FROM THIS HOST AND NOT WRITTEN DOWN. The two memory facts were
 # literals, 15.52 and 11.88, chosen because they were another machine's. The
 # card this module measures on was swapped back on 4 December 2026 and those
 # are now the facts of this host, so the block the case calls another machine
 # became this one and the refusal below accepted. A fixture that means "not
 # this host" is built by moving a fact of this host.
 older['memory'] = dict(one['memory'])
 older['memory']['total_gib'] = round(one['memory']['total_gib'] + 1.0, 2)
 older['memory']['swap_total_gib'] = round(
  one['memory']['swap_total_gib'] + 1.0, 2)
 older['digest'] = digest(older)
 if older['digest'] == one['digest']:
  raise SystemExit('the older machine of the self-check has this host\'s '
                   'digest, so every case below it asks nothing')
 with tempfile.TemporaryDirectory() as directory:
  room = Path(directory)
  (room / 'HOST.json').write_text(json.dumps(older))
  (room / 'HOST-newer.json').write_text(json.dumps(one))
  picked, name = committed_block(room)
  if name != 'HOST-newer.json':
   print('  FAILED: this host picked %s out of two' % name)
   ok = False
  else:
   print('  this host picked HOST-newer.json out of two')
  if picked['digest'] != one['digest']:
   print('  FAILED: it returned a reading that is not this host')
   ok = False
  # The condition that matters when a machine is replaced: the host that
  # produced the older results still picks the block it filed them under, out of
  # the same directory. This is asked as that host and not as this one, which is
  # why the selector takes a reading.
  kept, kept_name = committed_block(room, facts=older)
  if kept_name != 'HOST.json':
   print('  FAILED: the older machine picked %s and its own block is HOST.json' % kept_name)
   ok = False
  else:
   print('  the older machine picks HOST.json out of the same two, so replacing'
         ' a machine does not move an old result')
  if kept['digest'] != older['digest']:
   print('  FAILED: it returned a reading that is not the older machine')
   ok = False
  # A block changed after it was read refuses even when another block in the
  # same directory is this host, because every block is verified before any is
  # matched.
  (room / 'HOST-stale.json').write_text(json.dumps(moved))
  ok = refuses(lambda: committed_block(room),
               'a directory holding a block whose facts moved, next to a good one') and ok

 print('what the selector refuses')
 with tempfile.TemporaryDirectory() as directory:
  ok = refuses(lambda: committed_block(Path(directory)),
               'a results directory with no block in it') and ok
  only_older = Path(directory) / 'HOST.json'
  only_older.write_text(json.dumps(older))
  ok = refuses(lambda: committed_block(Path(directory)),
               'a directory whose only block is another machine') and ok
 return ok


def main():
 parser = argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--self-check', action='store_true')
 parser.add_argument('--write', metavar='PATH', help='write the block as json')
 parser.add_argument('--require-gpu', action='store_true', help='refuse a reading with no card')
 args = parser.parse_args()
 if args.self_check:
  return 0 if self_check() else 1
 import datetime
 facts = read(require_gpu=args.require_gpu,
    read_at=datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
 text = json.dumps(facts, indent=2, sort_keys=True) + '\n'
 if args.write:
  Path(args.write).write_text(text)
  print('written: %s' % args.write)
 else:
  sys.stdout.write(text)
 return 0


if __name__ == '__main__':
 raise SystemExit(main())
