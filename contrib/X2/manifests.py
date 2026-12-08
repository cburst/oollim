#!/usr/bin/env python3
"""Read a manifest of recordings whose paths are not this machine's.

A manifest is both data and an input. The twenty recordings of the identity
proof and the fifty of the per-utterance cost are written down so that a figure
can be reproduced over the same recordings, and the file that writes them down
carried the absolute path of this machine, user name and all. Those paths are
rewritten into the marker every public branch uses, which is right for a log
and wrong for a file something opens: a manifest full of markers cannot be
read, and on 18 November 2026 one was rewritten while a proof was reading it.

So the paths are stored without a machine in them and resolved here, at run
time, against the work directory. Four forms are accepted, because the
manifests on disk carry two of them and a corpus that moves carries the others:

    <repo>/work/corpus/extracted/...   the marker the public branches use
    work/corpus/extracted/...          the same path without it
    corpus/extracted/...               relative to the work directory
    /somewhere/corpus/extracted/...    an absolute path, kept as it is

And the resolution is checked rather than assumed. Every row of these manifests
carries `audio_sha256`, so the file that was found is compared against the file
that was recorded, and a run stops on the first disagreement instead of
measuring a different recording under a recorded identifier. That check is the
reason this is worth a module: a path rule without it would silently open
whatever happens to be at the resolved path.

    python contrib/X2/manifests.py --self-check
    python contrib/X2/manifests.py --manifest .../manifest.json --print 3
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The marker of the project root on the public branches. It is matched here
# and never written by this file.
MARKER = '<repo>'

# The environment variable that names the work directory when it cannot be
# derived, in the shape the other runners of this project use for the same job.
WORK_VARIABLE = 'OOLLIM_WORK'


def work_directory(given=None):
 """The work directory: the argument, the environment, or the tree above this.

 Derived rather than written down, so this file carries no absolute path of its
 own and a second machine can use it. The work directory is the nearest
 ancestor named work that holds the corpus, which is found by walking up from
 this file rather than by counting levels.
 """
 if given:
  root = Path(given).expanduser().resolve()
  if not root.is_dir():
   raise SystemExit(f'{root} is not a directory, so the recordings of a '
                    f'manifest cannot be found under it')
  return root
 from_environment = os.environ.get(WORK_VARIABLE)
 if from_environment:
  return work_directory(from_environment)
 for parent in HERE.parents:
  if parent.name == 'work' and (parent / 'corpus').is_dir():
   return parent
 raise SystemExit(
     f'no ancestor of {HERE} is a work directory holding a corpus, so the '
     f'recordings of a manifest cannot be found. Give --corpus-root, or set '
     f'{WORK_VARIABLE}')


def rooted(audio_path, work):
 """One audio path of a manifest, as a path on this machine."""
 text = str(audio_path)
 if text.startswith(MARKER + '/'):
  text = text[len(MARKER) + 1:]
 candidate = Path(text)
 if candidate.is_absolute():
  return candidate
 parts = candidate.parts
 if parts and parts[0] == 'work':
  return work.joinpath(*parts[1:])
 return work / candidate


def digest(path, blocks=1 << 20):
 """The sha256 of a file, read in blocks, as the release computes it."""
 out = hashlib.sha256()
 with open(path, 'rb') as handle:
  for block in iter(lambda: handle.read(blocks), b''):
   out.update(block)
 return out.hexdigest()


def resolve(rows, work, check=True):
 """The rows with a path this machine can open, each one checked.

 The check is the point. A path rule that resolved to the wrong file would
 measure one recording under another's identifier, and the manifests of this
 module all carry the digest of the audio they were written from.
 """
 out, missing, wrong = [], [], []
 for row in rows:
  if 'audio_path' not in row:
   raise SystemExit(f'a row with keys {sorted(row)[:6]} carries no audio_path, '
                    f'so there is nothing to resolve')
  found = rooted(row['audio_path'], work)
  if not found.is_file():
   missing.append((row.get('recording_id', '?'), str(found)))
   continue
  if check and row.get('audio_sha256'):
   got = digest(found)
   if got != row['audio_sha256']:
    wrong.append((row.get('recording_id', '?'), str(found)))
    continue
  out.append({**row, 'audio_path': str(found)})
 if missing:
  raise SystemExit(
      f'{len(missing)} of {len(rows)} recordings are not where the manifest '
      f'puts them, the first being {missing[0][0]} at {missing[0][1]}. The work '
      f'directory in use is {work}')
 if wrong:
  raise SystemExit(
      f'{len(wrong)} of {len(rows)} recordings are at the resolved path with '
      f'another digest, the first being {wrong[0][0]} at {wrong[0][1]}. The '
      f'manifest records what it was written from, so this is a different file '
      f'under a recorded identifier and no figure from it would be about the '
      f'recording it names')
 return out


def load(path, corpus_root=None, check=True):
 """The rows of a manifest, resolved against this machine and checked."""
 loaded = json.loads(Path(path).read_text())
 rows = loaded['rows'] if isinstance(loaded, dict) else loaded
 if not rows:
  raise SystemExit(f'{path} holds no rows')
 return resolve(rows, work_directory(corpus_root), check=check)


def written_form(audio_path, work):
 """A path as it is written down: the marker form, which carries no machine."""
 text = str(audio_path)
 if text.startswith(MARKER + '/'):
  return text
 candidate = Path(text)
 if candidate.is_absolute():
  try:
   return f'{MARKER}/{work.name}/{candidate.relative_to(work)}'
  except ValueError:
   raise SystemExit(f'{candidate} is not under the work directory {work}, so '
                    f'it cannot be written down without a machine in it')
 return f'{MARKER}/{work.name}/{candidate}'


def self_check():
 """Every form, the round trip, and both refusals, in a tree of two files."""
 import tempfile
 with tempfile.TemporaryDirectory() as box:
  work = Path(box) / 'work'
  audio = work / 'corpus/extracted/speechocean762/WAVE/SPEAKER0003'
  audio.mkdir(parents=True)
  one = audio / '000030012.WAV'
  one.write_bytes(b'not really audio, but a file with a digest')
  recorded = digest(one)
  relative = 'corpus/extracted/speechocean762/WAVE/SPEAKER0003/000030012.WAV'

  # The four forms resolve to the same file.
  for form in (f'{MARKER}/work/{relative}', f'work/{relative}', relative,
               str(one)):
   got = rooted(form, work)
   assert got == one, (form, got)

  # And the written form comes back from the absolute path, so a manifest can
  # be written without a machine in it and read on another one.
  assert written_form(str(one), work) == f'{MARKER}/work/{relative}'
  assert written_form(f'{MARKER}/work/{relative}', work) == f'{MARKER}/work/{relative}'
  try:
   written_form('/elsewhere/audio.WAV', work)
   raise AssertionError('a path outside the work directory was written down')
  except SystemExit as problem:
   assert 'not under the work directory' in str(problem), problem

  rows = [{'recording_id': '000030012', 'audio_path': f'{MARKER}/work/{relative}',
           'audio_sha256': recorded, 'duration_s': 3.34}]
  out = resolve(rows, work)
  assert out[0]['audio_path'] == str(one), out
  assert out[0]['duration_s'] == 3.34, 'the other fields are kept'

  # A recording that is not there is refused by name, with the work directory
  # in the message, because the first guess is always the wrong root.
  absent = [{'recording_id': 'absent', 'audio_path': f'{relative}x',
             'audio_sha256': recorded}]
  try:
   resolve(absent, work)
   raise AssertionError('a missing recording was accepted')
  except SystemExit as problem:
   assert 'not where the manifest puts them' in str(problem), problem
   assert str(work) in str(problem), 'the message names the root in use'

  # A file at the resolved path with another digest is the failure that matters,
  # because it is the one a path rule alone cannot see.
  one.write_bytes(b'a different file at the same path')
  try:
   resolve(rows, work)
   raise AssertionError('a different file under a recorded identifier passed')
  except SystemExit as problem:
   assert 'another digest' in str(problem), problem
  # And the check can be turned off only deliberately, which the caller says.
  assert resolve(rows, work, check=False)[0]['audio_path'] == str(one)

  # A row with no path at all, and a manifest with no rows.
  try:
   resolve([{'recording_id': 'x'}], work)
   raise AssertionError('a row with no audio_path was accepted')
  except SystemExit as problem:
   assert 'carries no audio_path' in str(problem), problem
  empty = Path(box) / 'empty.json'
  empty.write_text('{"rows": []}')
  try:
   load(empty, corpus_root=work)
   raise AssertionError('an empty manifest was accepted')
  except SystemExit as problem:
   assert 'holds no rows' in str(problem), problem

  # A root that is not a directory, named rather than guessed at.
  try:
   work_directory(str(one))
   raise AssertionError('a file was accepted as the work directory')
  except SystemExit as problem:
   assert 'is not a directory' in str(problem), problem
 print('self-check ok: the marker form, the work-relative form, the corpus '
       'relative form and an absolute path all resolve to one file, the written '
       'form comes back without a machine in it, and a missing recording, a '
       'file with another digest at the resolved path, a row with no path, an '
       'empty manifest and a root that is not a directory are each refused by '
       'name')


def main():
 ap = argparse.ArgumentParser(description=__doc__,
                              formatter_class=argparse.RawDescriptionHelpFormatter)
 ap.add_argument('--manifest', type=Path)
 ap.add_argument('--corpus-root', default=None,
                 help=f'the work directory holding the corpus. Derived from the '
                      f'location of this file when it is not given, or taken '
                      f'from {WORK_VARIABLE}')
 ap.add_argument('--print', type=int, default=0,
                 help='print this many resolved rows')
 ap.add_argument('--no-check', action='store_true',
                 help='do not compare each file against its recorded digest. '
                      'The check is the reason this module exists, so turning '
                      'it off is recorded in the output of whatever uses it')
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  self_check()
  return
 if not a.manifest:
  ap.error('--manifest is needed unless --self-check is passed')
 rows = load(a.manifest, a.corpus_root, check=not a.no_check)
 print(f'{len(rows)} recordings resolved under '
       f'{work_directory(a.corpus_root)}'
       f'{"" if not a.no_check else ", digests not checked"}')
 for row in rows[:a.print]:
  print(f"  {row.get('recording_id', '?')}  {row['audio_path']}")


if __name__ == '__main__':
 main()
