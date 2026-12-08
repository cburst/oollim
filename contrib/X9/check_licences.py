#!/usr/bin/env python3
"""The licence claims of this module, against the installed distributions.

AMENDMENT-1.md and the README make claims about four packages: what licence
each carries, where the statement is, and which one keeps G2 out of anything
the release ships. Every one of those claims was true when it was written and
none was checkable afterwards, which is the same gap this module closed for
its figures.

This reads the metadata of the installed distributions and refuses when a
claim does not hold. It is a check against AN INSTALLATION of the pinned
versions and not against the index: a reader with different versions gets a
refusal naming the version, which is the honest answer, because a licence
claim about 0.1.3 says nothing about 0.2.

What it cannot check: whether the licence file is the licence the author
intended, or whether a classifier and a file that disagree are a mistake. It
reports what each says and leaves that reading to the prose.
"""
import argparse
import hashlib
import importlib.metadata as metadata
import io
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# WHAT THE PROSE CLAIMS, as the thing to check rather than as a comment.
# version: the pinned version, refused if the installed one differs.
# says: a phrase that has to appear in the licence FILE, if one is claimed.
# field_absent: the licence FIELD carries no licence, which the prose reads as
#   a gap in the metadata and not as an absence of a licence.
# classifier: a phrase that has to appear in a licence classifier.
CLAIMS = {
 'g2p_en': {'version': '2.1.0',
            'says': 'Apache License',
            'why': 'G2 itself, Apache 2.0, which a reader must not read as '
                   'the GPL component'},
 'distance': {'version': '0.1.3',
              'says': 'GNU GENERAL PUBLIC LICENSE',
              'field_absent': True,
              'classifier': 'General Public License',
              'why': 'the constraint that keeps G2 out of anything the '
                     'release ships, which lives HERE and not in g2p_en'},
 'phonetisaurus': {'version': '0.3.0',
                   'field_says': 'UNKNOWN',
                   'classifier': 'MIT License',
                   'why': 'G1, whose package metadata states UNKNOWN while '
                          'the repackaging and the upstream project both '
                          'carry a licence file, read at the source'},
}

REQUIRES = {'g2p_en': 'distance'}


def licence_files(dist):
 """Every file of a distribution that reads as a licence."""
 out = []
 for path in dist.files or ():
  name = os.path.basename(str(path)).lower()
  if name.startswith(('licen', 'copying')) and 'dist-info' in str(path):
   out.append(path)
 return out


def main():
 ap = argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 if a.self_check:
  return self_check()

 bad = []
 said = []
 for name, claim in sorted(CLAIMS.items()):
  try:
   dist = metadata.distribution(name)
  except metadata.PackageNotFoundError:
   bad.append('%s is not installed, so the licence this module claims for it '
              'cannot be checked here. It is %s'
              % (name, claim['why']))
   continue
  version = dist.version
  if version != claim['version']:
   bad.append('%s is installed at %s and this module pinned %s. A licence '
              'claim about %s says nothing about %s'
              % (name, version, claim['version'], claim['version'], version))
   continue

  field = (dist.metadata.get('License') or '').strip()
  classifiers = [c for c in (dist.metadata.get_all('Classifier') or [])
                 if 'License' in c]

  if claim.get('field_absent') and field and field.upper() != 'UNKNOWN':
   bad.append('%s: this module reads its licence field as carrying no '
              'licence, and it reads %r' % (name, field[:60]))
  if claim.get('field_says') and claim['field_says'].upper() not in field.upper():
   bad.append('%s: this module says its licence field reads %r and it reads '
              '%r' % (name, claim['field_says'], field[:60]))
  if claim.get('classifier'):
   if not any(claim['classifier'].lower() in c.lower() for c in classifiers):
    bad.append('%s: this module says a classifier names %r and the '
               'classifiers are %s'
               % (name, claim['classifier'], classifiers or 'none'))

  found = licence_files(dist)
  if claim.get('says'):
   if not found:
    bad.append('%s: this module quotes its licence FILE and the distribution '
               'carries none, so the quotation has no source here' % name)
   else:
    texts = {}
    for path in found:
     # VIA locate(), NOT read_text. dist.read_text resolves a name against
     # the dist-info directory, and the names dist.files gives are already
     # relative to site-packages, so passing one back returned nothing and
     # the checker reported that a licence file carrying the Apache text
     # carries no Apache text. A check that reads the wrong file is worse
     # than no check: it accuses the document.
     where = path.locate()
     try:
      texts[str(path)] = io.open(str(where), encoding='utf-8',
                                 errors='replace').read()
     except OSError as problem:
      bad.append('%s: %s is listed in the distribution and %s cannot be '
                 'opened, %s' % (name, path, where, type(problem).__name__))
    if texts and not any(claim['says'].lower() in body.lower()
                         for body in texts.values()):
     bad.append('%s: this module says its licence file carries %r and none of '
                '%s does' % (name, claim['says'], sorted(texts)))
    for path, body in sorted(texts.items()):
     if claim['says'].lower() in body.lower():
      said.append('%-14s %-9s %s, %d lines, sha256 %s'
                  % (name, version, claim['says'],
                     len(body.splitlines()),
                     hashlib.sha256(body.encode('utf-8')).hexdigest()[:12]))
      break
  else:
   said.append('%-14s %-9s field %r, classifier %s'
               % (name, version, field or '(absent)',
                  classifiers[0].split('::')[-1].strip() if classifiers
                  else 'none'))

 # THE DEPENDENCY THE WHOLE CONSTRAINT RESTS ON. "g2p_en requires distance" is
 # the step from a permissive package to a GPL one, and it is the one claim a
 # reader cannot check by looking at either package alone.
 for holder, needed in sorted(REQUIRES.items()):
  try:
   requires = metadata.distribution(holder).metadata.get_all('Requires-Dist')
  except metadata.PackageNotFoundError:
   continue
  if not any(needed in (r or '').lower() for r in (requires or ())):
   bad.append('%s does not require %s in its own Requires-Dist, and the '
              'licence constraint this module records rests on that step: %s'
              % (holder, needed, requires or 'no requirements listed'))
  else:
   said.append('%-14s %-9s requires %s, which is the step the constraint '
               'rests on' % (holder, '', needed))

 # AND THE PROSE HAS TO SAY IT. A check that passes while the document says
 # something else is not a check on the document.
 # FLATTENED, because the README is hard wrapped at the paragraph and the break
 # can fall between any two words. It fell inside "Apache 2.0", so this rule
 # refused a README that says exactly what it asks for. Every search below reads
 # the flattened text.
 readme = ' '.join(io.open(os.path.join(HERE, 'README.md'),
                           encoding='utf-8').read().split())
 if 'Apache 2.0' not in readme and 'Apache License' not in readme:
  bad.append('the README does not say g2p_en is Apache, so a reader meets the '
             'words "a licence constraint" with nothing saying where it lives')
 if not re.search(r'`?distance`?\s*0\.1\.3', readme):
  bad.append('the README does not name distance 0.1.3, which is where the '
             'constraint actually lives')

 for line in said:
  print(' ' + line)
 print('%d refusal(s) over %d claim(s) about %d package(s)'
       % (len(bad), len(said), len(CLAIMS)))
 for problem in bad:
  print(' -', problem)
 return 1 if bad else 0


def self_check():
 """The checker refuses a claim that does not hold, shown on each kind."""
 said = []

 def case(text):
  said.append(text)
  print(' %d. %s' % (len(said), text))

 import contextlib
 import copy
 real = copy.deepcopy(CLAIMS)

 # THE BASELINE HAS TO PASS FIRST, or every plant below refuses for a reason
 # that has nothing to do with the plant. On a machine without these three
 # packages installed, each plant refuses with "is not installed" and this
 # self-check reported five cases proved, having proved nothing. A plant is
 # only evidence when the thing it changes is the reason for the refusal.
 sink = io.StringIO()
 with contextlib.redirect_stdout(sink):
  baseline = main_body()
 if baseline != 0:
  raise SystemExit(
      'the claims of this module do not hold on this machine, so no plant '
      'below would prove anything: each one would refuse for the same reason '
      'the baseline does. Install %s and run this again. What the baseline '
      'says:\n%s' % (', '.join('%s==%s' % (name, claim['version'])
                               for name, claim in sorted(CLAIMS.items())),
                     sink.getvalue()))
 case('the claims hold on this machine before any plant, so a refusal below '
      'is caused by the plant and not by a package that is missing')
 plants = [
  ('a version that is not installed', 'distance', 'version', '9.9.9'),
  ('a phrase no licence file carries', 'g2p_en', 'says', 'WTFPL'),
  ('a classifier no package names', 'distance', 'classifier', 'Zlib'),
  ('a licence field claim that is wrong', 'phonetisaurus', 'field_says',
   'Apache'),
 ]
 for text, package, key, value in plants:
  CLAIMS.clear()
  CLAIMS.update(copy.deepcopy(real))
  CLAIMS[package][key] = value
  import contextlib
  sink = io.StringIO()
  with contextlib.redirect_stdout(sink):
   code = main_body()
  if code == 0:
   raise AssertionError('%s passed, and it must not' % text)
  case('%s refuses' % text)

 CLAIMS.clear()
 CLAIMS.update(real)
 # A package that is not installed refuses too, rather than being skipped.
 CLAIMS['a-package-that-does-not-exist'] = {'version': '1.0',
                                            'why': 'a plant'}
 import contextlib
 sink = io.StringIO()
 with contextlib.redirect_stdout(sink):
  code = main_body()
 if code == 0:
  raise AssertionError('an absent package passed, and it must not')
 case('a package that is not installed refuses rather than being skipped, '
      'because a licence that cannot be read is not a licence that is fine')
 del CLAIMS['a-package-that-does-not-exist']

 print('self-check ok: %d cases' % len(said))
 return 0


def main_body():
 """main() without the argument parsing, so the self-check can call it."""
 argv = sys.argv
 sys.argv = [argv[0]]
 try:
  return main()
 finally:
  sys.argv = argv


if __name__ == '__main__':
 raise SystemExit(main())
