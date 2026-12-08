"""Ties every figure of contrib/X2/README.md to the record it comes from.

WHY THIS EXISTS. A derivation written out by hand is the thing a checker is
for. Every figure of the README is recomputed here from a record of this
module, and a figure that cannot be tied to a record is a refusal rather than
an entry on a list.

THE SENTENCE IS THE UNIT, NOT THE LINE. These documents are hard wrapped, so a
figure and its unit sit on different lines. Every rule flattens whitespace
first. And presence is not agreement: a rule that asks the document for a
string is satisfied by any other occurrence of it, so each rule binds to the
sentence or the table row that makes the claim.

ITS OWN COVERAGE IS MEASURED. The sieve at the end refuses a figure of the README
that no rule above claimed, and prints how many of the README's figures each arm
accounts for, because a sieve whose reach is unstated is not a check.
"""

import io
import json
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = os.path.join(HERE, 'README.md')


def read(*parts):
 with io.open(os.path.join(HERE, *parts), encoding='utf-8') as handle:
  return json.load(handle)


# WHERE THE CARD IS READ FROM. The self-check plants into a copy in a
# temporary directory and points this at it, so the committed document is never
# written: an interrupted run used to leave the planted copy on disk, and the
# docstring claimed a copy that the code did not make.
READING = {'card': CARD, 'family': None}


def text(*parts):
 where = os.path.join(HERE, *parts)
 if where == CARD:
  where = READING['card']
 elif parts[-1] == 'NOTE.md' and READING['family'] is not None:
  where = READING['family']
 with io.open(where, encoding='utf-8') as handle:
  return handle.read()


def flat(blob):
 return ' '.join(blob.split())


def sentences(blob):
 """The README's sentences and table rows, each flattened."""
 out = []
 for line in blob.split('\n'):
  if line.strip().startswith('|'):
   out.append(flat(line))
 for piece in re.split(r'(?<=[.!?])\s+', flat(re.sub(r'^\|.*$', '', blob,
                                                     flags=re.M))):
  if piece.strip():
   out.append(piece.strip())
 return out


def count(value):
 """How many, whether the record stores the number or the things."""
 if isinstance(value, int):
  return value
 if isinstance(value, (list, tuple, dict, set)):
  return len(value)
 raise SystemExit('a count was expected and the record holds %r' % (value,))


def number(n):
 """A count written as a digit, with a comma, or as an English word."""
 words = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
          6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten',
          13: 'thirteen', 15: 'fifteen', 20: 'twenty', 23: 'twenty three',
          38: 'thirty eight', 42: 'forty two', 46: 'forty six',
          47: 'forty seven', 56: 'fifty six', 66: 'sixty six',
          79: 'seventy nine', 81: 'eighty one', 126: 'a hundred and twenty six'}
 forms = [r'\b%d\b' % n, r'\b%s\b' % '{:,}'.format(n)]
 if n in words:
  forms.append(r'\b%s\b' % words[n].replace(' ', r'\s+'))
 return '(?:%s)' % '|'.join(sorted(set(forms)))


def about(said, *needles):
 """The sentences of the README that carry every one of these patterns."""
 out = []
 for one in said:
  if all(re.search(pattern, one, re.I) for pattern in needles):
   out.append(one)
 return out


def require(bad, said, patterns, claim, what, several=False,
            document='README'):
 """Refuses unless the sentence of the README that makes this claim carries it.

 PRESENCE IS NOT AGREEMENT, and a loose needle turns one into the other. The
 rule for the threads of the machine searched for "the machine" and so matched
 both the sentence that describes it and a limit that says a rate is faster on
 "the machine named under Dependencies". The second holds 19.4, the first held
 eight threads, and because any holder agreeing was enough, a planted thread
 count passed on the strength of a sentence about something else.

 So one holder is the normal case and two is a refusal: a rule that cannot say
 which sentence claims a figure is not checking that sentence. Where a claim
 belongs to more than one sentence on purpose, the caller says several=True and
 then every holder has to carry it.
 """
 holders = about(said, *patterns)
 if not holders:
  bad.append('no sentence of the %s makes the claim about %s, so %s is '
             'derived here and stated nowhere' % (document, what, claim))
  return []
 if len(holders) > 1 and not several:
  bad.append('%d sentences of the %s answer the search for %s, so this rule '
             'cannot say which one claims %s: %r and %r'
             % (len(holders), document, what, claim, holders[0][:90],
                holders[1][:90]))
  return holders
 missing = [one for one in holders if not re.search(claim, one, re.I)]
 if missing:
  bad.append('the sentence of the %s about %s does not state %s: %r'
             % (document, what, claim, missing[0][:150]))
 return holders


PLANTS = (
 ('8.228 GiB', '8.328 GiB', 'a peak of the cost table moved by a tenth'),
 ('A3 fails it in all 10 test readings', 'A3 fails it in all 9 test readings',
  'how many test readings of A3 there are'),
 ('4 to 44 of the 81 cells', '4 to 43 of the 81 cells',
  'the most cells a reading of A3 fails'),
 ('4 to 44 of the 81 cells', '5 to 44 of the 81 cells',
  'the fewest cells a reading of A3 fails'),
 ('and reads above A0 in both peak replicates',
  'and reads below A0 in both peak replicates',
  'the direction of the A3 peaks against A0'),
 ('fails 56', 'fails 55', 'the count of cells A2 fails'),
 ('23 fall outside', '24 fall outside', 'the count of rates outside the band'),
 ('22 faster on the machine named under Dependencies',
  '22 faster on the machine named under Dependencies, a share of 47.8 per cent,',
  'a figure no record carries, added to a sentence that is otherwise right'),
 # THE AGE TEST, every figure of it, each with a plant of its own because a
 # wrong digit in any one of them reads as a result.
 ('from 0.094 to 0.178 points', 'from 0.094 to 0.187 points',
  "the digits of A4's coefficient transposed"),
 ('interval of 0.045 to 0.125', 'interval of 0.035 to 0.125',
  'the low end of the interval, which decides whether it clears the margin'),
 ('above the margin of 0.04', 'above the margin of 0.03',
  'the margin the interval is compared against'),
 ('Holm rejects three nearly identical', 'Holm rejects four nearly identical',
  'how many rules Holm rejects at the primary resampling'),
 ('and two in the check at 20,000', 'and three in the check at 20,000',
  'how many of them survive the larger resampling'),
 ('prosody by 0.025 to 0.029', 'prosody by 0.026 to 0.029',
  'what A5 moves the prosody coefficient by'),
 ('Accuracy rejects nothing', 'Accuracy rejects one',
  'the accuracy family, which rejects none'),
 ('moves no cell by more than 1e-7', 'moves no cell by more than 1e-9',
  'the bound on A1, tightened past what the record supports'),
 ('126 age cells read', '128 age cells read', 'how many cells were read',
  'NOTE.md'),
 ('38 exclude zero', '36 exclude zero', 'how many intervals exclude zero',
  'NOTE.md'),
 # AND THE SENTENCE THAT SAYS WHAT THE 38 ARE, in full, so that a count near
 # the letters exclud cannot stand in for the claim that they exclude zero.
 ('Of the 126 age cells read on this partition, 38 exclude zero before any '
  'correction for multiplicity.',
  'The census holds 126 cells and excludes 38 of them, each with the reason.',
  'the census described as excluding the 38 cells it read', 'NOTE.md'),
 # THE DATED NOTE, without which the figures above it cannot be judged.
 ('This test was read twice.', 'This test was read once.',
  'the note that says the test was read twice'),
 ('Amendment 13 fixed the family of 13 after', 'Amendment 13 fixed the family of 13 before',
  'that the family was fixed after some of its members had been read'),
 # THE MACHINE, which no document of this request held before.
 ('an Intel i5-10400F', 'an Intel i5-10500F', 'the processor'),
 ('15.52 GiB of memory', '15.25 GiB of memory',
  'the memory of the machine'),
 ('four threads', 'eight threads', 'the threads'),
 ('an 11 GiB ceiling', 'an 12 GiB ceiling',
  'the ceiling on the process'),
 ('of the 18 and over group', 'of the 17 and over group',
  'the age split, which the code that formed the groups fixes'),
 # THE MEMORY MARGINS, including A0's, which is a margin and not a verdict:
 # the card states it against the spread between two replicates.
 ('by 2.0 and 2.2 GiB', 'by 2.0 and 2.4 GiB', "A1's margin"),
 ('over it by 0.23 and 0.24 GiB', 'over it by 0.03 and 0.04 GiB',
  "A0's margin, moved below the spread it is compared against"),
 ('up to 0.20 GiB in this window', 'up to 0.02 GiB in this window',
  'the spread between two replicates'),
 # THE SUBSTITUTION THE CARD DECLARES, which is a count of the document and
 # not of anything on disk, so a wrong number would otherwise read as prose.
 ('the word is replaced in 10 places', 'the word is replaced in 9 places',
  'how many places the retake protocol names the other job'),
 ('amendments 12 and 13 in 4 places', 'amendments 12 and 13 in 5 places',
  'how many places the two amendments carry the substituted word'),
 # THE TEST READING. Each of its four figures is a count of records on disk,
 # so each gets a plant.
 ('all 81 cells in each of ten readings', 'all 81 cells in each of nine readings',
  'how many test readings there are'),
 ('two head arms by five selection rules', 'two head arms by six selection '
  'rules', 'how many selection rules the test readings cover'),
 ('On the test partition A1 is equivalent in all 81',
  'On the test partition A1 is equivalent in all 80',
  'the census of a test reading'),
 # AND THE A4 REREAD, whose count excluding zero moved from 9 to 10.
 ('A2 fails 56 and A4 fails 47', 'A2 fails 56 and A4 fails 48',
  "A4's count of failing cells after the reread"),
)


def self_check():
 """Each plant has to be refused, and the clean README has to pass.

 A CHECK THAT CANNOT FAIL IS NOT A CHECK. Each plant is written to a copy of
 the README in a temporary directory and the reader is pointed at that copy, so
 the committed document is never written and an interrupted run leaves nothing
 behind. The records are read from this module, so only the document changes.
 """
 import shutil
 import tempfile
 from pathlib import Path
 original = text('README.md')
 ok = True
 work = tempfile.mkdtemp(prefix='x2-card-')
 copy = Path(work, 'README.md')
 try:
  READING['card'] = str(copy)
  held = {'README.md': original,
          'NOTE.md': text('results', 'csd-family-2026-12-06', 'NOTE.md')}
  for case in PLANTS:
   old, new, why = case[0], case[1], case[2]
   name = case[3] if len(case) > 3 else 'README.md'
   body = held[name]
   needle = re.compile(r'\s+'.join(re.escape(word) for word in old.split()))
   found = needle.findall(body)
   if len(found) != 1:
    print('  FAILED: %s holds %d copy(ies) of %r, so this plant cannot '
          'say anything' % (name, len(found), old))
    ok = False
    continue
   planted = needle.sub(lambda hit: new, body, count=1)
   if planted == body:
    print('  FAILED: planting %r changed nothing' % old)
    ok = False
    continue
   where = Path(work, name)
   where.write_text(planted, encoding='utf-8')
   READING['card'] = str(copy) if name == 'README.md' else CARD
   READING['family'] = str(where) if name == 'NOTE.md' else None
   if name == 'README.md':
    copy.write_text(planted, encoding='utf-8')
   code = main(quiet=True)
   if code == 0:
    print('  FAILED: %s passed when %s was planted' % (why, old))
    ok = False
   else:
    print('  refused when %s was planted' % why)
  # AND THE COMMITTED DOCUMENT HAS TO BE WHAT PASSES, not the copy, so the
  # override goes back before the clean run below.
 finally:
  READING['card'] = CARD
  READING['family'] = None
  shutil.rmtree(work, ignore_errors=True)
 if main(quiet=True) != 0:
  print('  FAILED: the README as committed does not pass')
  ok = False
 else:
  print('  the README as committed passes')
 print('self-check %s: %d plant(s)' % ('ok' if ok else 'FAILED', len(PLANTS)))
 return 0 if ok else 1


def main(quiet=False):
 bad = []
 said = sentences(text('README.md'))
 claimed = set()

 def claim(value):
  claimed.add(value)
  return value

 # THE CORPUS READING OF THE RELEASED PATH.
 sdpa = read('results', 'sdpa-compare-2026-12-05', 'comparison.json')
 require(bad, said, [r'recording', r'training partition|exactly zero'],
         number(sdpa['recordings']), 'how many recordings were read')
 claim(str(sdpa['recordings']))
 claim('{:,}'.format(sdpa['recordings']))
 worst = max(b['difference']['max'] for b in sdpa['by_block'].values())
 if worst != 0.0:
  bad.append('the README says the difference is exactly zero in every block and '
             'the record\'s largest is %r' % worst)
 blocks = len(sdpa['by_block'])
 constructs = len(sdpa['by_construct'])
 require(bad, said, [r'exactly zero'], number(blocks), 'how many blocks')
 require(bad, said, [r'exactly zero'], number(constructs), 'how many constructs')
 control = sdpa['control']
 if control['largest'] != 0.0:
  bad.append('the control block %s reads %r and the README says it reads zero'
             % (control['block'], control['largest']))
 require(bad, said, [r'control block'], re.escape(control['block']),
         'the control block')
 claim(control['block'])

 # THE PREDICTIONS OF THAT READING, counted from its note's table and not from
 # a number in the prose, because the count is what the table says.
 note = text('results', 'sdpa-compare-2026-12-05', 'SDPA-COMPARE-NOTE.md')
 rows = [line for line in note.split('\n')
         if line.strip().startswith('|') and '---' not in line]
 outcomes = [r for r in rows
             if re.search(r'\bholds\b|\bfails\b|\bfailed\b|\bheld\b', r, re.I)]
 failed = [r for r in outcomes if re.search(r'\bfails\b|\bfailed\b', r, re.I)]
 if not outcomes:
  bad.append('the note of the corpus reading holds no table of prediction '
             'outcomes, so the README\'s count of failures rests on nothing')
 else:
  require(bad, said, [r'predictions registered before the comparison was first\s+read'],
          number(len(failed)), 'how many of that reading\'s predictions failed')
  require(bad, said, [r'predictions registered before the comparison was first\s+read'],
          number(len(outcomes)), 'how many predictions that reading had')
  claim(str(len(failed)))
  claim(str(len(outcomes)))

 # THE EQUIVALENCE RULE OF AMENDMENT 3.
 first = None
 for option, expect in (('A1', 0), ('A2', 56), ('A4', 47)):
  body = read('results', 'equivalence-a1-2026-12-04',
              'equivalence-%s.json' % option)
  if count(body['failures']) != expect:
   bad.append('%s fails %r cells in the record and this program expected %d, '
              'so one of the two is stale'
              % (option, count(body['failures']), expect))
  if first is None:
   first = body
  for key in ('level', 'resamples', 'cells'):
   if body[key] != first[key]:
    bad.append('%s was read at %s %r and A1 at %r, so they do not share a '
               'table' % (option, key, body[key], first[key]))
  if option != 'A1':
   # THE SENTENCE THAT COUNTS THE CELLS, and not every sentence that names the
   # option and the word. A limit now says A2 and A4 fail equivalence without
   # counting anything, and a search for the option plus "fail" answered with
   # both sentences, which leaves this rule unable to say which one claims the
   # count. The holder is the sentence that says the option fails a number.
   require(bad, said, [r'\b%s\s+fails\b' % option],
           number(count(body['failures'])),
           'how many cells %s fails' % option)
   claim(str(count(body['failures'])))
 cells = first['cells']
 require(bad, said, [r'every one of the', r'cells of amendment'],
         number(cells['total']), 'how many cells the rule has')
 require(bad, said, [r'over everybody', r'by group'],
         number(cells['overall']), 'how many cells are over everybody')
 require(bad, said, [r'over everybody', r'by group'],
         number(cells['group']), 'how many cells are by group')
 if cells['overall'] + cells['group'] != cells['total']:
  bad.append('the cells of the rule do not add up: %d over everybody and %d '
             'by group against a total of %d'
             % (cells['overall'], cells['group'], cells['total']))
 require(bad, said, [r'level'], re.escape(str(first['level'])), 'the level')
 require(bad, said, [r'speaker resamples'], number(first['resamples']),
         'how many resamples the equivalence reading used')
 for value in (cells['total'], cells['overall'], cells['group'],
               first['resamples']):
  claim(str(value))
  claim('{:,}'.format(value))
 claim(str(first['level']))

 # THE COST TABLE, every cell read from the record of that arm.
 target_gib = 8.0
 inside, outside = [], []
 for option, files in (('A0', ('cost-A0.json', 'cost-A0-b.json')),
                       ('A1', ('cost-A1.json', 'cost-A1-b.json')),
                       ('A3', ('cost-A3.json', 'cost-A3-b.json'))):
  peaks = []
  for name in files:
   body = read('results', 'retake-2026-12-05', name)
   at = [r for r in body['runs'] if r['audio_seconds'] == 120]
   if len(at) != 1:
    bad.append('%s holds %d rung(s) at 120 s and the table states one'
               % (name, len(at)))
    continue
   peaks.append(at[0]['peak_resident_gib'])
  row = [one for one in about(said, r'^\|\s*%s\s*\|' % option)
         if one.count('|') == 4]
  if not row:
   bad.append('the cost table has no row of three columns for %s, and a row '
              'of the table of what each option changes is not one' % option)
   continue
  for value in peaks:
   shown = '%.3f' % value
   if shown not in row[0]:
    bad.append('the %s row of the cost table does not state the peak %s GiB '
               'the record holds: %r' % (option, shown, row[0][:150]))
   claim(shown)
  if peaks and max(peaks) < target_gib:
   inside.append(option)
  elif peaks:
   outside.append(option)
 if inside != ['A1']:
  bad.append('the README says A1 is the only one of the three inside the target '
             'and the records put %s inside it' % (inside or 'none'))
 require(bad, said, [r'inside the', r'target'], number(int(target_gib)),
         'the target')
 claim(str(int(target_gib)))

 # The two margins the limits state, derived rather than typed.
 a1 = [r['peak_resident_gib'] for name in ('cost-A1.json', 'cost-A1-b.json')
       for r in read('results', 'retake-2026-12-05', name)['runs']
       if r['audio_seconds'] == 120]
 a3 = [r['peak_resident_gib'] for name in ('cost-A3.json', 'cost-A3-b.json')
       for r in read('results', 'retake-2026-12-05', name)['runs']
       if r['audio_seconds'] == 120]
 a0 = [r['peak_resident_gib'] for name in ('cost-A0.json', 'cost-A0-b.json')
       for r in read('results', 'retake-2026-12-05', name)['runs']
       if r['audio_seconds'] == 120]
 for value in sorted('%.1f' % (target_gib - one) for one in a1):
  require(bad, said, [r'A1 is under the'], re.escape(value), "A1's margin")
  claim(value)
 for value in sorted('%.1f' % (one - target_gib) for one in a3):
  require(bad, said, [r'A3 is\s+over it'], re.escape(value), "A3's margin")
  claim(value)
 # A0 TO TWO PLACES, because its margin is the size of the spread between two
 # replicates of one option and one place would hide that. The README said a
 # spread of "a few tenths of a gibibyte" with nothing behind it; the spread is
 # measured here from the pairs the record holds.
 for value in sorted('%.2f' % (one - target_gib) for one in a0):
  require(bad, said, [r'A0 is\s+over it'], re.escape(value), "A0's margin")
  claim(value)
 spread = max(abs(pair[0] - pair[1]) for pair in (a0, a1, a3))
 shown = about(said, r'replicates of one option differ')
 if not shown:
  bad.append('the README states no spread between two replicates, so its claim '
             'that A0 sits inside one rests on nothing')
 else:
  found = re.search(r'(\d+\.\d+)\s*GiB', shown[0])
  ceiling = '%.2f' % (math.ceil(spread * 100) / 100.0)
  if not found:
   bad.append('the README names no figure for the spread: %r' % shown[0][:140])
  elif found.group(1) != ceiling:
   bad.append('the README puts the spread between two replicates at up to %s '
              'GiB, and the widest pair of the record differs by %.6f, which '
              'is %s rounded up at two places'
              % (found.group(1), spread, ceiling))
  else:
   claim(found.group(1))
 margin = min(abs(one - target_gib) for one in a0)
 if margin > 2 * spread:
  bad.append("the README calls A0's margin a margin of the size of the spread "
             'between two replicates, and the record puts the margin at %.3f '
             'against a spread of %.3f, more than twice it'
             % (margin, spread))

# THE TEST PARTITION, read after the choice and read again after the
# bootstrap was corrected. Ten records, and the rule
 # counts them rather than trusting the sentence: the claim is that every one
 # of them is equivalent in every cell, so one record short of ten, one cell
 # short of its census or one failure anywhere is a refusal.
 import glob
 rows = sorted(glob.glob(os.path.join(
     HERE, 'results', 'reference-fixed-2026-12-06', 'a1a3-test-equivalence',
     'S*-*A1', 'equivalence.json')))
 if not rows:
  # NAMING WHERE IT LOOKED IS THE POINT. A glob scans a directory rather than
  # opening it, so a cut that measures what a program opens cannot reach
  # these records on its own: the pattern matches nothing in a tree that does
  # not hold them, nothing is opened, and a refusal that names no path leaves
  # the cut with nothing to add.
  bad.append('the README states a test reading of A1 and no record of it is '
             'at contrib/X2/results/reference-fixed-2026-12-06/'
             'a1a3-test-equivalence, so the sentence rests on nothing')
 else:
  arms, rules, cells, failing = set(), set(), set(), []
  for one in rows:
   with io.open(one, encoding='utf-8') as handle:
    body = json.load(handle)
   leaf = os.path.basename(os.path.dirname(one))
   arms.add(leaf.split('-')[0])
   rules.add('-'.join(leaf.split('-')[1:-1]) or 'the rule of the protocol')
   cells.add(body['cells']['total'])
   if body['failures'] or not body['equivalent']:
    failing.append('%s: %d failure(s)' % (leaf, len(body['failures'])))
  if failing:
   bad.append('the README says A1 is equivalent in every cell of every test '
              'reading and %d reading(s) fail: %s'
              % (len(failing), '; '.join(failing[:3])))
  if len(cells) != 1:
   bad.append('the test readings hold %s cells, so the README cannot say one '
              'census' % sorted(cells))
  else:
   require(bad, said, [r'On the test partition A1 is equivalent'], number(sorted(cells)[0]),
           'how many cells each test reading holds')
  require(bad, said, [r'On the test partition A1 is equivalent'], number(len(rows)),
          'how many test readings there are')
  require(bad, said, [r'On the test partition A1 is equivalent'], number(len(arms)),
          'how many head arms the test readings cover')
  require(bad, said, [r'On the test partition A1 is equivalent'], number(len(rules)),
          'how many selection rules they cover')
  if len(arms) * len(rules) != len(rows):
   bad.append('%d arm(s) by %d rule(s) is %d and there are %d record(s), so '
              'the grid the README describes is not the grid on disk'
              % (len(arms), len(rules), len(arms) * len(rules), len(rows)))
  for value in (len(rows), len(arms), len(rules), sorted(cells)[0]):
   claim(str(value))

 # THE SAME TEN READINGS, FOR A3. The limit says no option is a candidate to
 # combine with A1, and for A3 the reason is read from these records rather
 # than from the cost table alone: if a reading of A3 came back equivalent, or
 # if the span of failing cells moved, the sentence would be wrong here and
 # this refuses. The peak direction is read from the cost records, because a
 # limit that says A3 reads above A0 is a comparison and not a quotation.
 three = sorted(glob.glob(os.path.join(
     HERE, 'results', 'reference-fixed-2026-12-06', 'a1a3-test-equivalence',
     'S*-*A3', 'equivalence.json')))
 if not three:
  bad.append('the README says A3 fails every test reading and no record of it '
             'is at contrib/X2/results/reference-fixed-2026-12-06/'
             'a1a3-test-equivalence, so the sentence rests on nothing')
 else:
  counts, clean = [], []
  for one in three:
   with io.open(one, encoding='utf-8') as handle:
    body = json.load(handle)
   counts.append(len(body['failures']))
   if body['equivalent'] and not body['failures']:
    clean.append(os.path.basename(os.path.dirname(one)))
  if clean:
   bad.append('the README says A3 fails in all %d test readings and %d of '
              'them fail no cell: %s'
              % (len(three), len(clean), ', '.join(clean[:3])))
  require(bad, said, [r'A3 fails it in all'], number(len(three)),
          'how many test readings of A3 there are')
  require(bad, said, [r'A3 fails it in all'], number(min(counts)),
          'the fewest cells a reading of A3 fails')
  require(bad, said, [r'A3 fails it in all'], number(max(counts)),
          'the most cells a reading of A3 fails')
  if a3 and a0 and min(a3) <= max(a0):
   bad.append('the README says A3 reads above A0 in both peak replicates and '
              'the records hold A3 at %s against A0 at %s'
              % (['%.3f' % one for one in sorted(a3)],
                 ['%.3f' % one for one in sorted(a0)]))
  elif a3 and a0:
   require(bad, said, [r'A3 fails it in all'], r'above A0',
           'the direction of the A3 peaks against A0')
  for value in (len(three), min(counts), max(counts)):
   claim(str(value))

 # THE MACHINE, from the environment block the measurements carry. The README
 # used to point at a host document instead, which is a file this request does
 # not publish, so a reader had nothing to check the description against.
 where = read('results', 'retake-2026-12-05', 'cost-A1.json')['environment']
 processor = re.search(r'i\d-\d+\w*', where['cpu'])
 if not processor:
  bad.append('the environment block names a processor this cannot read: %r'
             % where['cpu'])
 else:
  require(bad, said, [r'The machine the memory figures were read on: an'], re.escape(processor.group(0)),
          'the processor')
  claim(re.search(r'\d+', processor.group(0).split('-')[1]).group(0))
  claim(processor.group(0).split('-')[1].rstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZ'))
 require(bad, said, [r'The machine the memory figures were read on: an'],
         re.escape('%.2f' % where['memory_total_gib']), 'the memory')
 claim('%.2f' % where['memory_total_gib'])
 require(bad, said, [r'The machine the memory figures were read on: an'], number(where['threads']),
         'the threads')
 claim(str(where['threads']))
 ceiling = int(where['cgroup_memory_max']) / (1024 ** 3)
 if abs(ceiling - round(ceiling)) > 1e-9:
  bad.append('the ceiling of the cgroup is %.4f GiB, which the README cannot '
             'state as a whole number' % ceiling)
 require(bad, said, [r'The machine the memory figures were read on: an', r'ceiling'],
         number(int(round(ceiling))), 'the ceiling')
 claim(str(int(round(ceiling))))
 # SWAP DENIED IS NOT A FIGURE BUT IT IS THE CLAIM THAT MAKES THE PEAKS A
 # LIMIT RATHER THAN A LOWER BOUND, so the record has to say zero.
 if str(where['cgroup_memory_swap_max']) != '0':
  bad.append('the README says swap was denied and the record puts the swap '
             'ceiling at %r' % where['cgroup_memory_swap_max'])

 # THE AGE SPLIT, read from the code that formed the groups rather than typed.
 formed = text('equivalence.py')
 labels = re.findall(r"'((?:under |over )?\d+(?: and (?:over|under))?)'",
                     formed)
 if not labels:
  bad.append('equivalence.py names no age group, so the README\'s split rests '
             'on nothing')
 else:
  group = sorted(labels, key=len)[-1]
  require(bad, said, [r'\bA4\b', r'in favour of'], re.escape(group),
          'the group the coefficient moves in favour of')
  claim(re.search(r'\d+', group).group(0))

 # THE WINDOWS OF A5, from the arm that computes them.
 found = re.search(r"'windows_seconds':\s*\[([\d, ]+)\]", text('windows.py'))
 if not found:
  bad.append('windows.py states no window list, so the README\'s windows rest '
             'on nothing')
 else:
  for one in found.group(1).replace(' ', '').split(','):
   claim(one)

 # THE RELEASE VERSIONS, which are names of the repository and not figures of
 # a reading, allowed here with the reason written down.
 for one in ('0.4.1', '0.5', '4505abe'):
  if one not in flat(text('README.md')):
   bad.append('the README no longer names %s, and the rule that allows it as a '
              'release name is now dead' % one)
  claim(one)
  for piece in one.split('.'):
   claim(piece)

 # THE PREDICTIONS OF THE COST WINDOW.
 verdict = read('results', 'retake-2026-12-05', 'verdict.json')
 held = [p for p in verdict['predictions'] if p['held']]
 broke = [p for p in verdict['predictions'] if not p['held']]
 if sorted(p['number'] for p in broke) != sorted(verdict['failed']):
  bad.append('the verdict lists %s as failed and %s do not hold, so the '
             'record disagrees with itself'
             % (verdict['failed'], [p['number'] for p in broke]))
 require(bad, said, [r'predictions registered before this window'],
         number(len(broke)), 'how many of the window\'s predictions failed')
 require(bad, said, [r'predictions registered before this window'],
         number(len(verdict['predictions'])),
         'how many predictions the window had')
 claim(str(len(broke)))
 claim(str(len(verdict['predictions'])))
 claim(str(len(held)))

 # THE CONFIRMATORY TEST, after the family correction and not before it.
# THE AGE TEST OF AMENDMENT 2, every figure from the record of the reading
 # that produced it. The README used to say "rejects four hypotheses", which the
 # resolution record contradicts: three hold at the primary resampling and two
 # at the declared check, and what the README must not state is a bare count as
 # though the two readings agreed.
 family = read('results', 'csd-family-2026-12-06', 'csd_family.json')
 resolution = read('results', 'csd-resolution-2026-12-06', 'csd_resolution.json')
 require(bad, said, [r'alpha'], re.escape(str(family['alpha'])), 'alpha')
 claim(str(family['alpha']))
 sizes = {len(family['by_construct'][c]['adjustment']['steps'])
          for c in family['by_construct']}
 if len(sizes) != 1:
  bad.append('the three families hold %s cells, so the README cannot say one '
             'number' % sorted(sizes))
 else:
  size = sizes.pop()
  require(bad, said, [r'construct families'], number(size),
          'how many cells each family holds')
  claim(str(size))
 claim(str(len(family['by_construct'])))
 require(bad, said, [r'construct families'],
         number(len(family['by_construct'])), 'how many families')

 # THE A4 CELL, by its own four figures and not by one of them. Each of the
 # coefficients, the difference and both ends of the interval come from the
 # member record, so a figure that moved in the prose refuses here.
 fluency = family['by_construct']['fluency']
 a4 = [one for one in fluency['members']
       if one.get('option') == 'A4' and one.get('excludes_zero')]
 if len(a4) != 1:
  bad.append('the record holds %d A4 fluency cell(s) that exclude zero and '
             'the README states one' % len(a4))
 else:
  cell = a4[0]
  for value, needle, what in (
    ('%.3f' % cell['baseline_coefficient'], r'moves that coefficient',
     "A4's baseline coefficient"),
    ('%.3f' % cell['option_coefficient'], r'moves that coefficient',
     "A4's coefficient"),
    ('%.3f' % cell['difference'], r'a change\s+of', 'the change A4 makes'),
    ('%.3f' % cell['low'], r'a change\s+of', 'the low end of the interval'),
    ('%.3f' % cell['high'], r'a change\s+of', 'the high end of the interval'),
    ('%.6f' % cell['p'], r'a change\s+of', "A4's p")):
   require(bad, said, [needle], re.escape(value), what)
   claim(value)
  # AND THE INTERVAL HAS TO LIE ABOVE THE MARGIN, which is the claim the README
  # makes about it rather than a figure it states.
  if cell['low'] <= 0.04:
   bad.append('the README says the whole interval lies above the margin of 0.04 '
              'and the low end of the record is %.4f' % cell['low'])
  claim('0.04')

 # THE A5 PROSODY CELLS, at both resamplings, which is the disagreement the
 # README reports rather than a count it asserts.
 prosody = family['by_construct']['prosody']
 moving = [one for one in prosody['members']
           if one.get('option') == 'A5' and one.get('excludes_zero')]
 if not moving:
  bad.append('the record holds no A5 prosody cell that excludes zero and the '
             'README says the coefficient moves')
 else:
  rounded = {'%.3f' % one['difference'] for one in moving}
  shown = [one for one in said
           if re.search(r'A5 with 5 s windows', one)]
  if not shown:
   bad.append('no sentence of the README states what A5 moves in prosody')
  elif not any(re.search(re.escape(one), shown[0]) for one in rounded):
   bad.append('the README says A5 moves the coefficient by a figure none of the '
              '%d cell(s) of the record gives, which are %s: %r'
              % (len(moving), sorted(rounded), shown[0][:140]))
  for one in sorted(rounded):
   claim(one)
 at_primary = sum(family['by_construct'][c]['adjustment']['rejected']
                  for c in family['by_construct'])
 a5_primary = at_primary - len(a4)
 require(bad, said, [r'Holm rejects', r'resamples'], number(a5_primary),
         'how many selection rules of A5 Holm rejects at the primary '
         'resampling')
 claim(str(a5_primary))
 rejecting = [one for one in resolution['by_construct']['prosody']['steps']
              if one.get('rejects')]
 WORDS = {'none': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
          'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10,
          'eleven': 11, 'twelve': 12, 'thirteen': 13}
 clause = re.search(r'and\s+(\w+)\s+in the check at', flat(text('README.md')))
 if not clause:
  bad.append('the README states no count of the rules that still reject at the '
             'larger resampling')
 else:
  spelt = clause.group(1).lower()
  got = WORDS.get(spelt, spelt)
  if str(got) != str(len(rejecting)):
   bad.append('%d rule(s) still reject at the larger resampling and the README '
              'says %r' % (len(rejecting), clause.group(1)))
 claim(str(len(rejecting)))
 for value, needle, what in (
   (resolution['resamples'], r'in the check at', 'the larger resampling'),
   (int(family['by_construct']['prosody']['adjustment'].get('resamples', 2000)),
    r'selection rules of it at', 'the primary resampling')):
  require(bad, said, [needle], number(value), what)
  claim(str(value))
  claim('{:,}'.format(value))
 # AND HOW FAR FROM THE THRESHOLD, which is what makes that rejection fragile.
 # The README says both are under two Monte Carlo standard deviations, so the
 # record has to put both under two.
 far = [abs(one['deviations_from_its_threshold']) for one in rejecting]
 if far and max(far) >= 2.0:
  bad.append('the README says both rejections are less than two Monte Carlo '
             'standard deviations from the threshold and the record puts one '
             'at %.2f' % max(far))

 accuracy = family['by_construct']['accuracy']['adjustment']['rejected']
 row = about(said, r'[Aa]ccuracy rejects')
 if not row:
  bad.append('the README states no outcome for the accuracy family')
 elif accuracy == 0 and not re.search(r'\bnothing\b|\bnone\b', row[0], re.I):
  bad.append('the accuracy family rejects none and the README says: %r'
             % row[0][:140])
 elif accuracy and not re.search(number(accuracy), row[0]):
  bad.append('the accuracy family rejects %d and the README does not say so: %r'
             % (accuracy, row[0][:140]))

 # A1 MOVES NOTHING, bounded by the largest cell of the record rather than by
 # a figure in the prose.
 largest = 0.0
 for construct in family['by_construct']:
  for one in family['by_construct'][construct]['members']:
   if one.get('option') == 'A1':
    largest = max(largest, abs(one['difference']))
 shown = about(said, r'\bA1 moves no cell\b')
 if not shown:
  bad.append('the README states no bound on how far A1 moves a cell')
 else:
  found = re.search(r'1e-(\d+)', shown[0])
  if not found:
   bad.append('the README bounds A1 with no figure: %r' % shown[0][:140])
  elif largest > float('1e-%s' % found.group(1)):
   bad.append('the README says A1 moves no cell by more than 1e-%s and the '
              'record has one at %.3e' % (found.group(1), largest))
 claim('1e-7')

 # THE PREDICTIONS OF THE SENSITIVITY CHECK, counted from the record of the
 # reading. They used to be counted from the registered protocol, because the
 # outcomes had been written into it after the reading, which is a change to a
 # registered document: the protocol is the version committed before the
 # reading again and carries no outcome, so a rule that reads it finds nothing
 # and a count of nothing is what the card would have rested on. The outcome of
 # each prediction is a field of csd_resolution.json.
 verdicts = read('results', 'csd-resolution-2026-12-06',
                 'csd_resolution.json')['predictions']
 if len(verdicts) < 2:
  bad.append('the resolution record reports %d prediction(s), so the count '
             'the README states rests on nothing' % len(verdicts))
 else:
  failed = sum(1 for one in verdicts
               if one['held'] not in (True, 'True'))
  require(bad, said, [r'predictions registered before that check'],
          number(failed), 'how many predictions of the check failed')
  require(bad, said, [r'predictions registered before that check'],
          number(len(verdicts)), 'how many predictions the check registered')
  claim(number(failed))

 census = family['census']
 # IN THE NOTE OF THE FAMILY, which is where the census is stated. The card
 # does not carry it, so a rule that asks the card for it refuses a card that
 # is right.
 note_of_the_family = sentences(
  text('results', 'csd-family-2026-12-06', 'NOTE.md'))
 require(bad, note_of_the_family, [r'age cells read'], number(census['cells']),
         'how many age cells were read', document='family note')
 # BOUND TO "exclude zero" AND NOT TO ANY SENTENCE WITH exclud IN IT. The old
 # rule asked for the 38 near "exclud" and so passed the sentence that said
 # the census excluded 38 cells, which it never did: they are the cells whose
 # interval excludes zero and every one of them was read.
 excluding = census['excluding_zero']
 if excluding != len(census['excluding']):
  bad.append('the record counts %d cells excluding zero and lists %d'
             % (excluding, len(census['excluding'])))
 holders = [one for one in note_of_the_family
            if re.search(r'exclude[s]?\s+zero', one, re.I)
            and re.search(r'age cells read|of the %d' % census['cells'], one)]
 if not holders:
  bad.append('no sentence of the family note ties a count to the words '
             'exclude zero and the cells read, so a reader cannot tell what '
             'the %d is a count of' % excluding)
 elif not re.search(number(excluding), holders[0]):
  bad.append('the record puts %d cells excluding zero and the sentence of '
             'the family note that claims it says: %r'
             % (excluding, holders[0][:140]))
 if re.search(r'census\s+(?:holds|excludes)', flat(text('README.md')), re.I):
  bad.append('the README speaks of the census excluding cells, and nothing was '
             'excluded: the 38 are the cells whose interval excludes zero')
 claim(str(census['cells']))
 claim(str(excluding))

 # THE DATED NOTE, which is the part a reader needs to judge the rest. Both
 # facts of it are required: the test was read twice, and the family was fixed
 # after some of its members had been read.
 flat_card = flat(text('README.md'))
 for needle, what in (
   (r'read twice', 'that this test was read twice'),
   (r'reference age group inside each resample',
    'what the first reading did wrong'),
   (r'[Aa]mendment 13[^.]{0,80}?after[^.]{0,80}?(?:read|members)'
    r'|fixed by amendment 13 after',
    'that the family was fixed after some members '
                           'had been read')):
  if not re.search(needle, flat_card, re.I):
   bad.append('the README does not say %s, which a reader needs to judge the '
              'figures above it' % what)

 # THE A5 FAMILY IN PROSODY, the five rules at the 5 s window. The card said
 # "about 0.025" and nothing read it, so the figure moved by one digit passed.
 # The range of the record is two figures and the card states both.
 family = read('results', 'csd-family-2026-12-06', 'csd_family.json')
 w5 = [one['difference'] for one in family['by_construct']['prosody']['members']
       if one['option'] == 'A5' and one['label'].startswith('w5-')]
 if len(w5) != 5:
  bad.append('the family record holds %d reading(s) of A5 in prosody at the '
             '5 s window and the README describes five' % len(w5))
 else:
  low = '%.3f' % min(w5)
  high = '%.3f' % max(w5)
  require(bad, said, [r'the same coefficient in prosody'],
          r'by %s to %s' % (low, high),
          'how far A5 moves the coefficient in prosody')
  require(bad, said, [r'the same coefficient in prosody'],
          number(len(w5)), 'how many rules of that family there are')
  claim(low)
  claim(high)
  claim(str(len(w5)))

 # THE PAIRED RATES OF THE TWO HOSTS, from the prediction that measured them.
 # The note states these in prose. Prediction 6 of the cost window carries the
 # whole comparison, so the three figures the limits give are derived from it.
 six = [p for p in verdict['predictions'] if p['number'] == 6]
 if not six:
  bad.append('the cost window records no prediction 6, so the README\'s figures '
             'for the two hosts rest on nothing')
 else:
  detail = six[0]['detail']
  compared = re.search(r'(\d+)\s+rate\(s\) compared', detail)
  outside = re.search(r'(\d+)\s+outside', detail)
  deltas = [float(one) for one in re.findall(r',\s*(-?\d+\.\d+)\)', detail)]
  if not (compared and outside and deltas):
   bad.append('prediction 6 does not carry the comparison this derives the '
              'two-host figures from: %r' % detail[:120])
  else:
   negative = [one for one in deltas if one < 0]
   require(bad, said, [r'paired\s+rates'], number(int(compared.group(1))),
           'how many paired rates were compared')
   require(bad, said, [r'fall outside'], number(int(outside.group(1))),
           'how many fall outside the band')
   require(bad, said, [r'faster on the machine'], number(len(negative)),
           'how many of those are faster on the machine of the table')
   band = re.search(r'within (\d+(?:\.\d+)?) per cent', six[0]['statement'])
   if not band:
    bad.append('prediction 6 states no band, so the README\'s band rests on '
               'nothing: %r' % six[0]['statement'][:120])
   else:
    require(bad, said, [r'fall outside'],
            r'the %s per cent band' % band.group(1),
            'the band the prediction set')
    claim(band.group(1))
   if len(deltas) != int(outside.group(1)):
    bad.append('prediction 6 says %s are outside the band and carries %d '
               'delta(s)' % (outside.group(1), len(deltas)))
   low, high = min(abs(one) for one in negative), max(abs(one) for one in negative)
   for value in ('%.1f' % low, '%.1f' % high):
    require(bad, said, [r'per cent', r'faster on the machine'], re.escape(value),
            'the range of the difference between the hosts')
    claim(value)
   for value in (compared.group(1), outside.group(1), str(len(negative))):
    claim(value)

 # THE SIEVE, and its own reach, printed.
 # DATES AND PATHS ARE NOT FIGURES. A record's directory carries the date it
 # was read, and an inline code span naming it put 2026, 12 and 05 into the
 # sieve as if the prose had stated them. The sieve reads the prose with the
 # code spans and the dates taken out, and says so, because a sieve that
 # refuses a path component is a sieve nobody can pass.
 prose = re.sub(r'`[^`]*`', ' ', text('README.md'))
 prose = re.sub(r'\b\d{1,2}\s+(?:January|February|March|April|May|June|July|'
                r'August|September|October|November|December)\s+\d{4}\b',
                ' ', prose)
 prose = re.sub(r'\b(?:20|19)\d{2}-\d{2}-\d{2}\b', ' ', prose)
 # And the README's own version, which the lookbehind cannot see past the dot.
 prose = re.sub(r'\bv\d+(?:\.\d+)*\b', ' ', prose)
 # A THREE-PART VERSION IS NOT TWO FIGURES. 0.4.1 reaches the sieve as 0.4 and
 # 1, and a rule that allows 0.4 would then allow a peak that drifted to 0.4.
 # The versions the README may name are the ones the release rule above claimed,
 # so they are removed here by that same list.
 for one in ('0.4.1',):
  prose = prose.replace(one, ' ')
 # THE SUBSTITUTION THE CARD DECLARES, counted in the document itself. The
 # registered version of the retake protocol names the other job of this
 # machine, which does not go out, and the card says in how many places the
 # word was replaced. A count typed in prose is worth nothing: this reads the
 # protocol as published and refuses a card that states another number, and it
 # refuses a protocol that still carries the word it says was replaced.
 protocol = text('RETAKE-PROTOCOL.md')
 places = len(re.findall(r'\bjob\b', protocol))
 require(bad, said, [r'the word is replaced in'],
         r'the word is replaced in %d places' % places,
         'how many places the retake protocol names the other job')
 claim(str(places))
 if not places:
  bad.append('RETAKE-PROTOCOL.md names the other job in no place at all, so '
             'either the substitution replaced the word with something else '
             'or this is not the document the card describes')
 # AND THE PLACES OF THE TWO AMENDMENTS, counted the same way, because a
 # substitution the card does not declare is one a reader is not told about.
 substituted = re.compile(r'\bjob on it\b|\bthe other job\b'
                          r'|\banother job\b'
                          r'|\bworking notes of this module\b')
 amended = sum(len(substituted.findall(text('AMENDMENT-%d.md' % which)))
               for which in (12, 13))
 require(bad, said, [r'amendments 12 and 13 in'],
         r'amendments 12 and 13 in %d places' % amended,
         'how many places the two amendments carry the substituted word')
 claim(str(amended))
 # The numbers of the two documents this rule read are names, not figures.
 claim('12')
 claim('13')
 if not amended:
  bad.append('AMENDMENT-12.md and AMENDMENT-13.md carry the substituted word '
             'in no place at all, so either the substitution is not the one '
             'the card describes or these are not those documents')

 whole = flat(prose)
 # A DIGIT AFTER A LETTER IS A NAME, NOT A FIGURE. A0 to A7, E1, X2 and fp32
 # are identifiers of this project, and reading the 6 out of A6 made the sieve
 # ask which record states six.
 every = set(re.findall(r'(?<![A-Za-z0-9])\d+(?:,\d{3})*(?:\.\d+)?'
                        r'(?:e[-+]?\d+)?', whole))
 version = set(re.findall(r'v\d+\.\d+', whole))
 # WHAT THE SIEVE ALLOWS WITHOUT A RULE, and why each one. The list used to
 # hold every small integer from 1 to 10 and 15 and 30 besides, so a count
 # that drifted from 5 to 4 landed inside it and passed. The durations are
 # read from the protocol field of a cost record, and the rest are names.
 durations = read('results', 'retake-2026-12-05',
                  'cost-A1.json')['protocol_durations']
 allowed = set(claimed) | {'0.5', '31318b5'} | {str(one) for one in durations}
 allowed |= {one.lstrip('v') for one in version}
# HOW WIDE THE SIEVE IS, counted rather than asserted. A sieve is only worth
 # what it refuses, and the only honest way to say so is to take every value a
 # format can hold and count how many of them this set would let through. The
 # census is exact: the allowed set is a set of strings, so membership is
 # decidable for the whole space of each format.
 block = re.search(r'```\n(python3 [^`]+?)```', text('README.md'))
 if not block:
  bad.append('the README has no block of commands under How to verify, so '
             'what it promises of them rests on nothing')
 else:
  listed = [line.split()[-1] for line in block.group(1).strip().split('\n')
            if line.strip()]
  require(bad, said, [r'take[s]?\s+`--self-check`'], number(len(listed)),
          'how many commands the card promises a self-check of')
  claim(str(len(listed)))
  for leaf in listed:
   spot = os.path.join(HERE, *leaf.split('/')[2:])
   if not os.path.exists(spot):
    bad.append('How to verify runs %s, which is not in this tree' % leaf)
   elif '--self-check' not in io.open(spot, encoding='utf-8').read():
    bad.append('the README promises a self-check of every command it lists '
               'and %s takes no such flag' % leaf)

 spaces = (
  ('an integer from 1 to 999', ['%d' % one for one in range(1, 1000)]),
  ('a figure of two places in [0, 1)',
   ['0.%02d' % one for one in range(100)]),
  ('a figure of three places in [0, 1)',
   ['0.%03d' % one for one in range(1000)]),
  ('a figure of four places in [0, 1)',
   ['0.%04d' % one for one in range(10000)]),
  ('a percentage of one place from 0.0 to 99.9',
   ['%.1f' % (one / 10.0) for one in range(1000)]),
  ('a peak of two places from 0.00 to 15.99',
   ['%.2f' % (one / 100.0) for one in range(1600)]),
 )
 THROUGH = 0.05
 for what, space in spaces:
  through = sum(1 for one in space if one in allowed) / float(len(space))
  if not quiet:
   print('  the sieve would accept %.2f per cent of %s'
         % (100 * through, what))
  if through > THROUGH:
   bad.append('the sieve accepts %.1f per cent of %s, over the %.0f per cent '
              'this refuses, so it is not sieving that format'
              % (100 * through, what, 100 * THROUGH))

 loose = sorted(one for one in every if one not in allowed)
 if not quiet:
  print('the README states %d distinct figure(s); %d of them are tied to a '
       'record here, and %d are the option names, durations, the base commit '
       'and the release version that the sieve allows by name'
       % (len(every), len(every & set(claimed)), len(every & allowed) - len(every & set(claimed))))
 for one in loose:
  bad.append('the README states %s and no rule here ties it to a record, so it '
             'is a figure derived in the prose' % one)

 if not quiet:
  print('divergences: %d' % len(bad))
  for one in bad:
   print(' -', one)
 return 1 if bad else 0


if __name__ == '__main__':
 if '--self-check' in sys.argv[1:]:
  sys.exit(self_check())
 sys.exit(main())
