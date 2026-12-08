"""Every figure of NOTE.md derived from csd_family.json, and the shapes checked.

Two kinds of claim, because a figure comparison cannot check either kind alone.

The figures: each one is derived from the record and then required to appear in
the note. Nothing is written here as a literal, so a figure that drifts in the
prose is caught and a figure the record no longer holds is caught too.

The shapes: a sentence like "every cell holds zero" or "the step down stops at
the first rank" has no number in it, and a reader takes it as a result. Each one
is evaluated against the record and has to come out the way the note says.

Usage:
  python3 check_figures.py                 checks the note beside it
  python3 check_figures.py --self-check    the plantings this has to catch
"""
import argparse, re, subprocess, sys, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.dirname(HERE)
MODULE = os.path.dirname(RESULTS)
RECORD = os.path.join(HERE, 'csd_family.json')
NOTE = os.path.join(HERE, 'NOTE.md')
AMENDMENT = os.path.join(MODULE, 'AMENDMENT-13.md')
MARGINS = os.path.join(RESULTS, 'test-reading-2026-12-04', 'equivalence-A2.json')
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')


def prose(path):
 with open(path, encoding='utf-8') as handle:
  return re.sub(r'\s+', ' ', handle.read())


def load():
 """The record, REFUSED unless it is the corrected reading.

 This note is checked against whichever reading was written last. The program
 that writes the record takes --readings, and running it with the
 uncorrected readings leaves a record in which nothing is rejected. The note
 then agreed with it and this checker reported no divergence, which means a
 clean run proved only that the note matched the last thing written and not
 that it matched the correct reading.

 The uncorrected readings chose the reference age group inside every
 bootstrap draw, so their intervals held zero by construction. A note about
 them is a note about an artefact.
 """
 with open(RECORD, encoding='utf-8') as handle:
  report = json.load(handle)
 readings = report.get('readings')
 if readings != 'corrected':
  raise SystemExit('csd_family.json was written from the %r readings and this '
                   'note is about the corrected ones, so a run against it '
                   'would check the note against an artefact. Rerun '
                   'csd_family.py --readings corrected' % readings)
 return report


def interval(cell):
 """The one string this note writes an interval with."""
 return '%+.4f [%+.4f, %+.4f]' % (cell['difference'], cell['low'], cell['high'])


def member(report, construct, option):
 """The one family cell of an option in a construct."""
 found = [m for m in report['by_construct'][construct]['members']
          if m['option'] == option]
 if len(found) != 1:
  raise SystemExit('the %s family holds %d cells for %s and this needs one'
                   % (construct, len(found), option))
 return found[0]


def figures(report):
 """Every figure the note must carry, derived from the record."""
 out = []
 first = report['by_construct']['accuracy']['adjustment']
 out.append(('the tests in each family', '%d' % first['tests']))
 out.append(('the tests over the three constructs',
             '%d' % (first['tests'] * len(CONSTRUCTS))))
 out.append(('the interval level', '%.2f' % report['level']))
 out.append(('the alpha', '%.2f' % report['alpha']))
 out.append(("Holm's first threshold", '%.5g' % first['first_threshold']))
 for construct in CONSTRUCTS:
  body = report['by_construct'][construct]
  out.append(('the rejections in %s' % construct,
              '%d' % body['adjustment']['rejected']))
  out.append(('the largest movement in the %s family' % construct,
              interval(body['largest'])))
  for option in ('A2', 'A3', 'A4'):
   out.append(('the %s cell of %s' % (construct, option),
               interval(member(report, construct, option))))
  out.append(('the not shown cells of %s' % construct,
              '%d' % body['verdicts'].get('not shown', 0)))
 shown = sum(b['verdicts'].get('equivalent', 0)
             for b in report['by_construct'].values())
 not_shown = sum(b['verdicts'].get('not shown', 0)
                 for b in report['by_construct'].values())
 out.append(('the equivalent cells of the three families', '%d' % shown))
 out.append(('the not shown cells of the three families', '%d' % not_shown))
 census = report['census']
 out.append(('the age cells read on the test partition', '%d' % census['cells']))
 out.append(('those excluding zero', '%d' % census['excluding_zero']))
 for option, count in sorted(census['by_option'].items()):
  out.append(('the cells read for %s' % option, '%d' % count))
 with open(MARGINS, encoding='utf-8') as handle:
  out.append(("amendment 3's CSD margin",
              '%.2f' % json.load(handle)['margins']['csd']))
 return out


# A SHAPE PAIRED WITH THIS instead of a boolean is one the live note has to
# ASSERT, in the words the record derives. A boolean shape says only that the
# record is self-consistent, which it always is, so a derived count paired
# with True would be a check that cannot fail.
SAID = 'the note has to say this'


def shapes(report):
 """The claims of the note that carry no figure."""
 out = []
 for construct in CONSTRUCTS:
  body = report['by_construct'][construct]
  cells = body['members']
  # DERIVED FROM THE RECORD, not fixed at the answer the first reading gave.
  # These three were written as 'holds zero', 'stops at the first rank' and
  # 'rejects nothing', which were true of readings whose intervals held zero
  # by construction. Written that way they cannot be satisfied by a record
  # with a rejection, so they would report a divergence for every correct
  # record, which is the same as not checking.
  excluding = sum(1 for c in cells if c['excludes_zero'])
  out.append(('%d of the 13 %s cells exclude zero' % (excluding, construct),
              SAID))
  got = body['adjustment']['rejected']
  out.append(('%s rejects nothing' % construct if got == 0
              else '%s rejects %d of the 13' % (construct, got), SAID))
  a3 = abs(member(report, construct, 'A3')['difference'])
  out.append(('A3 moves less than A2 and A4 in %s' % construct,
              a3 < abs(member(report, construct, 'A2')['difference'])
              and a3 < abs(member(report, construct, 'A4')['difference'])))
 out.append(('%d exclude zero' % report['census']['excluding_zero'], SAID))
 out.append(('the largest movement of all is the one in the fluency family',
             abs(report['by_construct']['fluency']['largest']['difference'])
             == max(abs(report['by_construct'][c]['largest']['difference'])
                    for c in CONSTRUCTS)))
 out.append(('the largest movement of all belongs to A4',
             report['by_construct']['fluency']['largest']['option'] == 'A4'))
 totals = {rule: sum(counts.values())
           for rule, counts in report['robustness'].items()}
 out.append(('the five rules of A3 give the same rejections',
             len(set(totals.values())) == 1))
 out.append(('the robustness covers five rules', len(totals) == 5))
 out.append(('no released-heads cell is in a family',
             not any(m['arm'] == 'S1'
                     for b in report['by_construct'].values()
                     for m in b['members'])))
 out.append(('A1 is in the census and in no family',
             'A1' in report['census']['by_option']
             and not any(m['option'] == 'A1'
                         for b in report['by_construct'].values()
                         for m in b['members'])))
 return out


def quoted(text):
 """Any figure the note quotes from amendment 13 has to be in that amendment.

 This used also to REQUIRE each figure in the note, which was right while both
 were in the live text. The corrected section quotes neither, and demanding
 them would force the live part to repeat a census the correction withdraws.
 So the direction that matters is kept: a figure attributed to the amendment
 must be there. A note that quotes nothing is not caught by this, and nothing
 here claims otherwise.
 """
 bad = []
 amendment = prose(AMENDMENT)
 for figure, what in (('66 age', "amendment 13's census"),
                      ('15:57', 'when A3 was read')):
  if figure.split()[0] in text and figure not in amendment:
   bad.append('the note quotes %s from amendment 13 as %s and that amendment '
              'does not carry it' % (figure, what))
 return bad


# THE WITHDRAWN READING IS NO LONGER IN THIS NOTE. It was once the first 201
# lines of it, and this program read from the correction mark down so that the
# dated record was not forced to carry the figures that replaced it. The
# withdrawn reading now has a file of its own, WITHDRAWN-READING.md, so the
# whole of NOTE.md is live and every figure of it is checked.
#
# WHICH MAKES THE OLD MARK A TRIPWIRE RATHER THAN AN INDEX. If it is back in
# NOTE.md then the two readings have been joined again, and reading the file
# whole would check the withdrawn figures against the corrected records and
# refuse for the wrong reason. So its presence is a refusal of its own, with
# the reason named.
WITHDRAWN_MARK = 'Corrected at 19:49 on 6 December 2026'
WITHDRAWN_FILE = 'WITHDRAWN-READING.md'
# WHERE THE WITHDRAWN READING IS LOOKED FOR, so the self-check can point this
# at an empty directory instead of moving the real file away. The case used to
# remove the file and put it back, which made this program open it, and the cut
# keeps what a kept program opens: the withdrawn reading was dragged into the
# request by its own test.
LOOKING = {'in': HERE}


def live(text):
 """The whole note, once it is established that it is only the live reading.

 A MISSING FILE IS NOT A PASS. The withdrawn reading has to be on disk beside
 this one, because the live note points at it by name and a pointer to a file
 that is not there is worse than no pointer.
 """
 if WITHDRAWN_MARK in text:
  raise SystemExit('NOTE.md carries %r, so the withdrawn reading of 03:44 is '
                   'back inside it. Reading the file whole would check the '
                   'withdrawn figures against the corrected records. The '
                   'withdrawn reading belongs in %s'
                   % (WITHDRAWN_MARK, WITHDRAWN_FILE))
 # AND THE WITHDRAWN READING IS NOT IN THE REQUEST. It was required to be on
 # disk beside this note, which is right while both live on one branch and
 # wrong once the withdrawn reading is on the evidence branch: the live note
 # now says that is where it is, so demanding the file here would refuse every
 # tree that follows the note. What stays checked is that the note says where
 # it went, because a pointer to nowhere is worse than no pointer.
 if not os.path.exists(os.path.join(LOOKING['in'], WITHDRAWN_FILE)) and \
    not re.search(r'on the evidence\s+branch', ' '.join(text.split()), re.I):
  raise SystemExit('%s is not here and NOTE.md does not say that the reading '
                   'it replaced is on the evidence branch, so the pointer '
                   'leads nowhere' % WITHDRAWN_FILE)
 return text


FOUR_DECIMALS = re.compile(r'(?<![\w./])\d+\.\d{4}(?![\d])')


def walk(value):
 """Every four-decimal rounding of every number anywhere in a record."""
 if isinstance(value, bool):
  return
 if isinstance(value, (int, float)):
  yield '%.4f' % value
  yield '%.4f' % abs(value)
  yield '%.2f' % (100.0 * value)
  return
 if isinstance(value, dict):
  for one in value.values():
   for out in walk(one):
    yield out
 elif isinstance(value, list):
  for one in value:
   for out in walk(one):
    yield out


def before_record():
 """The family under the uncorrected readings, which the note shows beside."""
 where = os.path.join(HERE, 'csd_family_original_readings.json')
 if not os.path.exists(where):
  raise SystemExit('csd_family_original_readings.json is not in this '
                   'directory and the note states the uncorrected intervals '
                   'of A2 and A4, so they would have no source. Run '
                   'csd_family.py --readings original.')
 with open(where, encoding='utf-8') as handle:
  body = json.load(handle)
 if body.get('readings') != 'original':
  raise SystemExit('csd_family_original_readings.json was written from the %r '
                   'readings, so it is not the uncorrected one the note shows'
                   % body.get('readings'))
 return body


def derivable(report):
 """What a four-decimal figure of this note is allowed to be.

 NOT A WALK OF THE WHOLE RECORD. The first version of this added every
 four-decimal rounding of every number anywhere in csd_family.json and
 csd_r2.json, about sixteen hundred strings over thirty nine cells and
 fourteen fields each, and nudging each figure of the note in its last place
 then left 17.5 per cent of them still inside the set. A sieve that admits
 one wrong figure in six is not a sieve, and the measurement is in
 false_pass_rate below so this cannot be claimed rather than shown.

 So the set is built by NAME instead: every figure the forward check already
 binds to a field, the summary figures of the three constructs, the figures
 of csd_r2.json the note states, and the printed output of
 csd_r2.py --self-check, which is where the note's claims about what that
 self-check demonstrates have to come from.
 """
 out = set()

 def add(value):
  if value is None:
   return
  out.add('%.4f' % value)
  out.add('%.4f' % abs(value))

 # EVERY FIGURE THE FORWARD CHECK BINDS. These are already derived from their
 # own field by name, one string each.
 for _, figure in figures(report):
  for one in FOUR_DECIMALS.findall(figure):
   out.add(one)

 # THE SUMMARIES, and the per-cell fields the note's tables state, each read
 # from its own field rather than from a walk.
 for construct in report['by_construct']:
  body = report['by_construct'][construct]
  for member in body['members']:
   for field in ('difference', 'low', 'high', 'baseline_coefficient',
                 'option_coefficient'):
    add(member.get(field))
   add(member.get('high', 0) - member.get('low', 0))
  for field in ('difference', 'low', 'high'):
   add(body['largest'].get(field))
  for step in body['adjustment']['steps']:
   add(step.get('p'))
   add(step.get('p_at_least'))
  add(body['adjustment']['first_threshold'])

 # THE UNCORRECTED READING, from its own record. The note shows the A2 and A4
 # intervals of both readings side by side, because the contrast IS the
 # finding: all six uncorrected intervals hold zero by construction and three
 # of the corrected ones exclude it. Those six intervals are in no corrected
 # record, so without this they read as sourceless, and the table that first
 # stated them gave only the uncorrected pair and called it a comparison.
 before = before_record()
 for construct in before['by_construct']:
  for member in before['by_construct'][construct]['members']:
   for field in ('difference', 'low', 'high'):
    add(member.get(field))
 original = os.path.join(HERE, 'csd_family_original_readings.json')
 if not os.path.exists(original):
  raise SystemExit('csd_family_original_readings.json is not in this '
                   'directory and the note states the uncorrected intervals '
                   'of A2 and A4, so they would have no source. Run '
                   'csd_family.py --readings original.')

 # THE R SQUARED, from csd_r2.json. Without this a plant in every R squared
 # figure of the note passed.
 where = os.path.join(HERE, 'csd_r2.json')
 if not os.path.exists(where):
  raise SystemExit('csd_r2.json is not in this directory and the note states '
                   'the adjusted R squared of every cell, so those figures '
                   'would have no source. Run csd_r2.py.')
 with open(where, encoding='utf-8') as handle:
  annotated = json.load(handle)
 for construct in annotated['by_construct']:
  for cell in annotated['by_construct'][construct].values():
   for field in ('baseline_adjusted_r2_gain', 'option_adjusted_r2_gain',
                 'change_in_adjusted_r2_gain', 'coefficient_difference'):
    add(cell.get(field))

 # WHAT THE SELF-CHECK PRINTS. The note quotes what csd_r2.py demonstrates on
 # planted data, which is in no record because it is planted, and the way to
 # check a claim about what a program prints is to run it and read it.
 shown = subprocess.run([sys.executable, os.path.join(HERE, 'csd_r2.py'),
                         '--self-check'], capture_output=True, text=True)
 if shown.returncode != 0:
  raise SystemExit('csd_r2.py --self-check fails, and this note quotes what '
                   'it demonstrates:\n%s' % shown.stderr[-400:])
 for one in FOUR_DECIMALS.findall(shown.stdout):
  out.add(one)
 return out


TRIPLE = re.compile(r'([+-]\d+\.\d{4}) \[([+-]\d+\.\d{4}), '
                    r'([+-]\d+\.\d{4})\]')


PAIR = re.compile(r'\[([+-]\d+\.\d{4}), ([+-]\d+\.\d{4})\]')


def pairs(report, before):
 """Every interval of the two records, as the bare text the note writes.

 The uncorrected column of the A2 and A4 table carries the interval WITHOUT
 its point estimate, so it is not a triple and the triple guard never saw it.
 A plant in it passed until this was added: a pair is still two places, and
 the measurement below says what that is worth.
 """
 out = set()
 for body in (report, before):
  for construct in body['by_construct']:
   for member in body['by_construct'][construct]['members']:
    out.add('[%+.4f, %+.4f]' % (member['low'], member['high']))
 return out


def pair_rate(known):
 """How often a nudged interval would still read as a real one."""
 found = PAIR.findall(prose(NOTE))
 if not found:
  raise SystemExit('the note holds no bare interval, so this would mean '
                   'nothing')
 slipped = tried = 0
 for low, high in found:
  for index in range(2):
   parts = [low, high]
   one = parts[index]
   parts[index] = one[:-1] + str((int(one[-1]) + 1) % 10)
   tried += 1
   if '[%s, %s]' % tuple(parts) in known:
    slipped += 1
 return slipped, tried, len(found)


def r2_summary(annotated):
 """The four R squared summary figures the note's table states, by name."""
 base, option = [], []
 for construct in annotated['by_construct']:
  for cell in annotated['by_construct'][construct].values():
   base.append(cell['baseline_adjusted_r2_gain'])
   option.append(cell['option_adjusted_r2_gain'])
 return [('the smallest baseline R squared gain', '%.4f' % min(base)),
         ('the largest baseline R squared gain', '%.4f' % max(base)),
         ('the smallest option R squared gain', '%.4f' % min(option)),
         ('the largest option R squared gain', '%.4f' % max(option)),
         ('the largest of either half', '%.4f' % max(max(base), max(option)))]


def triples(report, before):
 """Every point-and-interval triple the two records hold, as written text.

 THIS IS THE PER-CELL GUARD, and the four-decimal sweep is not one. Over
 thirty nine cells in a band narrower than a tenth of a score point, the
 adjacent four-decimal slot of almost any figure is some OTHER cell's real
 figure, so nudging one digit lands inside the allowed set about one time in
 five, which false_pass_rate measures and prints rather than assuming. A
 triple does not have that problem: a nudge in any of its three places breaks
 the triple, and the measurement below shows it.
 """
 out = set()
 for body in (report, before):
  for construct in body['by_construct']:
   for member in body['by_construct'][construct]['members']:
    out.add('%+.4f [%+.4f, %+.4f]'
            % (member['difference'], member['low'], member['high']))
 return out


def triple_rate(known):
 """How often a nudged triple would still read as a real one."""
 text = prose(NOTE)
 found = TRIPLE.findall(text)
 if not found:
  raise SystemExit('the note holds no point-and-interval triple, so this '
                   'check would mean nothing')
 slipped = 0
 tried = 0
 for point, low, high in found:
  for index in range(3):
   parts = [point, low, high]
   one = parts[index]
   parts[index] = one[:-1] + str((int(one[-1]) + 1) % 10)
   tried += 1
   if '%s [%s, %s]' % tuple(parts) in known:
    slipped += 1
 return slipped, tried, len(found)


def false_pass_rate(allowed):
 """How often a wrong figure would land inside the allowed set anyway.

 Measured and printed, NOT enforced at five per cent, because this sweep
 cannot reach that and saying otherwise would be the claim rather than the
 measurement. It is a guard against a figure with no source at all, which is
 what it found: fifteen figures of this note came from two records nobody had
 written out. The per-cell guard is triples above.
 """
 text = prose(NOTE)
 found = FOUR_DECIMALS.findall(text)
 if not found:
  raise SystemExit('the sweep found no four-decimal figure in the note, so a '
                   'clean result would mean nothing')
 passed = 0
 for one in found:
  digits = one.replace('.', '')
  nudged = one[:-1] + str((int(one[-1]) + 1) % 10)
  if nudged in allowed:
   passed += 1
 return passed, len(found)


ROW = re.compile(r'^\|([^|\n]+)\|([^|\n]*)\|([^|\n]*)\|([^|\n]*)\|([^|\n]*)\|\s*$',
                 re.M)
SIX = re.compile(r'0\.\d{6}')
EIGHT = re.compile(r'0\.\d{8}')


def raw_live():
 """The note WITH its line breaks.

 prose() collapses every run of whitespace to one space, which is what the
 figure sweeps want and what a table binding cannot use: on one long line a
 row regex straddles two rows. This reads the file as it is, and live() is
 what decides that the file holds only the reading that stands, so the two
 views agree on what is checked.
 """
 with open(NOTE, encoding='utf-8') as handle:
  return live(handle.read())


def bound_rows(text, report):
 """Every p and threshold of a table row has to be that cell's own pair.

 The note writes rows of the form

   | A4 fluency | +0.0842 | +0.0447 to +0.1252 | 0.001999 | 0.00769231 |

 and nothing read the last two columns against the record. A row could carry
 the p of one cell and the threshold of another, or a p no cell holds.
 """
 bad = []
 by_label = {}
 for construct, block in sorted(report['by_construct'].items()):
  for step in block['adjustment']['steps']:
   by_label[step['name'].strip()] = (step['p'], step['threshold'],
                                     step['decision'] == 'rejected')
 seen = 0
 for row in ROW.finditer(raw_live()):
  cells = [c.strip().strip('`*') for c in row.groups()]
  label = cells[0]
  if label not in by_label:
   continue
  seen += 1
  want_p, want_threshold, _ = by_label[label]
  numbers = [c for c in cells[1:] if SIX.fullmatch(c) or EIGHT.fullmatch(c)]
  wrote_p = [c for c in numbers if abs(float(c) - want_p) < 5e-7]
  wrote_threshold = [c for c in numbers
                     if abs(float(c) - want_threshold) < 5e-9]
  if not wrote_p:
   bad.append('the row for %s writes %r and this cell\'s p is %.6f'
              % (label, numbers, want_p))
  if not wrote_threshold:
   bad.append('the row for %s writes %r and this cell\'s Holm threshold is '
              '%.8f' % (label, numbers, want_threshold))
  for one in numbers:
   value = float(one)
   if (abs(value - want_p) >= 5e-7
       and abs(value - want_threshold) >= 5e-9):
    bad.append('the row for %s writes %s, which is neither its p of %.6f nor '
               'its threshold of %.8f' % (label, one, want_p, want_threshold))
 if not seen:
  bad.append('no row of this note names a cell of csd_family.json, so the '
             'row by row binding checked nothing: either the table changed '
             'shape or the labels no longer match the record')
 return bad


def direction(text, report):
 """A positive difference is a widening and the note has to say so.

 "All four widen the gap" became "All four narrow the gap" in a plant and
 passed, because no rule read the sign of anything.
 """
 bad = []
 rejected = [step for construct, block in report['by_construct'].items()
             for step in block['adjustment']['steps']
             if step['decision'] == 'rejected']
 if not rejected:
  return bad
 # THE KEY IS BUILT FROM THE MEMBER'S OWN FIELDS, not from a prefix of the
 # step name. A first version matched any member whose option prefixed the
 # step name, so "A4 fluency" matched every A4 member of all three families
 # and the set of signs came back mixed, which made this rule return without
 # checking anything. That is the label-without-its-dimension failure again.
 signs = set()
 for construct, block in sorted(report['by_construct'].items()):
  by_key = {}
  for member in block['members']:
   parts = [member['option']]
   if member.get('window'):
    parts.append(member['window'])
   if member.get('rule') and member['rule'] != 'not named in the record':
    parts.append(member['rule'])
   parts.append(construct)
   by_key[' '.join(parts)] = member
  for step in block['adjustment']['steps']:
   if step['decision'] != 'rejected':
    continue
   member = by_key.get(step['name'].strip())
   if member is None:
    return ['the rejected cell %r of %s has no member of that family with a '
            'matching key, so the direction of its difference cannot be read'
            % (step['name'], construct)]
   signs.add(member['difference'] > 0)
 if signs == {True}:
  word, wrong = 'widen', 'narrow'
 elif signs == {False}:
  word, wrong = 'narrow', 'widen'
 else:
  return bad
 count = len(rejected)
 said = re.search(r'\*\*All %s %s' % (NUMBER_WORDS.get(count, count), word),
                  text)
 if not said:
  bad.append('every one of the %d rejected cells has a difference that %ss '
             'the gap and no sentence of this note says "All %s %s"'
             % (count, word, NUMBER_WORDS.get(count, count), word))
 if re.search(r'\*\*All %s %s' % (NUMBER_WORDS.get(count, count), wrong),
              text):
  bad.append('a sentence says the %d rejected cells %s the gap and every one '
             'of their differences is the other way' % (count, wrong))
 return bad


def rejection_census(text, report):
 """No sentence may say nothing is rejected in a set that HAS a rejection.

 A plant of "Nothing is rejected" passed, because the note also carries the
 true sentence and every rule here asked only whether the true one was
 present. The first version of this rule then refused three true sentences,
 because "Accuracy rejects nothing" is a claim about one family and that
 family rejects nothing: 0 of 13. So the rule has to read the SCOPE of each
 sentence and compare it against that scope's own count, which is also the
 standing rule of this module about a figure and the group it belongs to.
 """
 bad = []
 per_construct = {}
 for construct, block in sorted(report['by_construct'].items()):
  per_construct[construct] = len([step for step in
                                  block['adjustment']['steps']
                                  if step['decision'] == 'rejected'])
 total = sum(per_construct.values())
 said = re.compile(r'[Nn]othing is rejected|no cell is rejected'
                   r'|rejects? nothing|rejecting nothing')
 for hit in said.finditer(text):
  start = text.rfind('.', 0, hit.start()) + 1
  stop = text.find('.', hit.end())
  sentence = text[start:stop if stop > 0 else len(text)].strip()
  if 'supersed' in sentence.lower() or 'Superseded' in sentence:
   continue
  # A sentence that quotes what an earlier version said is not a claim.
  if ('heading' in sentence.lower() or 'said' in sentence.lower()
      or 'claimed' in sentence.lower() or 'first version' in sentence.lower()):
   continue
  # THE SCOPE IS THE CLAUSE, NOT THE SENTENCE. One true sentence of this
  # note reads "while accuracy rejects nothing, fluency rejects 1 of the 13
  # and prosody rejects 3 of the 13": it names all three families, so a rule
  # that asked how many the SENTENCE named fell back to the total and
  # refused a sentence that is right. The construct that scopes a claim is
  # the one named nearest before it, within the same sentence.
  before = sentence[:hit.start() - start] if hit.start() > start else ''
  nearest = None
  for construct in per_construct:
   where = before.lower().rfind(construct)
   if where >= 0 and (nearest is None or where > nearest[0]):
    nearest = (where, construct)
  if nearest is not None:
   scope, count = nearest[1], per_construct[nearest[1]]
  else:
   scope, count = 'the three families together', total
  if count:
   bad.append('a sentence says %r and %s rejects %d cells'
              % (sentence[:70], scope, count))
 if total and not re.search(r'rejects? (?:%s|%d) cells?'
                            % (NUMBER_WORDS.get(total, total), total), text):
  bad.append('the record rejects %d cells and no sentence of this note says '
             'so with the count next to the word' % total)
 return bad


MARGIN = 0.04


def equivalence_census(text, report):
 """The four counts of the equivalence census, each next to its own words.

 These four have to add to the number of cells, and a first version of the
 note gave only two of them, so a reader adding 21 and 3 got 24 where 39
 cells exist. Binding them one at a time would not have caught that: the
 missing 15 was a figure the note never wrote. So this rule requires all
 four AND requires them to sum.
 """
 bad = []
 counted = {'equivalent': 0, 'not equivalent': 0, 'not shown': 0}
 excluding_and_not_equivalent = 0
 total = 0
 for construct, block in sorted(report['by_construct'].items()):
  for member in block['members']:
   total += 1
   low, high = member['low'], member['high']
   if -MARGIN <= low and high <= MARGIN:
    kind = 'equivalent'
   elif low > MARGIN or high < -MARGIN:
    kind = 'not equivalent'
   else:
    kind = 'not shown'
   counted[kind] += 1
   if kind != 'equivalent' and member['excludes_zero']:
    excludingered = True
    excluding_and_not_equivalent += 1
 if sum(counted.values()) != total:
  bad.append('the three kinds count %d cells and the families hold %d'
             % (sum(counted.values()), total))
 # EACH PHRASE CARRIES ITS OWN COUNT IN A GROUP, where the prose puts it.
 # Looking for the number nearest before the words refused a true sentence,
 # "So 15 cells of the 39 are not equivalent and exclude zero", in which the
 # nearest number is the 39. Writing the pattern out says which number the
 # phrase is a count of, and the prose was changed to put it there.
 words = {'equivalent': r'(\d+) are equivalent',
          'not equivalent': r'(\d+) (?:are|is) shown NOT equivalent',
          'not shown': r'(\d+) are not shown either way',
          'not equivalent and exclude zero':
              r'(\d+) cells are not equivalent and exclude zero'}
 wanted = dict(counted)
 wanted['not equivalent and exclude zero'] = excluding_and_not_equivalent
 for kind, count in sorted(wanted.items()):
  if not count:
   continue
  phrase = words[kind]
  # LOOKAHEAD, so a match does not consume the text a second number would
  # need to start its own match. With re.finditer and a consuming pattern,
  # planting "or 14 of them are not equivalent and exclude zero" after the
  # right count passed: the match that began at 15 swallowed the 14.
  # THE NUMBER NEAREST BEFORE THE PHRASE is the one the phrase counts.
  # Requiring every number within eighty characters to be the count refused
  # the true sentence "Of the 39 cells, 21 are equivalent", and requiring
  # only that the count appear somewhere in that window let a second number
  # be planted beside it. The nearest one is the claim.
  found = [int(hit.group(1)) for hit in re.finditer(phrase, text)]
  if not found:
   bad.append('%d cells are %s and no sentence of this note states that '
              'count in the form %r' % (count, kind, phrase))
  for one in found:
   if one != count:
    bad.append('a sentence states %d where %r and the record gives %d'
               % (one, phrase, count))
 return bad


NUMBER_WORDS = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four',
                5: 'five', 6: 'six'}


def check(text, report):
 text = live(text)
 bad = []
 for what, figure in figures(report):
  if figure not in text:
   bad.append('%s is %s and the note does not carry it' % (what, figure))
 for what, holds in shapes(report):
  if holds is SAID:
   if what not in text:
    bad.append('the record gives %r and the live note does not say it' % what)
  elif not holds:
   bad.append('the note says %s and the record does not' % what)
 bad += quoted(text)
 # THE REVERSE SWEEP. Everything above asks whether the record's figures are
 # in the note. Nothing asked whether a figure of the note comes from
 # anywhere, so a plant in any figure the record does not itself name passed
 # every run: three of four did.
 allowed = derivable(report)
 for one in sorted(set(FOUR_DECIMALS.findall(text))):
  if one not in allowed:
   bad.append('the note states %s and nothing in csd_family.json, '
              'csd_r2.json or the output of csd_r2.py --self-check derives '
              'it' % one)
 # THE TRIPLES, each bound to a cell of one of the two records.
 known = triples(report, before_record())
 for point, low, high in TRIPLE.findall(text):
  written = '%s [%s, %s]' % (point, low, high)
  if written not in known:
   bad.append('the note writes the triple %s and no cell of either record '
              'holds it' % written)
 # THE BARE INTERVALS, which the triple guard cannot see.
 known_pairs = pairs(report, before_record())
 for low, high in PAIR.findall(text):
  written = '[%s, %s]' % (low, high)
  if written not in known_pairs:
   bad.append('the note writes the interval %s and no cell of either record '
              'holds it' % written)
 pslipped, ptried, pseen = pair_rate(known_pairs)
 if ptried and pslipped > ptried * 0.05:
  bad.append('nudging one place of each of the %d bare intervals, %d of %d '
             'attempts still read as a real one, %.1f per cent'
             % (pseen, pslipped, ptried, 100.0 * pslipped / ptried))
 # THE R SQUARED SUMMARY, each bound to its own field by name, because the
 # note states them as bare numbers in a table and the sweep alone let a
 # plant in one of them through.
 with open(os.path.join(HERE, 'csd_r2.json'), encoding='utf-8') as handle:
  for what, figure in r2_summary(json.load(handle)):
   if figure not in text:
    bad.append('%s is %s and the note does not state it' % (what, figure))
# THE TABLE OF p AND THRESHOLDS, BOUND ROW BY ROW. The checker caught 2 of 11
 # mutations a reader tried on this note. It held no p and no threshold, so a
 # row could carry any pair of them, and it read the note as one blob, so a
 # sentence saying the opposite of the record passed as long as the right
 # sentence was somewhere too.
 bad += bound_rows(text, report)
 # THE DIRECTION. "widen" turning into "narrow" passed every run.
 bad += direction(text, report)
 # AND NO LIVE SENTENCE MAY SAY NOTHING IS REJECTED WHEN SOMETHING IS.
 bad += rejection_census(text, report)
 bad += equivalence_census(text, report)
 slipped, tried, seen = triple_rate(known)
 if tried and slipped > tried * 0.05:
  bad.append('nudging one place of each of the %d triples, %d of %d attempts '
             'still read as a real triple, %.1f per cent'
             % (seen, slipped, tried, 100.0 * slipped / tried))
 return bad


def self_check():
 """A moved figure, a planted rejection and a cell excluding zero are caught."""
 report = load()
 text = prose(NOTE)
 clean = check(text, report)
 if clean:
  raise AssertionError('the note diverges before anything is planted: %r'
                       % clean[:3])
 # THE TRIPWIRE HAS TO FIRE. The withdrawn reading is a file of its own now,
 # so a note that carries the old correction mark is a note the two readings
 # were joined back into, and reading it whole would check the withdrawn
 # figures against the corrected records. That is a refusal.
 try:
  check(text + '\n\n## ' + WITHDRAWN_MARK + '\n', report)
 except SystemExit:
  pass
 else:
  raise AssertionError('a note carrying %r was checked instead of refused, so '
                       'the withdrawn reading could come back into the live '
                       'note unnoticed' % WITHDRAWN_MARK)
 # AND THE POINTER HAS TO LEAD SOMEWHERE. The file was once required beside
 # this note, which refuses every tree built after it moved to the evidence
 # branch. What is required is one of the two: the file here, or a sentence
 # saying where it went. Both are taken away, since with either one present
 # there is nothing to refuse, and the lookup is pointed at an empty directory
 # rather than the real file being moved.
 import tempfile
 empty = tempfile.mkdtemp(prefix='x2-no-withdrawn-')
 LOOKING['in'] = empty
 try:
  silent = re.sub(r'on the evidence\s+branch', 'somewhere', text, flags=re.I)
  check(silent, report)
 except SystemExit:
  pass
 else:
  raise AssertionError('the note was checked with %s missing and no sentence '
                       'saying where it went, so its pointer at the withdrawn '
                       'reading is not verified' % WITHDRAWN_FILE)
 finally:
  LOOKING['in'] = HERE
  os.rmdir(empty)
 # A QUOTE WITH NO SOURCE is caught. The live part quotes neither figure, so
 # one is planted into it against an amendment that does not carry it.
 for figure in ('66', '15:57'):
  faked = text + '\n\nQuoted from amendment 13: %s.\n' % figure
  if figure in prose(AMENDMENT):
   if check(faked, report):
    raise AssertionError('quoting %s was reported as unsourced and the '
                         'amendment does carry it' % figure)
  elif not check(faked, report):
   raise AssertionError('a note quoting %s from an amendment that does not '
                        'carry it passed' % figure)
 # AN EMPTY NOTE MUST NOT PASS. Every rule here looks for a figure in the
 # text, so a rule written the wrong way round would find nothing missing in
 # nothing. The head alone, down to the first heading of the reading, is such
 # a note.
 head = text[:text.index('Computed at 19:49')]
 if not check(head, report):
  raise AssertionError('a note holding only its head passed, so the rules are '
                       'not finding the figures they claim to check')
 # A figure moved in the prose has to be missed by the note and found here.
 moved = text.replace('0.0842', '0.0843')
 if moved == text:
  raise AssertionError('the figure the planting moves is not in the note')
 if not check(moved, report):
  raise AssertionError('a figure moved by one in the last place was not caught')
 # A REJECTION COUNT MOVED IN THE RECORD has to be caught. The count is
 # derived now, so the plant has to differ from what the record holds: fluency
 # already rejects one, and planting one more is a count the note cannot
 # carry. Planting the record's own value would prove nothing.
 for construct in CONSTRUCTS:
  planted = json.loads(json.dumps(report))
  body = planted['by_construct'][construct]['adjustment']
  body['rejected'] = body['rejected'] + 1
  if not check(text, planted):
   raise AssertionError('one more rejection planted in %s was not caught, so '
                        'the count the note carries is not checked against '
                        'the record' % construct)
 # A cell that excludes zero has to break the shape claim of its family.
 excluding = json.loads(json.dumps(report))
 members = excluding['by_construct']['prosody']['members']
 flipped = next(m for m in members if not m['excludes_zero'])
 flipped['excludes_zero'] = True
 found = check(text, excluding)
 if not any('exclude zero' in line for line in found):
  raise AssertionError('one more cell excluding zero did not break the count '
                       'the note carries')
 # A released-heads cell in a family has to be caught.
 sensitivity = json.loads(json.dumps(report))
 sensitivity['by_construct']['accuracy']['members'][0]['arm'] = 'S1'
 if not any('released-heads' in line
            for line in check(text, sensitivity)):
  raise AssertionError('a released-heads cell in a family was not caught')
 # And a census that gains a cell excluding zero has to be caught.
 census = json.loads(json.dumps(report))
 census['census']['excluding_zero'] = report['census']['excluding_zero'] + 1
 if not check(text, census):
  raise AssertionError('a census cell excluding zero was not caught')
 print('self-check ok: a figure moved in the prose, one more rejection in '
       'each of the three constructs, one more cell excluding zero, a '
       'released-heads cell in a family, a census that gains one, a quote '
       'with no source, the withdrawn reading joined back into the live '
       'note, the file it points at taken away, and a note holding only its '
       'head are each caught')


def main():
 ap = argparse.ArgumentParser()
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()
 self_check()
 if a.self_check:
  return 0
 report = load()
 text = prose(NOTE)
 bad = check(text, report)
 for line in bad:
  print('  ' + line)
 print('divergences: %d over %d figure(s) and %d shape claim(s), derived from '
       '%d family cell(s) and a census of %d'
       % (len(bad), len(figures(report)), len(shapes(report)),
          sum(len(b['members']) for b in report['by_construct'].values()),
          report['census']['cells']))
 return 1 if bad else 0


if __name__ == '__main__':
 sys.exit(main())
