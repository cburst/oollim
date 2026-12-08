"""Checks every figure of README.md against the records this request carries.

Run it from the module directory, or from anywhere with no arguments: it reads
the records beside it. Each figure is derived from a record and then required
in the card verbatim, so a figure in the card that no record gives is a
divergence, and a figure a record gives that the card states differently is
also a divergence.

--self-check plants a defect of its own kind, once per figure this program
derives, in a copy of the module, runs this program against the copy and
requires a refusal for each. A plant that cannot change the document, or a
copy where the unplanted run does not pass, is reported rather than counted.
"""
import gzip
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'

ARMS = ['F0', 'F1', 'F2', 'F3', 'F4', 'F5', 'F6']
# A COUNT THE CARD SPELLS OUT is still a count, so it is required in words.
WORDS = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
         6: 'six', 7: 'seven', 8: 'eight', 9: 'nine', 10: 'ten',
         11: 'eleven', 12: 'twelve'}
PRIMARY = 'P_ref, release gain'
GAIN1 = 'P_ref, gain 1'


def load(path):
 if str(path).endswith('.gz'):
  return json.loads(gzip.open(path, 'rt', encoding='utf-8').read())
 return json.loads(Path(path).read_text(encoding='utf-8'))


def four(value):
 """The four decimals every table of this module prints."""
 return '%.4f' % value


def signed(value):
 return '%+.4f' % value


def derive():
 """value -> what it is, every figure this program takes from a record."""
 said = {}

 def say(value, what):
  said.setdefault(value, []).append(what)

 arms = load(RESULTS / 'arms.json')
 primary = arms['by_run'][PRIMARY]
 for arm in ARMS:
  cell = primary['arms'][arm]['by_construct']
  for construct in ('fluency', 'prosody'):
   say(four(cell[construct]['spearman']),
       'the %s reading of %s in the primary run' % (construct, arm))
  if arm == 'F0':
   continue
  paired = primary['paired_against_F0'][arm]
  for construct in ('fluency', 'prosody'):
   say(four(abs(paired[construct]['difference'])),
       'the %s difference of %s against F0' % (construct, arm))

 # the rows of every fit, which the card states once
 rows = arms['rows']
 say('{:,}'.format(rows['fitted_on']), 'the rows every arm is fitted on')
 say('{:,}'.format(rows['read_on']), 'the rows every arm is read on')
 say('{:,}'.format(arms['resamples']), 'the draws of every interval')
 say(str(arms['seed']), 'the seed of every interval')

 # the sensitivity of the per-block gain
 moves = []
 for arm in ('F1', 'F2', 'F3'):
  for construct in ('fluency', 'prosody'):
   moves.append(abs(arms['by_run'][GAIN1]['paired_against_F0'][arm]
                    [construct]['difference']))
 say(four(max(moves)), 'the largest move of F1, F2 and F3 with the gain at 1')
 costs, excludes = [], 0
 for run in (PRIMARY, 'P_px, release gain'):
  for arm in ('F1', 'F2', 'F3'):
   for construct in ('fluency', 'prosody'):
    cell = arms['by_run'][run]['paired_against_F0'][arm][construct]
    costs.append(abs(cell['difference']))
    if cell['low'] > 0 or cell['high'] < 0:
     excludes += 1
 say(four(min(costs)), 'the smallest cost of the gain over the twelve cells')
 say(four(max(costs)), 'the largest cost of the gain over the twelve cells')
 say(str(excludes), 'the cells of the twelve whose interval excludes zero')

 # the census of what the pause block counts
 census = load(RESULTS / 'pauses-in-speech-2026-12-07' / 'pauses-in-speech.json')
 say('{:,}'.format(census['recordings']), 'the recordings both detectors reach')
 setting = load(RESULTS / 'arms.json')['primary_setting_of_d1']
 if setting not in census['by_setting']:
  raise SystemExit('the census has no entry for %s, which the arms record '
                   'names as the primary setting of D1' % setting)
 primary_setting = census['by_setting'][setting]
 for key, what in (('internal_pauses', 'the internal pauses at the primary setting'),
                   ('entirely_outside_the_aligned_speech',
                    'the pauses entirely outside the aligned speech'),
                   ('straddling_an_edge', 'the pauses that straddle an edge'),
                   ('wholly_inside_the_aligned_speech',
                    'the pauses wholly inside the speech')):
  say('{:,}'.format(primary_setting[key]), what)

 # what restricting the block to those does
 restricted = load(RESULTS / 'restricted-2026-12-07' / 'arms.json')
 for arm, construct in (('F4', 'fluency'), ('F4', 'prosody'), ('F5', 'fluency')):
  before = arms['by_run'][PRIMARY]['paired_against_F0'][arm][construct]['difference']
  after = restricted['by_run'][PRIMARY]['paired_against_F0'][arm][construct]['difference']
  say(four(abs(after - before)),
      'what restricting the block moves %s in %s' % (arm, construct))

 # the readings in which some arm reads above F0
 above, margin, readings = 0, 0.0, 0
 for report in (arms, restricted,
                load(RESULTS / 'arms_d2_300ms.json'),
                load(RESULTS / 'arms-300ms-d1-2026-12-07' / 'arms-d1-300ms.json')):
  for run in report['by_run']:
   readings += 1
   best = max(max(cell[construct]['difference'] for construct in
                  ('fluency', 'prosody'))
              for cell in report['by_run'][run]['paired_against_F0'].values())
   if best > 0:
    above += 1
    margin = max(margin, best)
 say(str(readings), 'the readings the arms records of this module hold')
 say(str(above), 'the readings in which some arm reads above F0')
 say('%.6f' % margin, 'the largest margin any arm has over F0')
 say(four(margin), 'that margin at the four decimals the tables print')

 # the marginal intervals of the limits paragraph, and the paired one
 for arm in ('F0', 'F1'):
  low, high = primary['arms'][arm]['by_construct']['fluency']['interval_95']
  say(four(low), 'the low end of the fluency interval of %s' % arm)
  say(four(high), 'the high end of the fluency interval of %s' % arm)
 paired = primary['paired_against_F0']['F1']['fluency']
 say(signed(paired['low']), 'the low end of the paired interval of F1')
 say(signed(paired['high']), 'the high end of the paired interval of F1')
 return said


def flat(text):
 return ' '.join(text.split())


def phrase(text):
 r"""A pattern for one claim: its words, with any run of whitespace between.

 The card is hard wrapped, so a claim and its figure sit on different lines.
 Matching the words with r'\s+' between them reads the claim wherever the
 wrapping put it, and a rewrap cannot silence the requirement.
 """
 return re.compile(r'(?<![\w.,+-])'
                   + r'\s+'.join(re.escape(word) for word in text.split())
                   + r'(?![\w]|[.,]\d)')


def table(root):
 """arm -> the cells of its row, from the record: reading, difference, both.

 A row whose two constructs are swapped, or whose difference has the wrong
 sign or belongs to another arm, still holds every value, so each cell is
 required in its place.
 """
 arms = load((root / 'results' / 'arms.json'))
 primary = arms['by_run'][PRIMARY]
 out = {}
 for arm in ARMS:
  cell = primary['arms'][arm]['by_construct']
  row = [four(cell['fluency']['spearman'])]
  if arm == 'F0':
   row.append('base')
  else:
   row.append(signed(primary['paired_against_F0'][arm]['fluency']['difference']))
  row.append(four(cell['prosody']['spearman']))
  if arm == 'F0':
   row.append('base')
  else:
   row.append(signed(primary['paired_against_F0'][arm]['prosody']['difference']))
  out[arm] = row
 return out


def rows(card):
 """Every table row of the card, as its cells, bold aside."""
 out = []
 for line in card.split('\n'):
  if not line.strip().startswith('|'):
   continue
  out.append([one.replace('*', '').strip()
              for one in line.strip().strip('|').split('|')])
 return out


def rows_of(card):
 """arm -> the cells of its row as the card prints them, bold aside."""
 out = {}
 for cells in rows(card):
  if cells and re.fullmatch(r'F\d', cells[0]):
   out.setdefault(cells[0], []).append(cells[1:])
 return out


def width(blocks, name):
 """The width of one block of an arm, from the record's own label."""
 for block in blocks:
  if block.split(':')[0] == name:
   return int(block.split(':')[1])
 raise SystemExit('no block named %s in %r, so the gain of it cannot be '
                  'derived' % (name, blocks))


def claims(root):
 """(label, the words the card has to carry) for every claim derived here.

 Each figure goes in with the words that make it that figure, so a figure
 moved into another sentence, or a count changed in words, is refused.
 """
 arms = load(root / 'results' / 'arms.json')
 primary = arms['by_run'][PRIMARY]
 census = load(root / 'results' / 'pauses-in-speech-2026-12-07'
               / 'pauses-in-speech.json')
 restricted = load(root / 'results' / 'restricted-2026-12-07' / 'arms.json')
 out = []

 def need(label, text):
  out.append((label, text))

 rows = arms['rows']
 need('the rows every arm is fitted on',
      'fitted on the {:,} covered training utterances'.format(rows['fitted_on']))
 need('the rows every arm is read on',
      'read on the {:,} covered development utterances'.format(rows['read_on']))
 need('the draws and the seed of every interval',
      'intervals at {:,} draws and seed {:d}'.format(arms['resamples'],
                                                     arms['seed']))

 # the best arm that is not the base, which is a reading and a name together
 best, value = None, None
 for arm in ARMS:
  if arm == 'F0':
   continue
  one = primary['paired_against_F0'][arm]['fluency']['difference']
  if value is None or one > value:
   best, value = arm, one
 need('the best arm that is not the base',
      'best non-base arm is %s at %s' % (best, signed(value)))

 # the per-block gain, from the widths the record names
 blocks = primary['arms']['F3']['blocks']
 need('the gain of the two encoders', '1.000 for each encoder')
 need('the gain of the phone diagnostics',
      '%.3f for the %d phone diagnostics'
      % (math.sqrt(2048.0 / width(blocks, 'ipa')), width(blocks, 'ipa')))
 need('the gain of the pause columns',
      '%.3f for the %d pause columns'
      % (math.sqrt(2048.0 / width(blocks, 'P')), width(blocks, 'P')))

 moves = [abs(arms['by_run'][GAIN1]['paired_against_F0'][arm][construct]
              ['difference'])
          for arm in ('F1', 'F2', 'F3') for construct in ('fluency', 'prosody')]

 costs, excludes = [], 0
 for run in (PRIMARY, 'P_px, release gain'):
  for arm in ('F1', 'F2', 'F3'):
   for construct in ('fluency', 'prosody'):
    cell = arms['by_run'][run]['paired_against_F0'][arm][construct]
    costs.append(abs(cell['difference']))
    if cell['low'] > 0 or cell['high'] < 0:
     excludes += 1
 need('the move at gain 1 against the cost at the release gain',
      'largest move from the base is %s, where with the release gain the same '
      'blocks cost between %s and %s'
      % (four(max(moves)), four(min(costs)), four(max(costs))))
 need('the cells of the twelve whose interval excludes zero',
      '%s of the twelve cells exclude zero' % WORDS[excludes])

 setting = arms['primary_setting_of_d1']
 if setting not in census['by_setting']:
  raise SystemExit('the census has no entry for %s, which the arms record '
                   'names as the primary setting of D1' % setting)
 at = census['by_setting'][setting]
 need('the recordings both detectors reach',
      'the {:,} recordings both detectors reach'.format(census['recordings']))
 need('the pauses outside the speech, over the internal pauses',
      '{:,} of the {:,} internal pauses'.format(
       at['entirely_outside_the_aligned_speech'], at['internal_pauses']))
 need('the pauses that straddle an edge',
      '{:,} straddle an edge'.format(at['straddling_an_edge']))
 need('the pauses wholly inside the speech',
      '{:,} are wholly inside'.format(at['wholly_inside_the_aligned_speech']))
 need('the pauses the restricted block is built from',
      'restricted to those {:,}'.format(at['wholly_inside_the_aligned_speech']))

 # what the restriction moves, with the direction the record gives
 moved = {}
 for arm in ('F4', 'F5'):
  for construct in ('fluency', 'prosody'):
   before = primary['paired_against_F0'][arm][construct]['difference']
   after = (restricted['by_run'][PRIMARY]['paired_against_F0'][arm][construct]
            ['difference'])
   moved[(arm, construct)] = after - before
 if moved[('F4', 'fluency')] >= 0 or moved[('F4', 'prosody')] >= 0:
  raise SystemExit('the card says the restriction costs F4 in both constructs '
                   'and the record moves it by %+.4f and %+.4f'
                   % (moved[('F4', 'fluency')], moved[('F4', 'prosody')]))
 need('what the restriction costs F4, in both constructs',
      'falls by %s in fluency and %s in prosody'
      % (four(abs(moved[('F4', 'fluency')])),
         four(abs(moved[('F4', 'prosody')]))))
 need('what the restriction gains F5',
      'F5 gains most at %s' % signed(max(moved[('F5', 'fluency')],
                                         moved[('F5', 'prosody')])))

 above, margin, readings = 0, 0.0, 0
 for report in (arms, restricted,
                load(root / 'results' / 'arms_d2_300ms.json'),
                load(root / 'results' / 'arms-300ms-d1-2026-12-07'
                     / 'arms-d1-300ms.json')):
  for run in report['by_run']:
   readings += 1
   best_of = max(max(cell[construct]['difference']
                     for construct in ('fluency', 'prosody'))
                 for cell in report['by_run'][run]['paired_against_F0'].values())
   if best_of > 0:
    above += 1
    margin = max(margin, best_of)
 need('the readings the arms records of this module hold',
      'Of the %d readings' % readings)
 need('the readings in which some arm reads above F0',
      '%d have some arm above F0' % above)
 need('the largest margin any arm has over F0',
      'largest margin being %.6f' % margin)
 need('that margin at the four decimals the tables print',
      'printed as %s' % four(margin))

 said = []
 for arm in ('F0', 'F1'):
  cell = primary['arms'][arm]['by_construct']['fluency']
  low, high = cell['interval_95']
  said += [four(cell['spearman']), four(low), four(high)]
 need('the two fluency intervals of the limits',
      'F0 fluency is %s [%s, %s] and F1 %s [%s, %s]' % tuple(said))
 paired = primary['paired_against_F0']['F1']['fluency']
 need('the paired interval of the difference of F1',
      'difference, [%s, %s]' % (signed(paired['low']), signed(paired['high'])))
 return out


def check(root=HERE, say=print):
 """Returns the divergences, printing what was derived."""
 card = (root / 'README.md').read_text(encoding='utf-8')
 bad = []
 said = derive() if root == HERE else derive_in(root)

 # the header of the table, which says which column is which: swapping two
 # names there moves every reading of the table and leaves every figure in it.
 HEAD = ['arm', 'blocks', 'fluency', 'against F0', 'prosody', 'against F0']
 heads = [row for row in rows(card) if row == HEAD]
 if len(heads) != 1:
  bad.append('the card has %d row(s) whose cells are %s, so the columns of '
             'the table are not the columns this reads'
             % (len(heads), ', '.join(HEAD)))

 # the table, row by row
 printed = rows_of(card)
 for arm, cells in sorted(table(root).items()):
  here = printed.get(arm)
  if not here:
   bad.append('the card has no table row for %s' % arm)
   continue
  if len(here) > 1:
   bad.append('the card has %d table rows for %s, so this rule cannot say '
              'which one is the reading' % (len(here), arm))
   continue
  got = here[0]
  if len(got) < 5:
   bad.append('the row of %s has %d cell(s) after the arm and the reading '
              'needs five: %r' % (arm, len(got), got))
   continue
  for column, (want, mine) in enumerate(zip(cells, got[1:5])):
   if want != mine:
    bad.append('the row of %s states %s in column %d where the record gives '
               '%s' % (arm, mine or 'nothing', column + 3, want))

 # every other claim, with the words that make the figure that figure
 for label, text in claims(root):
  found = phrase(text).findall(card)
  if not found:
   bad.append('the card does not say %r, which is %s' % (text, label))
  elif len(found) > 1:
   bad.append('the card says %r %d times, so this rule cannot say which one '
              'claims %s' % (text, len(found), label))

 stated = set(re.findall(r'\d+\.\d{4}', card))
 derived = {value.lstrip('+-') for value in said}
 for one in sorted(stated - derived):
  bad.append('the card states %s and no record of this request gives it' % one)
 say('%d claim(s) and %d table row(s) required with their words, and %d of the '
     '%d four-decimal figures the card states are derived here'
     % (len(claims(root)), len(table(root)), len(stated & derived),
        len(stated)))
 for one in bad:
  say(' - %s' % one)
 say('divergences: %d' % len(bad))
 return bad


def derive_in(root):
 """derive(), but reading the records of another copy of the module."""
 global HERE, RESULTS
 keep = (HERE, RESULTS)
 HERE, RESULTS = root, root / 'results'
 try:
  return derive()
 finally:
  HERE, RESULTS = keep


def plants(card, root):
 """(why, the card with one defect) for every plant, planted in place.

 THE PLANT GOES INSIDE THE PASSAGE THE RULE MATCHED. A figure the card
 states twice, moved in both places at once, is refused by whichever rule
 reads either one, and that measures the figure and not the rule.
 """
 out = []

 def move(text):
  """The same figure with its last digit moved, as a string."""
  return text[:-1] + str((int(text[-1]) + 1) % 10)

 # the table, cell by cell, in the row of that arm alone
 for arm, cells in sorted(table(root).items()):
  for line in card.split('\n'):
   bare = [one.replace('*', '').strip()
           for one in line.strip().strip('|').split('|')]
   if not line.strip().startswith('|') or not bare or bare[0] != arm:
    continue
   for cell in cells:
    if cell == 'base':
     continue
    if cell not in line:
     out.append(('the row of %s does not print %s, so this plant cannot say '
                 'anything' % (arm, cell), None))
     continue
    broken = line.replace(cell, move(cell), 1)
    out.append(('%s moved in the row of %s' % (cell, arm),
                card.replace(line, broken, 1)))
   # and the two readings of the row swapped, which leaves every figure present
   if cells[0] != cells[2] and cells[0] in line and cells[2] in line:
    swapped = line.replace(cells[0], '<<>>', 1).replace(cells[2], cells[0], 1)
    swapped = swapped.replace('<<>>', cells[2], 1)
    out.append(('the two constructs of %s swapped' % arm,
                card.replace(line, swapped, 1)))
   # and the sign of a difference dropped
   for cell in (cells[1], cells[3]):
    if cell.startswith('-') and cell in line:
     out.append(('the sign of %s in the row of %s' % (cell, arm),
                 card.replace(line, line.replace(cell, cell[1:], 1), 1)))
   break

 # THE HEADER OF THE TABLE, with two of its names swapped, which moves every
 # reading of the table and leaves every figure of it in place.
 for line in card.split('\n'):
  bare = [one.replace('*', '').strip()
          for one in line.strip().strip('|').split('|')]
  if bare == ['arm', 'blocks', 'fluency', 'against F0', 'prosody',
              'against F0']:
   swapped = line.replace('fluency', '<<>>', 1).replace('prosody', 'fluency', 1)
   out.append(('the two constructs swapped in the header of the table',
               card.replace(line, swapped.replace('<<>>', 'prosody', 1), 1)))
   break
 else:
  out.append(('the card prints no header row of the table, so this plant '
              'cannot say anything', None))

 # every other claim, inside the passage this rule matched and nowhere else
 for label, text in claims(root):
  found = phrase(text).search(card)
  if not found:
   out.append(('the card does not carry %r, so its plant cannot say anything'
               % text, None))
   continue
  said = found.group(0)
  numbers = re.findall(r'\d[\d,]*(?:\.\d+)?', said)
  for one in numbers:
   broken = said.replace(one, move(one), 1)
   if broken == said:
    continue
   out.append(('%s of %s' % (one, label),
               card[:found.start()] + broken + card[found.end():]))
   longer = said.replace(one, one + '1', 1)
   out.append(('%s of %s with a digit more' % (one, label),
               card[:found.start()] + longer + card[found.end():]))
  for word, other in (('two', 'three'), ('three', 'four'), ('one', 'two'),
                      ('twelve', 'eleven')):
   if re.search(r'\b%s\b' % word, said):
    broken = re.sub(r'\b%s\b' % word, other, said, count=1)
    out.append(('%s written as %s in %s' % (word, other, label),
                card[:found.start()] + broken + card[found.end():]))
    break
  if not numbers and not any(re.search(r'\b%s\b' % word, said)
                             for word in ('two', 'three', 'one', 'twelve')):
   out.append(('%r taken out of the card' % text,
               card[:found.start()] + card[found.end():]))
 return out


def self_check():
 """Plants each defect in a copy of the module and requires the refusal."""
 with tempfile.TemporaryDirectory() as box:
  copy = Path(box) / 'X7'
  shutil.copytree(HERE, copy, ignore=shutil.ignore_patterns('__pycache__'))
  clean = check(copy, say=lambda *a: None)
  if clean:
   raise SystemExit('the unplanted copy does not pass, so no plant below '
                    'measures anything: %s' % clean[0])
  card = copy / 'README.md'
  original = card.read_text(encoding='utf-8')
  planted = 0
  for why, broken in plants(original, copy):
   if broken is None:
    card.write_text(original, encoding='utf-8')
    raise SystemExit(why)
   if broken == original:
    card.write_text(original, encoding='utf-8')
    raise SystemExit('planting %s changed nothing' % why)
   card.write_text(broken, encoding='utf-8')
   if not check(copy, say=lambda *a: None):
    card.write_text(original, encoding='utf-8')
    raise SystemExit('the card passes with %s' % why)
   planted += 1
  card.write_text(original, encoding='utf-8')
  if check(copy, say=lambda *a: None):
   raise SystemExit('the card as committed does not pass once restored')
 print('self-check ok: %d plant(s), each inside the passage its own rule reads'
       % planted)
 return 0


def main():
 if '--self-check' in sys.argv:
  return self_check()
 return 1 if check() else 0


if __name__ == '__main__':
 raise SystemExit(main())
