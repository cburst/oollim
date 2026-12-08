#!/usr/bin/env python3
"""Derives every figure of the X4 card and requires it where the card says it.

Nothing here is written by hand. The released heads, the exposure pair and its
paired interval come from `prefixed-reading.json`, the refit differences and
the run's settings from `metrics.json`, the two descriptive arms from
`tables.md`, and the agreement of the stored correlations with their
recomputation from `predictions.npz`. Each derived figure is then required in
the words the card states it in, with a boundary at each end, so a figure that
moves while its sentence stays is reported.

The two result tables are read cell by cell: a row of the card has to be one
of the derived rows, cell for cell and sign for sign, and each derived row has
to appear exactly once.

  python3 contrib/X4/results/check_card.py
  python3 contrib/X4/results/check_card.py --self-check

The second moves each derived figure inside the passage its rule reads and
requires the refusal. It needs numpy.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CARD = HERE.parent / 'README.md'


def phrase(text):
 r"""A pattern for one claim: its words, with any run of whitespace between."""
 return re.compile(r'(?<![\w.,+-])'
                   + r'\s+'.join(re.escape(word) for word in text.split())
                   + r'(?![\w]|[.,]\d)')


def rows_of(text):
 """Every table row of the text, as its cells, bold aside."""
 out = []
 for line in text.split('\n'):
  if not line.strip().startswith('|'):
   continue
  out.append([one.replace('*', '').strip()
              for one in line.strip().strip('|').split('|')])
 return out


def correlation(left, right):
 """Pearson, both arguments flattened, which is the correction of `fast_pearson`.

 A column of shape (n, 1) against a vector of shape (n,) broadcasts to an
 outer difference without the flatten, and returns a number near zero while
 raising nothing. The self-check measures that rather than asserting it.
 """
 a = np.asarray(left, dtype=np.float64).reshape(-1)
 b = np.asarray(right, dtype=np.float64).reshape(-1)
 if a.size != b.size:
  raise ValueError('%d values against %d' % (a.size, b.size))
 a = a - a.mean()
 b = b - b.mean()
 under = float(np.sqrt((a * a).sum() * (b * b).sum()))
 return float((a * b).sum() / under) if under > 0 else None


def unflattened(left, right):
 """What the form before the correction returned, for the self-check only."""
 a = np.asarray(left, dtype=np.float64)
 b = np.asarray(right, dtype=np.float64)
 a = a - a.mean()
 b = b - b.mean()
 under = float(np.sqrt((a * a).sum() * (b * b).sum()))
 return float((a * b).sum() / under) if under > 0 else None


def column_of(records, held):
 """The target column of each construct, derived, because nothing states it."""
 targets = held['targets']
 out = {}
 for construct in sorted({r['construct'] for r in records}):
  mine = [r for r in records if r['construct'] == construct]
  off = [max(abs(correlation(held[r['key']], targets[:, j])
                 - r['coverage']['T-all']['pearson']) for r in mine)
         for j in range(targets.shape[1])]
  ranked = sorted(range(targets.shape[1]), key=lambda j: off[j])
  if off[ranked[0]] > 1e-6 or off[ranked[1]] < off[ranked[0]] * 1000:
   raise SystemExit('the target column of %s is not decided: %.3e against '
                    '%.3e' % (construct, off[ranked[0]], off[ranked[1]]))
  out[construct] = ranked[0]
 return out


def worst_residual(records, held):
 """The largest disagreement between a stored correlation and its recomputation."""
 columns = column_of(records, held)
 targets = held['targets']
 worst = 0.0
 for r in records:
  value = correlation(held[r['key']], targets[:, columns[r['construct']]])
  worst = max(worst, abs(value - r['coverage']['T-all']['pearson']))
 return worst


def descriptive(tables):
 """The two arms of the card's sentence, from the one dev rule, by cell.

 FROM THE T-ALL TABLE AND NOT THE T-COV ONE. Both carry the same roles under
 the same rule, four tenths of a point apart, so a reader of the whole file
 picks up whichever came last. The section is cut at its own headings.
 """
 start = tables.index('## Upstream exposure, reported side by side')
 part = tables[start:]
 part = part[part.index('### T-all'):part.index('### T-cov')]
 out = {}
 for cells in rows_of(part):
  if len(cells) != 7 or cells[3] != 'development-selected':
   continue
  if cells[2] in ('xeus+xlsr', 'xeus+xlsr+ipa') and cells[1].startswith(
    ('clean reference', 'S3, exposed')):
   out[(cells[0], cells[2])] = cells[4].split()[0]
 return out


def derive():
 """Every figure of the card, from the records, with nothing read off the card."""
 record = json.loads((HERE / 'metrics.json').read_text())
 run, records = record['run'], record['records']
 if run['schema_version'] != 'x4-test-evaluation-v1':
  raise SystemExit('this program reads x4-test-evaluation-v1 and the record '
                   'says %r' % run['schema_version'])
 reading = json.loads((HERE / 'prefixed-reading.json').read_text())
 if reading['schema_version'] != 'x4-prefixed-reading-v1':
  raise SystemExit('this program reads x4-prefixed-reading-v1 and the record '
                   'says %r' % reading['schema_version'])
 held = np.load(HERE / 'predictions.npz')
 keys = {r['key'] for r in records}
 return {
  'run': run,
  'records': records,
  'reading': reading,
  'arrays': len([n for n in held.files if n in keys]),
  'worst': worst_residual(records, held),
  'descriptive': descriptive((HERE / 'tables.md').read_text()),
 }


def released_rows(reading):
 """The released table, one row per construct, as the card has to carry it."""
 out = []
 for construct in ('accuracy', 'fluency', 'prosody'):
  one = reading['released'][construct]
  out.append([construct, '`%s`' % one['blocks'], '%.4f' % one['pearson'],
              '[%.4f, %.4f]' % (one['low'], one['high'])])
 return out


def exposure_rows(reading):
 """The exposure table of accuracy, with the paired difference and its sign."""
 gap = reading['exposure']['accuracy']
 against = int(round(gap['p'] * (gap['draws_usable'] + 1) / 2.0)) - 1
 if against:
  tail = 'and %d draw(s) of %d fell at or below zero' % (against,
                                                         gap['draws_usable'])
 else:
  tail = 'and no draw of %s fell at or below zero' % format(
   gap['draws_usable'], ',d')
 return [
  ['`%s`, the released set' % gap['with_exposed'],
   '%.4f' % gap['with_pearson']],
  ['`%s`, the same set without the exposed blocks' % gap['without_exposed'],
   '%.4f' % gap['without_pearson']],
  ['difference, paired',
   '%+.4f [%+.4f, %+.4f], %s' % (gap['difference'], gap['low'], gap['high'],
                                 tail)],
 ]


def refits(records):
 """What refitting on the train partition moves, per construct, S2 against S1."""
 def one(system, construct):
  for r in records:
   if (r['system'] == system and r['construct'] == construct
       and r['rule'] == 'spearman'):
    return r['coverage']['T-all']['pearson']
  return None
 out = []
 for construct in ('accuracy', 'fluency', 'prosody'):
  out.append('%+.4f' % (one('S2', construct) - one('S1', construct)))
 return out


def claims(found):
 """Every figure the card has to state, in the words it states it in."""
 run, reading = found['run'], found['reading']
 out = [
  'Resamples %d, seed %d' % (run['resamples'], run['seed']),
  'Coverage: T-all %d utterances, T-cov %d'
  % (max(r['coverage']['T-all']['n'] for r in found['records']),
     max(r['coverage']['T-cov']['n'] for r in found['records'])),
  'bootstrap interval over %s draws, seed %d'
  % (format(reading['resamples'], ',d'), reading['seed']),
  'within %.1e' % (np.ceil(found['worst'] * 1e10) / 1e10),
  '%d prediction arrays' % found['arrays'],
  'In the order accuracy, fluency, prosody they are %s, %s and %s'
  % tuple(refits(found['records'])),
 ]
 clean = found['descriptive']
 out.append('`xeus+xlsr+ipa` reads %s in fluency where the clean `xeus+xlsr` '
            'reads %s, and %s in prosody where it reads %s'
            % (clean[('fluency', 'xeus+xlsr+ipa')],
               clean[('fluency', 'xeus+xlsr')],
               clean[('prosody', 'xeus+xlsr+ipa')],
               clean[('prosody', 'xeus+xlsr')]))
 return out


HEADS = (['construct', 'released block set', 'Pearson on T-all', 'interval'],
         ['arm', 'Pearson on T-all'])


def check(card, found):
 """Everything the card gets wrong, as sentences a reader can act on."""
 bad = []
 for text in claims(found):
  if not phrase(text).search(card):
   bad.append('the card does not say %r' % text)
 held = rows_of(card)
 for head in HEADS:
  seen = [one for one in held if one == head]
  if len(seen) != 1:
   bad.append('the card has %d row(s) whose cells are %s, and a table read '
              'cell by cell needs exactly one of each header'
              % (len(seen), ', '.join(head)))
 for what, wanted in (('released', released_rows(found['reading'])),
                      ('exposure', exposure_rows(found['reading']))):
  for cells in wanted:
   seen = [one for one in held if one == cells]
   if len(seen) != 1:
    bad.append('the %s table has %d row(s) reading %s, and the record gives '
               'exactly one' % (what, len(seen), ' | '.join(cells)))
 return bad


def plants(card, found):
 """Each derived figure moved where its rule reads it, with what it should catch."""
 def move(text):
  digits = re.findall(r'\d', text)
  return text.replace(digits[-1], str((int(digits[-1]) + 1) % 10), 1) \
   if digits else None

 out = []
 for text in claims(found):
  for altered in (move(text), text + '1'):
   if not altered or not phrase(text).search(card):
    out.append(('the claim %r is not in the card to plant in' % text, None))
    continue
   found_at = phrase(text).search(card)
   out.append(('%r moved to %r' % (text, altered),
               card[:found_at.start()] + altered + card[found_at.end():]))
 for cells in (released_rows(found['reading'])
               + exposure_rows(found['reading'])):
  # The RAW line, because a cell of the card may be bold in part and the
  # comparison strips the marks: rebuilding the row from the derived cells
  # would plant a row the card does not hold and pass for the wrong reason.
  raw = [line for line in card.split('\n')
         if line.strip().startswith('|') and rows_of(line) == [cells]]
  if len(raw) != 1:
   out.append(('the row %r is in the card %d time(s), not once'
               % (' | '.join(cells), len(raw)), None))
   continue
  parts = raw[0].strip().strip('|').split('|')
  for n, cell in enumerate(parts):
   digits = re.findall(r'\d', cell)
   if not digits:
    continue
   moved = list(parts)
   moved[n] = cell.replace(digits[-1], str((int(digits[-1]) + 1) % 10), 1)
   out.append(('cell %d of %r moved' % (n, ' | '.join(cells)),
               card.replace(raw[0], '|' + '|'.join(moved) + '|', 1)))
 # THE ORDER OF THE THREE REFIT CHANGES, which is what the changelog line is
 # there to correct: the three values with two of them exchanged has to be
 # refused, and moving a digit would not test that.
 order = refits(found['records'])
 right = 'In the order accuracy, fluency, prosody they are %s, %s and %s' % tuple(order)
 wrong = ('In the order accuracy, fluency, prosody they are %s, %s and %s'
          % (order[1], order[0], order[2]))
 at = phrase(right).search(card)
 out.append(('the three refit changes exchanged',
             card[:at.start()] + wrong + card[at.end():] if at else None))
 head = '| ' + ' | '.join(HEADS[0]) + ' |'
 swapped = '| ' + ' | '.join([HEADS[0][0], HEADS[0][2], HEADS[0][1],
                              HEADS[0][3]]) + ' |'
 out.append(('the header of the released table reordered',
             card.replace(head, swapped, 1) if head in card else None))
 return out


def self_check(found):
 """Measure the checker against a card it should refuse, case by case."""
 card = CARD.read_text()
 if check(card, found):
  raise SystemExit('the card itself is refused, so no plant means anything')
 # THE SAME PAIR THE FULL CHECKER USES, so the two programs report the same
 # pair of values for the defect the changelog describes. The flatten has to
 # be the identity on a vector as well, or it would be a second change.
 rng = np.random.default_rng(0)
 truth = rng.standard_normal(500)
 mine = truth * 0.9 + rng.standard_normal(500) * 0.1
 flat = correlation(mine.reshape(-1, 1), truth)
 blind = unflattened(mine.reshape(-1, 1), truth)
 if not (flat > 0.9 and abs(blind) < 1e-3):
  raise SystemExit('the demonstration of the flatten does not hold: %r and %r'
                   % (flat, blind))
 if correlation(mine, truth).hex() != flat.hex():
  raise SystemExit('the flatten changed the value of a one dimensional input')
 missed = []
 for what, altered in plants(card, found):
  if altered is None or not check(altered, found):
   missed.append(what)
 if missed:
  raise SystemExit('%d plant(s) passed: %s' % (len(missed),
                                               '; '.join(missed[:4])))
 print('self-check ok: a column against a vector reads %.6f unflattened and '
       '%.4f flattened, and %d plant(s) in a copy of the card, each refused'
       % (abs(blind), flat, len(plants(card, found))))
 return 0


def main(argv):
 found = derive()
 if '--self-check' in argv:
  return self_check(found)
 card = CARD.read_text()
 bad = check(card, found)
 for one in bad:
  print('  %s' % one)
 print('%d divergence(s) over %d claim(s), %d table row(s) and %d prediction '
       'array(s), every stored correlation recomputing to within %.3e'
       % (len(bad), len(claims(found)),
          len(released_rows(found['reading']))
          + len(exposure_rows(found['reading'])), found['arrays'],
          found['worst']))
 return 1 if bad else 0


if __name__ == '__main__':
 sys.exit(main(sys.argv[1:]))
