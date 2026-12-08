#!/usr/bin/env python3
"""Derives the figures of the X15 card and requires each where the card says it.

Nothing here is written by hand. The two readings come from the
`segment_evaluation.json` of each results directory, the diphthong counts from
`development-2026-12-04/two-token-phones.json`, and the two shares, 6.8 and
93.3 per cent, are computed from those counts rather than quoted. Each figure
is then required in the words the card states it in, with a boundary at each
end, so a figure that moves while its sentence stays is reported. The two
result tables are read cell by cell and sign by sign, and each derived row has
to appear exactly once.

  python3 contrib/X15/results/check_card.py
  python3 contrib/X15/results/check_card.py --self-check

Every decimal below the Results heading is swept: it has to be one a record
gave or one of the three correlations this card quotes from another paper, so
a sentence added with a figure nobody derived is a divergence. The level of
an interval is read from the program that computed the records, the count of
properties by running that program, and the digest of the uncommitted scores
file from the sha256 the test note records, recomputed from the file when it
is on the machine.

The second moves each derived figure inside the passage its rule reads and
requires the refusal, and exchanges the level, the partition, the direction
and the level of the interval in every claim that names one. It reads the records with the standard library and runs
`ctc_graphs.py --self-check`, which needs torch, for the one residual of the
card that no record holds.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARD = HERE.parent / 'README.md'
READINGS = (('development', 'development-2026-12-04'),
            ('test', 'test-2026-12-04'))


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


def read():
 """The records, and nothing read off the card."""
 found = {}
 for what, where in READINGS:
  record = json.loads((HERE / where / 'segment_evaluation.json').read_text())
  if record['schema_version'] != 'x15-segment-evaluation-v2':
   raise SystemExit('this program reads x15-segment-evaluation-v2 and the %s '
                    'record says %r' % (what, record['schema_version']))
  found[what] = record
 found['two_token'] = json.loads(
  (HERE / 'development-2026-12-04' / 'two-token-phones.json').read_text())
 found['enumeration'] = enumeration_residual()
 found['properties'] = properties_stated()
 found['digest'] = product_digest()
 found['logs'] = {}
 for what, where, leaf in (
   ('development', 'development-2026-12-04', 'scores-train-split.log'),
   ('test', 'test-2026-12-04', 'scores-test-partition.log')):
  found['logs'][what] = (HERE / where / leaf).read_text()
 return found


def timing(log, leaf):
 """The duration of a scoring pass and its per-utterance rate, from its log.

 The record of a reading holds no duration, so the log is the only source of
 the two time figures the card states, and the rate is required to be the
 quotient of the other two rather than read beside them.
 """
 found = re.search(r'(\d+) s over (\d+) utterances, ([\d.]+) s each', log)
 if found is None:
  raise SystemExit('%s carries no timing line, so the time figures of the '
                   'card have no source' % leaf)
 whole, count, each = (int(found.group(1)), int(found.group(2)),
                       float(found.group(3)))
 if abs(round(whole / float(count), 3) - each) > 5e-4:
  raise SystemExit('%s says %d s over %d utterances, which is %.3f s each, '
                   'and it says %.3f'
                   % (leaf, whole, count, whole / float(count), each))
 return whole, count, each


def residuals(log, leaf):
 """The two CTC residuals the scoring log carries, as the card writes them."""
 found = re.search(r'against torch ([\d.]+e-\d+) over (\d+) sequences, '
                   r'([\d.]+e-\d+) on repeated tokens', log)
 if found is None:
  raise SystemExit('%s carries no CTC graph line, so two of the three '
                   'residuals of the card have no source' % leaf)
 return found.group(1), int(found.group(2)), found.group(3)


def enumeration_residual():
 """The residual against exhaustive enumeration, by running the program.

 NO RECORD HOLDS THIS ONE. It is a property of the implementation and not of
 a reading, so the only account of it is the program that prints it, and this
 runs that program rather than taking the figure from the card. A run that
 fails is a refusal: a figure of the card would otherwise rest on a check
 that was skipped.
 """
 program = HERE.parent / 'ctc_graphs.py'
 done = subprocess.run([sys.executable, str(program), '--self-check'],
                       capture_output=True, text=True, timeout=600)
 if done.returncode != 0:
  raise SystemExit('%s --self-check exited %d, so the residual against '
                   'exhaustive enumeration has no source:\n%s'
                   % (program.name, done.returncode, done.stderr[-400:]))
 found = re.search(r'"worst":\s*([\d.eE+-]+)', done.stdout)
 if found is None:
  raise SystemExit('%s --self-check printed no enumeration residual'
                   % program.name)
 return '%.2e' % float(found.group(1))


def interval_level():
 """The level of every interval, read from the program that computed them.

 The card says 95 per cent. The number is a figure like any other: it is the
 default of `interval` in `evaluate_segments.py`, which is what the records
 were computed with, so a card that said 90 while the program used 0.95 would
 read as well as the right one. This takes it from the source of that
 function rather than from the card.
 """
 where = HERE.parent / 'evaluate_segments.py'
 found = re.search(r'def interval\(values, level=([\d.]+)\)',
                   where.read_text())
 if not found:
  raise SystemExit('evaluate_segments.py no longer declares a level on its '
                   'interval function, so the 95 per cent of the card has no '
                   'source')
 share = float(found.group(1)) * 100.0
 return format(share, '.0f') if share == int(share) else format(share, '.1f')


def properties_stated():
 """How many properties evaluate_segments.py --self-check reports.

 A count written in prose is a figure like any other and comes from the thing
 it counts, so this runs it and reads the number out of what it prints.
 """
 where = HERE.parent / 'evaluate_segments.py'
 shown = subprocess.run([sys.executable, str(where), '--self-check'],
                        capture_output=True, text=True)
 if shown.returncode != 0:
  raise SystemExit('evaluate_segments.py --self-check fails, and the card '
                   'states how many properties it reports:\n%s'
                   % shown.stderr[-300:])
 found = re.search(r'self-check ok: (\d+) cases', shown.stdout)
 if not found:
  raise SystemExit('evaluate_segments.py --self-check printed no case count, '
                   'so the number the card states has no source. It printed '
                   '%r' % shown.stdout[-200:])
 return int(found.group(1))


def product_digest():
 """The digest of the uncommitted scores file, and where it was read.

 The card gives a sixteen-character digest for the test partition. The test
 note records the whole sha256 of that file and its byte count, and the
 digest is its first sixteen characters, because the file carries no
 `seconds` field for the command to drop. When the file is where the record
 says, or where `X15_PRODUCTS` names, the sha256 and the byte count are
 recomputed from it; when it is not, the digest is still bound to the sha256
 the note records, and the run says which of the two happened.
 """
 note = (HERE / 'test-2026-12-04' / 'TEST-NOTE.md').read_text()
 found = re.search(r'([\d,]+) bytes with sha256\s+`([0-9a-f]{64})`', note)
 if not found:
  raise SystemExit('the test note no longer records the byte count and the '
                   'sha256 of the scores file, and the digest of the card is '
                   'read from them')
 size, whole = found.group(1), found.group(2)
 # WHERE THE RECORD SAYS THE FILE IS, which is a path under the repository in
 # its `evaluation_source`. A reader who keeps the products elsewhere names
 # the directory in X15_PRODUCTS.
 inside = os.environ.get('X15_PRODUCTS')
 record = json.loads(
  (HERE / 'test-2026-12-04' / 'segment_evaluation.json').read_text())
 leaf = record['evaluation_source'].replace('<repo>/', '')
 where = (Path(inside) / 'test-2026-12-04' / 'segment_scores.json' if inside
          else HERE.parent.parent.parent / leaf)
 if not where.exists():
  return whole, size, 'the sha256 the test note records'
 raw = where.read_bytes()
 import hashlib
 if format(len(raw), ',d') != size:
  raise SystemExit('the test note records %s bytes for the scores file and '
                   'the file here is %s bytes'
                   % (size, format(len(raw), ',d')))
 if hashlib.sha256(raw).hexdigest() != whole:
  raise SystemExit('the sha256 of the scores file here is not the one the '
                   'test note records')
 return whole, size, 'the scores file found at the recorded path'


def table_rows(record, with_mse):
 """One row per method, as the card has to carry it, cell for cell."""
 out = []
 for method, label in (('P0', 'P0, the goodness value as it comes'),
                       ('P1', 'P1, the ridge')):
  phone = record['methods'][method]['phone_level']
  word = record['methods'][method]['word_level']
  ends = phone['interval']['pearson']
  cells = [label, '%.4f' % phone['pearson'],
           '%.4f to %.4f' % (ends['low'], ends['high'])]
  if with_mse:
   cells.append('not on the label scale' if method == 'P0'
                else '%.4f' % phone['mean_squared_error'])
   cells.append('%.4f' % word['pearson'])
  else:
   cells.append('%.4f' % word['pearson'])
   mark = word['interval']['pearson']
   cells.append('%.4f to %.4f' % (mark['low'], mark['high']))
  out.append(cells)
 return out


def paired(record, level):
 """The paired difference of one level, with its interval and its sign."""
 one = record['paired'][level]
 if one['share_of_draws_at_or_below_zero'] != 0.0:
  raise SystemExit('%s: %g per cent of the draws are at or below zero, and '
                   'the card says none are'
                   % (level, one['share_of_draws_at_or_below_zero']))
 return ('%+.4f' % one['difference'],
         '[%+.4f, %+.4f]' % (one['low'], one['high']),
         format(one['draws_usable'], ',d'))


def claims(found):
 """Every figure the card has to state, in the words it states it in."""
 dev, test = found['development'], found['test']
 two = found['two_token']
 out = []
 for record, what in ((dev, 'development'), (test, 'test')):
  gain, span, draws = paired(record, 'phone_level')
  word_gain, word_span, _ = paired(record, 'word_level')
  if what == 'development':
   out += ['P1 gains %s at the phone level and %s at the word level'
           % (gain.lstrip('+'), word_gain.lstrip('+')),
           'the paired interval is %s at the phone level and %s at the word '
           'level, with no draw of %s at or below zero'
           % (span, word_span, draws),
           'The %d development utterances the scoring pass could score, of '
           'the %d' % (record['evaluation_utterances'], 500),
           'the %s training utterances the pass could score, of the %s the '
           'fit split holds' % (format(record['fit_utterances'], ',d'),
                                format(2000, ',d')),
           'Intervals are %s per cent over %s speaker resamples at seed %d'
           % (interval_level(), format(record['resamples'], ',d'),
              record['seed'])]
  else:
   out += ['P1 gains %s at the phone level, the paired interval is %s with no '
           'draw of %s at or below zero'
           % (gain.lstrip('+'), span, draws),
           'At the word level the gain is %s with a paired interval of %s'
           % (word_gain.lstrip('+'), word_span),
           'The official test partition, over the %s utterances of %s the '
           'pass could score'
           % (format(record['evaluation_utterances'], ',d'),
              format(2500, ',d'))]
 # THE DIRECTION OF THE DROP AND OF THE TWO MARGINAL INTERVALS, derived from
 # the records and required in the word the card uses for it. A card that
 # said higher, or that said the intervals of the test partition overlap,
 # would read as well as this one, so the word is part of the claim and the
 # self-check exchanges it.
 falls = {}
 for method in ('P0', 'P1'):
  falls[method] = (dev['methods'][method]['phone_level']['pearson']
                   - test['methods'][method]['phone_level']['pearson'])
 out.append('Both methods read %s than on the development partition, P0 by '
            '%.4f and P1 by %.4f'
            % ('lower' if min(falls.values()) > 0 else 'higher',
               falls['P0'], falls['P1']))
 for record, what in ((dev, 'development'), (test, 'test')):
  gap = (record['methods']['P1']['phone_level']['interval']['pearson']['low']
         - record['methods']['P0']['phone_level']['interval']['pearson']
         ['high'])
  if gap > 0:
   out.append('the marginal intervals leave a gap of %.4f' % gap)
  else:
   out.append('The marginal intervals overlap')
 fit = test['methods']['P1']['fit_set_out_of_fold']
 out += ['differ by %.4f at the phone level'
         % abs(fit['pearson'] - test['methods']['P1']['phone_level']['pearson']),
         'on the %s phones it was fitted on, P1 gives %.4f against %.4f here'
         % (format(fit['phones'], ',d'), fit['pearson'],
            test['methods']['P1']['phone_level']['pearson'])]
 classes = test['by_phone_class']
 out += ['reaches %+.4f on nasals and %+.4f on stops'
         % (classes['nasals']['P1_pearson'], classes['stops']['P1_pearson']),
         'the vowels, at %+.4f, are %s of the %s phones read'
         % (classes['vowels']['P1_pearson'],
            format(classes['vowels']['phones'], ',d'),
            format(test['phones'], ',d')),
         'row, %+.4f over %s phones of %s distinct types'
         % (classes['affricates']['P1_pearson'],
            format(classes['affricates']['phones'], ',d'), 'two')]
 share = (two['phones_mapping_to_two_tokens'] * 100.0
          / two['canonical_phones'])
 kinds = two['by_phone']
 out += ['%s of %s canonical phones, %.1f per cent'
         % (format(two['phones_mapping_to_two_tokens'], ',d'),
            format(two['canonical_phones'], ',d'), share),
         ', '.join('%s %s' % (name, format(kinds[name], ',d'))
                   for name in ('AY', 'EY', 'OW', 'AW'))
         + ' and OY %d' % kinds['OY'],
         '%s of %s labelled phones'
         % (format(test['phones_with_a_label_and_no_score'], ',d'),
            format(test['phones_with_a_label'], ',d'))]
 neutral = test['is_the_exclusion_neutral']
 scored = (test['phones_with_a_label']
           - test['phones_with_a_label_and_no_score'])
 out += ['mean label of %.4f against %.4f'
         % (neutral['excluded']['mean_label'], neutral['read']['mean_label']),
         'with %.2f per cent at the bottom label against %.2f per cent'
         % (neutral['excluded']['share_at_the_lowest_label'],
            neutral['read']['share_at_the_lowest_label']),
         '%.4f is a figure over the %.1f per cent that remain'
         % (test['methods']['P1']['phone_level']['pearson'],
            scored * 100.0 / test['phones_with_a_label']),
         '%d of the test partition and %d of the training partition, %d in '
         'a speaker of the fit split and %d in a speaker of the development '
         'split'
         % (test['utterances_the_evaluation_scoring_pass_skipped'],
            test['utterances_the_fit_scoring_pass_skipped'],
            test['skipped_in_a_speaker_of_the_fit'],
            dev['skipped_in_a_speaker_of_the_evaluation'])]
 # THE TWO WALL-CLOCK FIGURES, from the logs, which are their only source, and
 # the two residuals the scoring log prints beside them. The third residual of
 # the card, against exhaustive enumeration, is printed by
 # ctc_graphs.py --self-check and is in no record here: the card says which
 # program prints it and this program does not bind it.
 whole_dev = timing(found['logs']['development'], 'scores-train-split.log')
 whole_test = timing(found['logs']['test'], 'scores-test-partition.log')
 out.append('%s s over the training partition and %s s over the test '
            'partition'
            % (format(whole_dev[0], ',d'), format(whole_test[0], ',d')))
 torch_gap, sequences, repeat_gap = residuals(
  found['logs']['development'], 'scores-train-split.log')
 out.append('on repeated tokens %s, and against it over %d sequences %s'
            % (repeat_gap, sequences, torch_gap))
 out.append('against exhaustive enumeration %s' % found['enumeration'])
 # THE TWO FIGURES THE CARD STATES ABOUT ITS OWN PROGRAMS: how many
 # properties the evaluation states, read by running it, and the digest of
 # the uncommitted scores file, read from the sha256 the test note records
 # and recomputed from the file when it is here.
 out.append('states %d properties and checks each on planted data'
            % found['properties'])
 out.append('%s for the test partition' % found['digest'][0][:16])
 return out


HEADS = (['method', 'phone level', 'interval', 'mean squared error',
          'word level'],
         ['method', 'phone level', 'interval', 'word level', 'interval'])


# THE FIGURES THIS MODULE DOES NOT MEASURE AND THE CARD STILL STATES: the
# three correlations of the two papers it points at, each with its table
# named in the card. They are the only decimals of Results and Limits no
# record here derives, and they are listed so that a fourth one cannot be
# added without this program reporting it.
QUOTED = {'0.612': 'GOPT, phone level, their Table 1',
          '0.533': 'GOPT, word level, their Table 1',
          '0.739': 'HMamba, phone level, their Table 1'}


def loose(card, found):
 """Every decimal of Results and Limits no rule here derives.

 A rule for each claim catches a figure that moved inside a sentence this
 program reads. It does not catch a sentence ADDED to the card with a figure
 nobody derived, which is the easier mistake to make and reads as well as the
 rest. So every decimal below the Results heading has to be one a record
 gave, one of the three this module quotes from another paper, or a
 divergence.
 """
 at = card.find('## Results')
 if at < 0:
  return ['the card has no Results section, so its figures cannot be swept']
 known = set(QUOTED)
 for text in claims(found):
  known.update(re.findall(r'\d+\.\d+', text))
 for cells in (table_rows(found['development'], True)
               + table_rows(found['test'], False)):
  known.update(re.findall(r'\d+\.\d+', ' '.join(cells)))
 out = []
 for one in dict.fromkeys(re.findall(r'\d+\.\d+', card[at:])):
  if one not in known:
   out.append('%s is in Results or Limits and no rule of this program '
              'derives it' % one)
 return out


def check(card, found):
 """Everything the card gets wrong, as sentences a reader can act on."""
 # The emphasis of the card is not part of a figure: a claim may begin inside
 # a bold passage and end outside it, as the test partition sentence does.
 card = card.replace('*', '')
 bad = loose(card, found)
 for text in claims(found):
  seen = phrase(text).findall(card)
  if not seen:
   bad.append('the card does not say %r' % text)
  elif len(seen) > 1:
   bad.append('the card says %r %d times, so moving one would leave the '
              'other' % (text, len(seen)))
 held = rows_of(card)
 for head in HEADS:
  seen = [one for one in held if one == head]
  if len(seen) != 1:
   bad.append('the card has %d row(s) whose cells are %s, and a table read '
              'cell by cell needs exactly one of each header'
              % (len(seen), ', '.join(head)))
 for what, wanted in (('development',
                       table_rows(found['development'], True)),
                      ('test', table_rows(found['test'], False))):
  for cells in wanted:
   seen = [one for one in held if one == cells]
   if len(seen) != 1:
    bad.append('the %s table has %d row(s) reading %s, and the record gives '
               'exactly one' % (what, len(seen), ' | '.join(cells)))
 # A TIME FIGURE CARRIES ITS CONDITION. The two wall-clock figures of the
 # scoring passes are the only durations here, and each one has to say in its
 # own passage that it is not a cost measurement.
 for found_at in re.finditer(r'[\d,]+ s\b', card):
  passage = card[max(0, found_at.start() - 400):found_at.end() + 400]
  if not re.search(r'not\s+a\s+cost\s+measurement', passage):
   bad.append('the card states %r and the passage around it does not say it '
              'is not a cost measurement' % found_at.group(0))
 return bad


# THE WORDS A FIGURE WOULD STILL READ WELL WITHOUT: the level it is read at,
# the partition it is read on, the direction it moved in and the level of the
# interval. Each one sits inside the sentence its rule requires, and the
# self-check exchanges it there and requires the refusal.
SWAPS = (('at the phone level', 'at the word level'),
         ('At the word level', 'At the phone level'),
         ('test partition', 'development partition'),
         ('development partition', 'test partition'),
         ('read lower', 'read higher'),
         ('leave a gap', 'overlap by'),
         ('intervals overlap', 'intervals leave a gap'),
         ('95 per cent', '90 per cent'),
         ('training partition', 'test partition'),
         ('fit split', 'development split'))


def plants(card, found):
 """Each derived figure moved where its rule reads it."""
 card = card.replace('*', '')

 def move(text):
  digits = re.findall(r'\d', text)
  if not digits:
   return None
  return text.replace(digits[-1], str((int(digits[-1]) + 1) % 10), 1)

 out = []
 for text in claims(found):
  at = phrase(text).search(card)
  if at is None:
   out.append(('the claim %r is not in the card to plant in' % text, None))
   continue
  swapped = [text.replace(was, now, 1) for was, now in SWAPS if was in text]
  for altered in [move(text), text + '1'] + swapped:
   if altered is None:
    continue
   out.append(('%r moved to %r' % (text, altered),
               card[:at.start()] + altered + card[at.end():]))
 for cells in (table_rows(found['development'], True)
               + table_rows(found['test'], False)):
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
 head = '| ' + ' | '.join(HEADS[1]) + ' |'
 swapped = '| ' + ' | '.join([HEADS[1][0], HEADS[1][3], HEADS[1][2],
                              HEADS[1][1], HEADS[1][4]]) + ' |'
 out.append(('the header of the test table reordered',
             card.replace(head, swapped, 1) if head in card else None))
 # AND THE CONDITION ON A TIME FIGURE, taken away.
 out.append(('the time figures lose their condition',
             card.replace('not a cost\nmeasurement', 'the cost of the pass')
             if 'not a cost\nmeasurement' in card else
             card.replace('not a cost measurement', 'the cost of the pass')
             if 'not a cost measurement' in card else None))
 return out


def main(argv):
 found = read()
 card = CARD.read_text()
 if '--self-check' in argv:
  if check(card, found):
   raise SystemExit('the card itself is refused, so no plant means anything')
  missed = [what for what, altered in plants(card, found)
            if altered is None or not check(altered, found)]
  if missed:
   raise SystemExit('%d plant(s) passed: %s'
                    % (len(missed), '; '.join(missed[:4])))
  print('self-check ok: %d plant(s) in a copy of the card, each refused, '
        'including the level, the partition and the direction of every '
        'claim that names one' % len(plants(card, found)))
  return 0
 if '--derived' in argv:
  # THE LIST OF WHAT THIS PROGRAM ACCOUNTS FOR, one line per claim, the text
  # and then its place, so a figure inside a claim is accounted for by the
  # rule that required it rather than by a paragraph of prose.
  for text in claims(found):
   print('%s\tderived by %s' % (text, Path(__file__).name))
  for cells in (table_rows(found['development'], True)
                + table_rows(found['test'], False)):
   print('%s\ta row of a result table' % ', '.join(cells))
  return 0
 bad = check(card, found)
 for one in bad:
  print('  %s' % one)
 print('%d divergence(s) over %d claim(s) and %d table row(s) of two '
       'readings, with every decimal of Results and Limits swept and the '
       'digest of the scores file read from %s'
       % (len(bad), len(claims(found)),
          len(table_rows(found['development'], True))
          + len(table_rows(found['test'], False)), found['digest'][2]))
 return 1 if bad else 0


if __name__ == '__main__':
 sys.exit(main(sys.argv[1:]))
