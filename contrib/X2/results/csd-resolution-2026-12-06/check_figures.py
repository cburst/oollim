#!/usr/bin/env python3
"""Every figure of NOTE.md, derived from csd_resolution.json.

A note about resolution is the last place a figure should be typed by hand, so
each one here is computed from the record and required to appear in the prose.
The sweep runs the other way too: a four decimal figure in the note that no
field of the record produces is reported, because a number with no source is
the thing this module keeps finding.
"""
import io
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(HERE, 'csd_resolution.json')))
note = io.open(os.path.join(HERE, 'NOTE.md'), encoding='utf-8').read()
bad = []
DERIVED = set()
# The numbers this note writes as words.
WORDS = {8: 'eight', 13: 'thirteen', 18: 'eighteen',
         20: 'twenty'}


def says(text, what):
 DERIVED.add(text.strip())
 if text not in note:
  bad.append('the note does not state %r, which is %s' % (text, what))


def thousands(value):
 return '{:,}'.format(value)


# The B of this reading and the B of the amendment, both named.
says(thousands(d['resamples']), 'the resamples of this reading')
says(thousands(2000), 'the resamples the amendment figures were read at')

# The step of the statistic at both B, and the gap it is compared against.
says('%.6f' % d['step_of_the_statistic'], 'the step at this B')
says('%.6f' % d['the_step_at_2000'], 'the step at the amendment B')
says('%.8f' % d['smallest_gap_between_thresholds'],
     'the smallest gap between consecutive Holm thresholds')

# THE PROPERTY THE NOTE EXISTS FOR, as a derived comparison and not as prose.
worth_old = d['steps_the_smallest_gap_is_worth']['2000']
worth_new = d['steps_the_smallest_gap_is_worth'][str(d['resamples'])]
says('%.2f' % worth_old, 'how many steps that gap was worth at the amendment B')
says('%.2f' % worth_new, 'how many steps it is worth now')
if worth_old >= 1.0:
 bad.append('the record says the smallest gap was worth %.2f steps at B = '
            '2,000, which is at least one, and the whole claim of this note is '
            'that it was less than one' % worth_old)
if worth_new <= 1.0:
 bad.append('the record says the gap is worth %.2f steps at B = %d, which is '
            'not more than one, so this reading does not resolve either and '
            'the note must not say it does' % (worth_new, d['resamples']))

# THE ATTAINABLE VALUES BETWEEN CONSECUTIVE THRESHOLDS, which replaced a
# claim that there are none. The count is the figure and the value is the
# counterexample, so both have to be in the note and both have to be bound to
# their words: a bare '1' would pass on any digit in the file.
gaps = d['attainable_values_between_consecutive_thresholds']
first = d['the_one_attainable_value_in_the_first_gap_at_2000']
at_2000 = sorted(set(gaps['2000']))
for value in at_2000:
 DERIVED.add(str(value))
 pattern = (r'\b%d\b[^.]{0,80}?attainable value|attainable value[^.]{0,80}?'
            r'\b%d\b' % (value, value))
 if not re.search(pattern, note, re.I | re.S):
  bad.append('each gap between consecutive Holm thresholds holds %d '
             'attainable value at B = 2,000 and the note does not state that '
             'count beside the words' % value)
if len(at_2000) != 1:
 bad.append('the first three gaps hold %r attainable values at B = 2,000 and '
            'this note is written as though every gap held the same count, so '
            'the sentence has to be rewritten rather than the figure changed'
            % (gaps['2000'],))
for value in first:
 DERIVED.add('%.6f' % value)
 if '%.6f' % value not in note:
  bad.append('the attainable value in the first gap at B = 2,000 is %.6f, '
             'which is the counterexample to the claim this note withdrew, '
             'and the note does not state it' % value)
if not first:
 bad.append('no attainable value lies in the first gap at B = 2,000, so the '
            'withdrawn claim was right and this note is wrong the other way')
at_high = gaps[str(d['resamples'])]
for value in at_high:
 DERIVED.add(str(value))
holds = [one for one in re.split(r'(?<=[.])\s+', note)
         if re.search(r'gaps hold', one)]
if not holds:
 bad.append('no sentence of the note says what the three gaps hold, so the '
            'counts %s rest on nothing' % (at_high,))
else:
 wanted = ', '.join(str(one) for one in at_high)
 if wanted not in ' '.join(holds[0].split()):
  bad.append('the record gives the gaps at B = %s as %s and the sentence that '
             'claims them reads %r' % (thousands(d['resamples']), wanted,
                                       ' '.join(holds[0].split())[:90]))

# The counts of rejections, both of them, and that they differ.
# THE TWO COUNTS, each next to its own words. A bare '3' or '4' is inside
# half the figures of this note, so the digit alone required nothing.
for value, near, what in (
  (d['rejections_amendment_13_reports'], r'amendment 13 reports',
   'how many rejections the amendment reports'),
  (d['rejections_now'], r'this reading gives',
   'how many this reading gives')):
 DERIVED.add(str(value))
 pattern = (r'%s[^.]{0,40}?\b%d\b|\b%d\b[^.]{0,40}?%s'
            % (near, value, value, near))
 if not re.search(pattern, note, re.I | re.S):
  bad.append('the note does not state %d next to %r, which is %s, and the '
             'digit alone appears in half the figures here'
             % (value, near, what))
if d['rejections_now'] == d['rejections_amendment_13_reports']:
 bad.append('the two counts are both %d, so there is nothing for this note to '
            'report' % d['rejections_now'])

# EVERY CELL READ OUT OF ITS OWN TABLE ROW, not looked for in the whole note.
# Asking whether a string appears cannot catch a wrong value among several
# right ones: the first two Holm thresholds appear in more than one row, so
# corrupting one row left the string present elsewhere and passed. A short
# integer is worse, since '62' is inside '62,783'. The row is the claim.
# KEYED BY CONSTRUCT AND CELL, because one cell stops two families. Keyed by
# the cell name alone, the row of A5w5-S2-historical_grid_damae on fluency
# overwrote its row on prosody and the checker reported four divergences
# against a note that was right. The pair is the identity.
# EIGHT COLUMNS NOW. The table grew a column when the deviation was split
# into the one measured at the threshold, which is the test, and the one
# measured at the observed p, which is what a first version published as if it
# were the distance to the threshold. The count of columns is written out
# rather than left as a run of groups, so a column added or dropped refuses
# instead of silently shifting which text is read as which figure.
ROW = re.compile(r'^\|\s*(accuracy|fluency|prosody)\s*\|\s*`([^`]+)`\s*\|'
                 r'([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|([^|]*)\|'
                 r'\s*$', re.M)
COLUMNS_AFTER_THE_CELL = 6
rows = {}
for match in ROW.finditer(note):
 key = (match.group(1).strip(), match.group(2).strip())
 if key in rows:
  bad.append('the note tabulates %s of %s twice, so one of the two rows is '
             'for a cell that is not named' % key[::-1])
 rows[key] = [part.strip() for part in match.groups()[2:]]
for construct in sorted(d['by_construct']):
 block = d['by_construct'][construct]
 if block['tests'] != 13:
  bad.append('the %s family holds %d tests and amendment 13 fixes 13, so the '
             'adjustment is over the wrong count' % (construct,
                                                     block['tests']))
 for entry in block['steps']:
  cell = entry['cell']
  if (construct, cell) not in rows:
   bad.append('the note has no table row for %r, which the %s step down '
              'reaches' % (cell, construct))
   if not entry['rejects']:
    break
   continue
  columns = rows[(construct, cell)]
  if len(columns) != COLUMNS_AFTER_THE_CELL:
   bad.append('the row for %s of %s holds %d columns after the cell name and '
              'this checker reads %d, so a column was added or dropped and '
              'the figures below would be read from the wrong ones'
              % (cell, construct, len(columns), COLUMNS_AFTER_THE_CELL))
   continue
  (p_text, count_text, threshold_text, verdict_text,
   deviation_text, at_the_p_text) = columns
  wanted = [('%.6f' % entry['p'], p_text, 'the p'),
            (str(entry['count_behind_the_p']), count_text,
             'the far side count'),
            ('%.8f' % entry['threshold'], threshold_text, 'the threshold')]
  deviations = entry['deviations_from_its_threshold']
  if deviations is not None:
   wanted.append(('%+.2f' % deviations, deviation_text,
                  'the deviations from a count at its threshold'))
  at_the_p = entry['deviations_if_measured_at_the_p_instead']
  if at_the_p is not None:
   wanted.append(('%+.2f' % at_the_p, at_the_p_text,
                  'the deviations measured at the observed p instead'))
  for value, column, what in wanted:
   DERIVED.add(value)
   if value not in column:
    bad.append('the %s row of %s gives %r for %s and the record gives %s'
               % (construct, cell, column, what, value))
  rejects = 'reject' in verdict_text.lower()
  if rejects != entry['rejects']:
   bad.append('the %s row of %s reads %r and the record says it %s'
              % (construct, cell, verdict_text,
                 'rejects' if entry['rejects'] else 'does not reject'))
  if not entry['rejects']:
   break
 # The cell the step down stops at has to be named.
 if block['stopped_at'] and block['stopped_at'] not in note:
  bad.append('the note does not name %r, where the %s step down stops'
             % (block['stopped_at'], construct))

# THE RECORD HAS TO BE INTERNALLY TRUE, not merely quoted correctly.
for construct, block in d['by_construct'].items():
 rejecting = [e for e in block['steps'] if e['rejects']]
 if len(rejecting) != block['how_many_reject']:
  bad.append('%s counts %d rejections and its own steps hold %d'
             % (construct, block['how_many_reject'], len(rejecting)))
 positions = [e['position'] for e in rejecting]
 if positions and positions != list(range(1, len(positions) + 1)):
  bad.append('%s rejects at positions %r, and Holm rejects a prefix of the '
             'ordered p values or nothing' % (construct, positions))
 for entry in block['steps']:
  count = entry['count_behind_the_p']
  if count is not None:
   rebuilt = 2.0 * (count + 1) / (d['resamples'] + 1)
   if abs(rebuilt - entry['p']) > 1e-9:
    bad.append('%s of %s says a far side count of %d, which gives a p of '
               '%.8f and not the %.8f recorded'
               % (entry['cell'], construct, count, rebuilt, entry['p']))

# The B that would resolve each rejecting cell, and that it is larger.
# EACH ONE BOUND TO ITS OWN CELL OR ITS OWN WORDS, not looked for in the whole
# note. Presence passed a plant that put the largest cell's B on the wrong
# line: the figure was still somewhere in the file, so says() was satisfied
# while the note had it against the wrong cell.
for cell, size in sorted(d['resamples_that_would_resolve'].items()):
 DERIVED.add(thousands(size))
 near = (r'B = %s\*{0,2}\s*(?:for)?\s*`?%s|`%s`[^.]{0,120}?B = %s'
         % (re.escape(thousands(size)), re.escape(cell),
            re.escape(cell), re.escape(thousands(size))))
 if not re.search(near, note, re.S):
  bad.append('the note does not put B = %s beside `%s`, which is the least '
             'number of resamples that would resolve that cell'
             % (thousands(size), cell))
 for other in re.finditer(r'B = ([\d,]+)\*{0,2}\s*(?:for)?\s*`%s`'
                          % re.escape(cell), note):
  if other.group(1) != thousands(size):
   bad.append('the note puts B = %s beside `%s` and the record gives %s'
              % (other.group(1), cell, thousands(size)))
 if size <= d['resamples']:
  bad.append('%s is said to need %d resamples to resolve and this reading '
             'already used %d' % (cell, size, d['resamples']))
largest = d['the_largest_B_any_rejecting_cell_needs']
if largest:
 DERIVED.add(thousands(largest))
 for phrase in (r'the largest of them', r'the closest cell would need'):
  found = re.findall(r'([\d,]+)[^.]{0,60}?%s|%s[^.]{0,60}?([\d,]+)'
                     % (phrase, phrase), note, re.S)
  if not found:
   bad.append('no sentence of this note carries a figure beside %r, which is '
              'where the largest B any rejecting cell needs belongs' % phrase)
  for pair in found:
   said = [one for one in pair if one]
   if said and said[0] != thousands(largest):
    bad.append('a sentence puts %s beside %r and the largest B any rejecting '
               'cell needs is %s' % (said[0], phrase, thousands(largest)))

# THE FOUR PREDICTIONS, each one the record's own text and not a paraphrase.
# The protocol requires a failed prediction to be reported as failed beside
# what happened, so the outcome word is required on the same line as the
# prediction, and the count of failures is required in the heading. Presence of
# the prediction somewhere in the note is not enough: a note could carry the
# right sentence and the wrong outcome.
failed = 0
for entry in d['predictions']:
 held = entry['held'] in (True, 'True')
 failed += 0 if held else 1
 word = 'HELD' if held else 'FAILED'
 line = '- %s: **%s**' % (word, entry['prediction'])
 if line not in note:
  bad.append('the note does not report %s as %s on one line, which is what '
             'the protocol asks for: %r'
             % (entry['prediction'][:40], word, line[:90]))
 if entry['what_happened'] not in note:
  bad.append('the note does not carry what happened to %s: %r'
             % (entry['prediction'][:40], entry['what_happened'][:90]))
 for one in re.findall(r'\d+\.\d{4,8}',
                       entry['prediction'] + ' ' + entry['what_happened']):
  DERIVED.add(one)
if d['predictions_that_failed'] and not failed:
 bad.append('the record lists %d failed prediction(s) and the outcome field '
            'of every one says it held'
            % len(d['predictions_that_failed']))
says('%d of them failed' % failed, 'how many predictions failed')
if failed != len(d['predictions_that_failed']):
 bad.append('%d prediction(s) have an outcome of failed and the record names '
            '%d in predictions_that_failed'
            % (failed, len(d['predictions_that_failed'])))

# The counts against the primary reading, which is the one the protocol fixed.
counts = d['counts_against_the_primary']
says('%d HOLDS, %d ENTERS and %d LEAVES'
     % (counts['HOLDS'], counts['ENTERS'], counts['LEAVES']),
     'the three outcomes against the primary reading')
both = [one for one in d['against_the_primary']
        if one.get('count_at_2000') is not None
        and one.get('count_now') is not None]
says('all %d cells that have a count on both' % len(both),
     'the cells with a far side count at both B')
if d['every_count_grew'] and len(both) != sum(
  1 for one in both if one['count_now'] > one['count_at_2000']):
 bad.append('the record says every count grew and %d of the %d cells with a '
            'count on both sides did not'
            % (len(both) - sum(1 for one in both
                               if one['count_now'] > one['count_at_2000']),
               len(both)))

# HOW MANY PROPERTIES THE PRODUCER STATES, counted from the producer and not
# from the prose. The note said eight and the program's own self-check states
# eighteen, which is the kind of count that drifts every time a property is
# added.
import subprocess
run = subprocess.run([sys.executable, os.path.join(HERE, 'csd_resolution.py'),
                      '--self-check'], capture_output=True, text=True)
said = re.search(r'self-check ok: (\d+) properties', run.stdout or '')
if not said:
 bad.append('csd_resolution.py --self-check did not report a count of '
            'properties, so the count this note states rests on nothing')
else:
 says(WORDS.get(int(said.group(1)), said.group(1)) + ' properties',
      'how many properties the producer states')

# AND THE SWEEP THE OTHER WAY. A figure in the note that the record does not
# produce is a figure with no source, which is what this module keeps finding.
SOURCELESS = re.compile(r'(?<!doi:)(?<![\w./])\d+\.\d{4,8}(?![\d/])')
for match in SOURCELESS.finditer(note):
 text = match.group(0)
 if text in DERIVED:
  continue
 shorter = [form for form in DERIVED if form.startswith(text[:6])]
 if not shorter:
  bad.append('the note states %s and no field of csd_resolution.json '
             'produces it' % text)

probe = list(bad)
hidden = note.replace('%.6f' % d['step_of_the_statistic'], 'the step')
if 'the step' not in hidden:
 bad.append('the probe could not remove the step from the note, so a clean '
            'run of this checker means nothing')

print('divergences: %d, over %d derived figures'
      % (len(bad), len(DERIVED)))
for item in bad:
 print(' -', item)

# THE SELF-CHECK: each figure of the note moved by one digit, with the refusal
# required. A COPY OF THE MODULE is planted and the copy's own program is run,
# because this program reads the record beside it and the card two levels up,
# so a copy of this directory alone would die rather than refuse. Every
# occurrence of the figure is moved and not the first: a second copy of the
# right value elsewhere in the note would satisfy the rule, and a plant that
# passes for that reason measures nothing.
if '--self-check' in sys.argv:
 import shutil, subprocess, tempfile
 module = os.path.dirname(os.path.dirname(HERE))
 refused, blind, unmovable = 0, [], []
 room = tempfile.mkdtemp()
 try:
  shutil.copytree(module, os.path.join(room, 'X2'),
                  ignore=shutil.ignore_patterns('__pycache__'))
  mine = os.path.join(room, 'X2', 'results', os.path.basename(HERE))
  target = os.path.join(mine, 'NOTE.md')
  program = os.path.join(mine, 'check_figures.py')
  for value in sorted(DERIVED):
   digits = [i for i, c in enumerate(value) if c.isdigit()]
   if digits:
    last = digits[-1]
    wrong = (value[:last] + ('1' if value[last] != '1' else '2')
             + value[last + 1:])
   else:
    swap = [word for word in WORDS.values() if word in value]
    if not swap:
     unmovable.append(value)
     continue
    other = [word for word in WORDS.values() if word != swap[0]][0]
    wrong = value.replace(swap[0], other)
   planted = re.sub(r'(?<![\d.])%s(?![\d])' % re.escape(value), wrong, note)
   if planted == note:
    unmovable.append(value)
    continue
   io.open(target, 'w', encoding='utf-8').write(planted)
   ran = subprocess.run([sys.executable, program], capture_output=True,
                        text=True)
   if ran.returncode:
    refused += 1
   else:
    blind.append((value, wrong))
  io.open(target, 'w', encoding='utf-8').write(note)
  ran = subprocess.run([sys.executable, program], capture_output=True,
                       text=True)
  clean = ran.returncode == 0
 finally:
  shutil.rmtree(room, ignore_errors=True)
 for value, wrong in blind:
  print('  PASSED: %s moved to %s and nothing refused' % (value, wrong))
 for value in unmovable:
  print('  note: %r could not be planted, because moving its last digit does '
        'not change the note' % value)
 if not clean:
  print('self-check FAILED: the unplanted copy of the note refuses, so no '
        'plant above measures anything')
  sys.exit(1)
 if blind:
  print('self-check FAILED: %d of %d plant(s) passed'
        % (len(blind), refused + len(blind)))
  sys.exit(1)
 print('self-check ok: %d figure(s) of the note moved by one digit, or by '
       'one word where it is spelled, and refused; %d that neither moves'
       % (refused, len(unmovable)))

sys.exit(1 if bad else 0)
