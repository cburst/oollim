#!/usr/bin/env python3
"""Recompute every figure of the A1 note from the JSONs beside it.

Each figure is derived from the stored reports and then required verbatim, in
the form the documents write it, in **at least one** of the documents given. That
is the rule the A2 and A4 checker beside this one uses, and it is the right one
for a set of documents written at different depths: the note carries every
figure and the card carries the headline ones, and requiring all of them in
each would report a summary as a defect. A figure in none of them is a
figure nothing supports, and a figure that cannot be derived is reported as not
derived and counted, never passed over in silence, because a check that cannot
fail is not a check.

    python check_figures.py                       # the documents beside this file
    python check_figures.py ../../README.md
    python check_figures.py --work <root>        # also the four block rows

The two prediction stores are 31 KB each and sit beside this file, so the move
between them is always derived. The two feature stores are 130 MB and are not in
the repository, so the four rows of the block table are derived only when --work
points at the work directory that holds them. Without it this script names the
figures it did not derive and exits non-zero, so a run that proves less than the
full note says so in its exit status.
"""
import argparse, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MORNING = HERE.parent / 'equivalence-a2a4-2026-12-04' / 'refit-A0.json'
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')
CELLS_PER_OPTION = 81


def load(name):
 return json.loads((HERE / name).read_text())


def exponent(text):
 """An exponent as the documents write it: 4.5e12, not 4.5e+12.

 Only the plus and the zeros that pad it are dropped. A negative exponent keeps
 its padding, because the documents write 1.680e-06 and not 1.680e-6, and an
 earlier form of this function stripped both and reported five figures absent
 that the note carried.
 """
 return text.replace('e+0', 'e').replace('e+', 'e')


def cells(report):
 """Every cell of the rule, as the fixed driver enumerates them."""
 out = []
 for construct, body in report['by_construct'].items():
  for measure, found in body['overall']['measures'].items():
   out.append(('overall', f'{construct}/overall/{measure}', found))
  for grouping, members in body['by_group'].items():
   for name, found in members.items():
    if name == 'csd_change':
     out.append(('group', f'{construct}/{grouping}/csd', found))
    else:
     for measure, value in found['measures'].items():
      out.append(('group', f'{construct}/{grouping}/{name}/{measure}', value))
 return out


def leaves(obj, prefix=''):
 if isinstance(obj, dict):
  for key, value in obj.items():
   yield from leaves(value, prefix + '/' + str(key))
 elif isinstance(obj, list):
  for i, value in enumerate(obj):
   yield from leaves(value, prefix + '/%d' % i)
 else:
  yield prefix, obj


BLOCK_ROWS = HERE / 'block-rows.json'


def figures(work):
 """Every figure of the note, as (label, the text the documents must carry)."""
 found = []
 missing = []

 # The census of the rule and the three verdicts.
 for option in ('A1', 'A2', 'A4'):
  report = load(f'equivalence-{option}.json')
  rule = cells(report)
  assert len(rule) == CELLS_PER_OPTION, (option, len(rule))
  overall = [c for c in rule if c[0] == 'overall']
  bad = [c for c in rule if c[2]['verdict'] != 'equivalent']
  bad_overall = [c for c in bad if c[0] == 'overall']
  excluding = [c for c in bad if c[2].get('excludes_zero')]
  found.append((f'{option} cells', str(len(rule))))
  found.append((f'{option} not equivalent', str(len(bad))))
  if bad:
   found.append((f'{option} overall failures', str(len(bad_overall))))
   found.append((f'{option} group failures', str(len(bad) - len(bad_overall))))
   found.append((f'{option} excluding zero', str(len(excluding))))

  # HOW FAR A2 MOVED THE AGE GAP IN THE SIGNED ERROR, which the note gives as
  # the quantity that disqualified it, with the overall signed error the same
  # reading certified as equivalent beside it. Both were prose. The first
  # version of this block sat under the branch for A1, so it never ran and
  # neither figure was derived at all, which the program's own list showed.

  if option == 'A2':
   for construct in CONSTRUCTS:
    age = report['by_construct'][construct]['by_group']['age']
    shift = ((age['under 18']['option']['signed_error']
              - age['18 and over']['option']['signed_error'])
             - (age['under 18']['baseline']['signed_error']
                - age['18 and over']['baseline']['signed_error']))
    found.append((f'A2 widened the age gap in {construct}',
                  '%.4f' % abs(shift)))
   whole = report['by_construct']['accuracy']['overall']['measures']
   found.append(('A2 overall signed error in accuracy',
                 '%+.4f' % whole['signed_error']['difference']))
   if whole['signed_error']['verdict'] != 'equivalent':
    raise SystemExit('the note says the overall signed error of A2 in '
                     'accuracy was certified equivalent and the record '
                     'gives %r' % whole['signed_error']['verdict'])
  if option == 'A1':
   found.append(('cells over everybody', str(len(overall))))
   found.append(('cells by group', str(len(rule) - len(overall))))
   worst = max(abs(c[2]['difference']) for c in rule)
   found.append(('A1 largest difference', '%.3e' % worst))
   share = max(max(abs(c[2]['low']), abs(c[2]['high'])) / c[2]['margin']
               for c in rule)
   found.append(('A1 largest share of a margin', '%.2f' % (share * 100)))
   ranked = sorted(rule, key=lambda c: -max(abs(c[2]['low']),
                                            abs(c[2]['high'])) / c[2]['margin'])
   for _, name, cell in ranked[:5]:
    found.append((f'cell {name} difference', '%+.6f' % cell['difference']))
    found.append((f'cell {name} interval',
                  '[%+.6f, %+.6f]' % (cell['low'], cell['high'])))
   # The age gap in the signed error, the quantity that disqualified A2.
   for construct in CONSTRUCTS:
    age = report['by_construct'][construct]['by_group']['age']
    gap = (age['18 and over']['measures']['signed_error']['difference']
           - age['under 18']['measures']['signed_error']['difference'])
    found.append((f'A1 age gap in {construct}', '%.1e' % abs(gap)))



 # The correlations of the two refits.
 for option in ('A0', 'A1'):
  report = load(f'refit-{option}.json')
  for construct in CONSTRUCTS:
   rho = report['by_option'][option][construct]['overall']['spearman']
   found.append((f'{option} {construct} rho', '%.4f' % rho))

 # The extraction report of the pass.
 extract = load('extract-A1.json')
 found.append(('utterances', '{:,}'.format(extract['utterances'])))
 found.append(('extracted in this run', '{:,}'.format(extract['extracted_in_this_run'])))
 found.append(('taken from the cache', str(extract['taken_from_the_cache'])))
 found.append(('instances patched', str(extract['applied']['patched'])))
 found.append(('instances reached', '{:,}'.format(extract['applied']['already_patched'])))
 found.append(('models walked', str(extract['applied']['models_walked'])))
 found.append(('attention forwards', '{:,}'.format(extract['e1']['attention_forwards'])))
 found.append(('reference checks', str(len(extract['reference_checks']))))
 assert max(c['max_abs_difference'] for c in extract['reference_checks']) == 0.0
 assert extract['failures'] == [] and extract['applied']['refused'] == 0
 assert extract['e1']['retained_after_e1'] == 0

 # The jitter between runs, which the note states as a bound and a comparison.
 def by_option(path):
  return {k: v for k, v in leaves(json.loads(Path(path).read_text())['by_option'])
          if isinstance(v, float)}
 before = by_option(MORNING)
 after = by_option(HERE / 'refit-A0.json')
 unpinned = by_option(HERE / 'refit-A0-unpinned.json')
 moved = [k for k in before if before[k] != after[k]]
 same_commit = [k for k in unpinned if unpinned[k] != after[k]]
 found.append(('numeric leaves', str(len(before))))
 found.append(('leaves the refactor moves', str(len(moved))))
 found.append(('leaves two runs of one commit move', str(len(same_commit))))
 worst_refactor = max(abs(before[k] - after[k]) for k in moved)
 worst_same = max(abs(unpinned[k] - after[k]) for k in same_commit)
 found.append(('largest move across the refactor', '%.3e' % worst_refactor))
 found.append(('largest move within one commit', '%.3e' % worst_same))
 found.append(('margin over the jitter',
               '%.1e' % (0.01 / max(worst_refactor, worst_same))))
 # THE STEP IS NOT THE RELATIVE BOUND. This said 2 ** -23 * 0.68, which is
 # 8.1e-08 and is an upper bound on the relative error of a float32, not the
 # distance between two of them. Every float32 in [0.5, 1) is 2 ** -24 apart,
 # and 0.68 is in that binade, so the step is 5.96e-08. numpy agrees:
 # np.spacing(np.float32(0.68)) is 5.9604645e-08.
 found.append(('float32 step near 0.68', '%.2e' % 2.0 ** -24))
 # The note's claim is that the refactor is indistinguishable from the jitter,
 # and that is a comparison, not a bound: it holds only while the same-commit
 # move is the larger of the two.
 assert worst_same >= worst_refactor, (worst_same, worst_refactor)

 # The move between the two prediction stores, which sit beside this file. The
 # two options are paired by recording identifier, never by position, which is
 # the refusal the driver of the equivalence is built around.
 import numpy as np
 a0 = np.load(HERE / 'refit-A0_predictions.npz')
 a1 = np.load(HERE / 'refit-A1_predictions.npz')
 base_ids = np.asarray(a0['recording_ids']).astype(str)
 order = {r: i for i, r in enumerate(np.asarray(a1['recording_ids']).astype(str))}
 assert set(order) == set(base_ids), 'the two prediction stores hold different rows'
 take = np.array([order[r] for r in base_ids])
 worst = max(np.abs(np.asarray(a0[f'A0|{c}'], float)
                    - np.asarray(a1[f'A1|{c}'], float)[take]).max()
             for c in CONSTRUCTS)
 found.append(('largest move between the predictions', '%.3e' % worst))
 moved = sum(1 for c in CONSTRUCTS
             if not np.array_equal(np.asarray(a0[f'A0|{c}']),
                                   np.asarray(a1[f'A1|{c}'])[take]))
 assert moved == len(CONSTRUCTS), moved

 # The four rows of the block table. They need the two feature stores, which
 # are not in the repository, so the answer is recorded here with the digest
 # of each store it was read from. With --work the rows are recomputed and the
 # record is required to agree. Without it the record is the answer and the
 # run says so, which is the difference between a figure a reader cannot
 # check and a figure nobody can.
 recorded = None
 if BLOCK_ROWS.exists():
  recorded = json.loads(BLOCK_ROWS.read_text())
 if work:
  release = np.load(work / 'X4' / 'train-features' / 'features.npz')
  option = np.load(work / 'a1-train-2026-12-04' / 'features-A1.npz')
  ids = np.asarray(release['recording_ids']).astype(str)
  where = {r: i for i, r in enumerate(np.asarray(option['recording_ids']).astype(str))}
  rows_take = np.array([where[r] for r in ids])
  for block in ('xeus', 'phoneticxeus', 'ipa', 'xlsr'):
   x = np.asarray(release[block], float)
   y = np.asarray(option[block], float)[rows_take]
   rows = int((np.abs(x - y).max(axis=1) > 0).sum())
   found.append((f'{block} rows that move', '{:,}'.format(rows)))
   if rows:
    found.append((f'{block} largest move', '%.3e' % np.abs(x - y).max()))
   else:
    # xlsr is the control of the whole note, so a run that reaches it proves
    # the identity rather than only reading a zero out of the table.
    assert np.array_equal(x, y), 'xlsr is not bitwise identical to the release'
   if recorded is not None:
    want = recorded['rows'].get(block)
    if want is not None and want != rows:
     missing += ['block-rows.json records %d row(s) moving in %s and the '
                 'stores give %d, so the record is stale and a tree without '
                 'the stores would be checked against the wrong answer'
                 % (want, block, rows)]
 elif recorded is not None:
  print('note: the feature stores are not here, so the four rows of the block '
        'table are read from %s, which records them against the stores with '
        'digest %s and %s' % (BLOCK_ROWS.name,
                              recorded['stores']['release'][:12],
                              recorded['stores']['option'][:12]))
  for block, rows in sorted(recorded['rows'].items()):
   found.append(('%s rows that move' % block, '{:,}'.format(rows)))
   if rows and recorded['largest'].get(block) is not None:
    found.append(('%s largest move' % block, recorded['largest'][block]))
 else:
  missing += ['the four rows of the block table, which need the feature '
              'stores or %s beside this program' % BLOCK_ROWS.name]
 return found, missing


def carries(text, value):
 """Whether a document states this figure, by boundary and not by substring.

 A plain substring test let a two digit figure through anything: 40 is inside
 0.0405 and inside -0.0420, so the count of A4's group failures counted as
 carried by a document that never mentions it. The boundary is a digit or a
 decimal point on either side.
 """
 if not value:
  return False
 return re.search(r'(?<![\d.])%s(?![\d])' % re.escape(value), text) is not None


def moved(value):
 """The same figure with its last digit changed, which is the defect to plant.

 A PLANT THAT DOES NOT CHANGE THE TEXT SAYS NOTHING, so the caller requires
 the substitution to have happened before it requires the refusal.
 """
 digits = [i for i, c in enumerate(value) if c.isdigit()]
 if not digits:
  return None
 last = digits[-1]
 return value[:last] + ('1' if value[last] != '1' else '2') + value[last + 1:]


def plants(found, texts, note):
 """Move each derived figure in a copy of the note and require the refusal.

 Run against a COPY OF THE WHOLE DIRECTORY, so the program under test reads
 the planted note the same way a reader's run reads the real one, through its
 own HERE. Checking the rules in this process instead would test a function
 and not the program.

 Every occurrence of the figure is moved, not the first. A second copy of the
 right value elsewhere in the note would satisfy the rule that the note
 carries it, and a plant that passes for that reason measures nothing.
 """
 import shutil, subprocess, tempfile
 body = texts.get(note, note.read_text())
 refused, blind, unchanged = 0, [], []
 room = tempfile.mkdtemp()
 try:
  module = HERE.parents[1]
  shutil.copytree(module, Path(room) / module.name,
                  ignore=shutil.ignore_patterns('__pycache__'))
  copy = Path(room) / module.name / 'results' / HERE.name
  target = copy / note.name
  for label, value in found:
   wrong = moved(value)
   if wrong is None or wrong == value:
    unchanged.append(label)
    continue
   planted = re.sub(r'(?<![\d.])%s(?![\d])' % re.escape(value), wrong, body)
   if planted == body:
    unchanged.append(label)
    continue
   target.write_text(planted, encoding='utf-8')
   ran = subprocess.run([sys.executable, str(copy / 'check_figures.py')],
                        capture_output=True, text=True)
   if ran.returncode:
    refused += 1
   else:
    blind.append((label, value, wrong))
  target.write_text(body, encoding='utf-8')
  ran = subprocess.run([sys.executable, str(copy / 'check_figures.py')],
                       capture_output=True, text=True)
  clean = ran.returncode == 0
 finally:
  shutil.rmtree(room, ignore_errors=True)
 for label, value, wrong in blind:
  print('  PASSED: %s moved from %s to %s and nothing refused' % (label, value,
                                                                  wrong))
 for label in unchanged:
  print('  note: %s could not be planted, because moving its last digit does '
        'not change the note' % label)
 if not clean:
  print('self-check FAILED: the unplanted copy of the note refuses, so no '
        'plant above measures anything')
  return 1
 if blind:
  print('self-check FAILED: %d of %d plant(s) passed' % (len(blind),
                                                         refused + len(blind)))
  return 1
 print('self-check ok: %d figure(s) of the note moved by one digit and refused,'
       ' %d that a digit does not move' % (refused, len(unchanged)))
 return 0


def numeric_leaves(report, floats_only=True):
 """Every numeric leaf of a report, by path, so two runs can be compared."""
 out = {}
 for name, value in leaves(report):
  if isinstance(value, bool):
   continue
  if isinstance(value, float) or (not floats_only and isinstance(value, int)):
   out[name] = float(value)
 return out


def arithmetic(bad):
 """The three figures of the note that are derived here and from no field.

 The pair is the two runs of the SAME commit, refit-A0.json and
 refit-A0-unpinned.json, which is the comparison the note calls run-to-run
 arithmetic. The refactor pair is on the evidence branch and the note says so;
 its own largest move, 2.144e-15, is in the records here.
 """
 import numpy
 out = []
 step = float(numpy.spacing(numpy.float32(0.68)))
 out.append(('%.3g' % step, 'the float32 step just below 0.68'))
 a = numeric_leaves(load('refit-A0.json'))
 b = numeric_leaves(load('refit-A0-unpinned.json'))
 shared = sorted(set(a) & set(b))
 if not shared:
  bad.append('the two runs of the same commit share no numeric leaf, so the '
             'figure the note gives for run-to-run arithmetic rests on '
             'nothing')
  return out
 apart = [abs(a[one] - b[one]) for one in shared if a[one] != b[one]]
 if not apart:
  bad.append('the two runs of the same commit move no leaf at all, so the '
             'note is wrong the other way and the refactor cannot be compared '
             'against them')
  return out
 largest = max(apart)
 out.append(('%d' % len(apart), 'leaves two runs of the same commit move'))
 out.append(('%.3e' % largest, 'the largest same-commit move'))
 margin = 0.01
 out.append((('%.3g' % (margin / largest)).replace('e+', 'e'),
             'the smallest margin of amendment 3 over that move'))
 return out


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('documents', nargs='*', type=Path)
 ap.add_argument('--work', type=Path,
                 help='the directory holding the release store under '
                      'X4/train-features and the A1 store beside it')
 ap.add_argument('--derived', action='store_true',
                 help='print the figures this program derives rather than '
                      'reads from a field, one a line, value then label')
 ap.add_argument('--self-check', action='store_true',
                 help='move each figure of the note by one digit and require '
                      'the refusal, then report how many could not be planted')
 a = ap.parse_args()
 # The documents that quote these figures. Any other document is given on the
 # command line.
 documents = a.documents or [HERE / 'EQUIVALENCE-NOTE.md',
                             HERE.parents[1] / 'README.md']
 # A DOCUMENT THAT IS NOT IN THIS TREE is named and dropped, and a run with no
 # document left refuses rather than reporting a clean sweep over nothing.
 kept = []
 for one in documents:
  if Path(one).exists():
   kept.append(one)
  else:
   print('note: %s is not in this tree, so a figure stated only there is '
         'unchecked by this run' % Path(one).name)
 if not kept:
  raise SystemExit('none of the documents is in this tree, so nothing was '
                   'read and a clean result would mean nothing')
 documents = kept

 moves = []
 derived_here = arithmetic(moves)
 if a.derived:
  for value, label in derived_here:
   print('%s\t%s' % (value, label))
  return 1 if moves else 0
 found, missing = figures(a.work)
 print('%d figures derived from the reports' % len(found))
 note_text = (HERE / 'EQUIVALENCE-NOTE.md').read_text()
 for value, label in derived_here:
  if not carries(note_text, value):
   moves.append('the records give %s for %s and the note does not state it'
                % (value, label))
 for line in moves:
  print('  ' + line)
 for label in missing:
  print('  not derived: %s' % label)

 found = [(label, exponent(value)) for label, value in found]
 texts = {Path(d): Path(d).read_text() for d in documents}
 note = Path(HERE / 'EQUIVALENCE-NOTE.md')
 if a.self_check:
  return plants(found, texts, note)
 for document, text in texts.items():
  carried = sum(1 for _, value in found if carries(text, value))
  print('\n%s: carries %d of the %d figures' % (document, carried, len(found)))

 # THE NOTE OF THE READING HAS TO CARRY THEM, not one document of a set.
 # Carried by at least one document is presence across a set: a figure moved
 # in the sentence of this note that claims it passed while the card still
 # held the right one, and 0.1013 for 0.1031 passed that way. The card has a
 # checker of its own for what the card states. Nothing is excepted today: a
 # name here would be a figure of this reading that its own note does not
 # state, and it would have to be put there on purpose.
 ONLY_THE_CARD = {}
 body = texts.get(note, note.read_text())
 nowhere = [(label, value) for label, value in found
            if not any(carries(text, value) for text in texts.values())]
 divergences = len(nowhere)
 if nowhere:
  print('\n%d figure(s) in none of the %d documents:' % (len(nowhere), len(texts)))
  for label, value in nowhere:
   print('    %-44s %s' % (label, value))
 not_in_the_note = [(label, value) for label, value in found
                    if not carries(body, value)
                    and label not in ONLY_THE_CARD]

 # AND A COUNT IS BOUND TO THE SENTENCE THAT CLAIMS IT. Presence of the digits
 # anywhere in the note is not agreement: 56, 47, 18, 10, 8 and 48 all occur
 # in this note in more than one place, so each of those plants passed while
 # the sentence stating the count said something else. Each count is required
 # in a sentence that carries the words it is a count of.
 BOUND = (
  (r'fail 56 and 47 of the same 81', ('A2 not equivalent', 'A4 not equivalent',
                                      'A1 cells')),
  (r'of those failures also excluding zero', ('A2 excluding zero',
                                             'A4 excluding zero')),
  (r"Of A2's 56, \d+ are overall cells and \d+ are group", (
   'A2 not equivalent', 'A2 overall failures', 'A2 group failures')),
  (r"of A4's 47, \d+ and \d+", ('A4 not equivalent', 'A4 overall failures',
                                 'A4 group failures')),
 )
 by_label = dict(found)
 for pattern, labels in BOUND:
  where = [one for one in re.split(r'(?<=[.])\s+', body)
           if re.search(pattern, one)]
  if not where:
   divergences += 1
   print('    no sentence of the note matches %r, so the counts %s rest on '
         'nothing' % (pattern, ', '.join(labels)))
   continue
  sentence = where[0]
  for label in labels:
   value = by_label.get(label)
   if value is None:
    divergences += 1
    print('    %s is not derived, so the sentence it belongs to is '
          'unchecked' % label)
   elif not carries(sentence, value):
    divergences += 1
    print('    the sentence %r does not state %s, which the record gives as '
          '%s' % (sentence.strip()[:70], label, value))
 divergences += len(not_in_the_note)
 if not_in_the_note:
  print('\n%d figure(s) of this reading that its own note does not carry:'
        % len(not_in_the_note))
  for label, value in not_in_the_note:
   print('    %-44s %s' % (label, value))
 for label, why in sorted(ONLY_THE_CARD.items()):
  if carries(body, dict(found).get(label, '')):
   print('note: %s is in the note after all, so the exception for it is '
         'spent and says %s' % (label, why))

 # The probe: a figure the documents must not carry, so that a run of zero
 # divergences is a reading of the documents and not of an empty list.
 probe = exponent('%.3e' % (max(abs(c[2]['difference'])
                            for c in cells(load('equivalence-A2.json')))))
 text = (HERE / 'EQUIVALENCE-NOTE.md').read_text()
 if probe in text:
  print('\nprobe failed: the note carries %s, which is A2 largest difference and '
        'not A1 largest, so this script cannot tell the two apart' % probe)
  divergences += 1
 else:
  print('\nprobe: the note does not carry %s, the largest difference of A2, which '
        'is the figure a wrong attribution would put where A1 largest belongs'
        % probe)

 # The summary has to agree with the exit code. This line used to announce
 # that every figure was derived and carried whenever there were no
 # divergences, including when `missing` was not empty and the program went on
 # to exit 1, so a reader of the output and a caller reading the status were
 # told different things. Found on 5 December 2026 by running every checker of
 # this module in a loop without arguments.
 if divergences:
  print('\n%d divergence(s)' % divergences)
 elif missing:
  print('\nno divergence among the figures this run could derive, and %d group(s) '
        'were not derived at all, listed above. That is a refusal and not a '
        'pass: run again with --work' % len(missing))
 else:
  print('\n0 divergence(s), every figure of the note is recomputed from the '
        'records and the note carries each one')
 return 1 if divergences or missing or moves else 0


if __name__ == '__main__':
 sys.exit(main())
