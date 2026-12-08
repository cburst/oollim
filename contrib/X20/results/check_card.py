#!/usr/bin/env python3
"""Every figure of the card of X20, derived from the records beside this file.

The figures are read from `raters.json`, `rater-age.json` and
`own-column.json` and each one is required in the card where the card states
it, with the construct or the column it belongs to inside the same passage, so
exchanging two figures between constructs or between heads is a divergence
rather than a card that still reads well.

It also requires the 21 fits of `raters.json` and of `raters-train-only.json`
to agree field by field, on the same training feature digest. The note states
that identity, and this checks it.

With `--self-check`, each derived figure is moved inside the passage its own
rule reads and the refusal is required, so a rule that reads nothing is a
failure here and not a clean run. With `--derived`, it prints the derived
claims, one per line.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CARD = os.path.join(os.path.dirname(HERE), 'README.md')


def read(name):
 with open(os.path.join(HERE, name), encoding='utf-8') as handle:
  return json.load(handle)


def phrase(text):
 """The words of a claim, with a boundary at each end and spaces loosened.

 The card is hard wrapped, so a claim written as one sentence here may hold a
 newline there. The boundaries stop a figure from matching inside a longer
 number: 0.0374 must not be found inside 0.03745.
 """
 return re.compile(r'(?<![\w.,+-])'
                   + r'\s+'.join(re.escape(one) for one in text.split())
                   + r'(?![\w]|[.,]\d)')


def signed(value, places=4):
 return '%+.*f' % (places, value)


def plain(value, places=4):
 return '%.*f' % (places, value)


def thousands(value):
 return format(value, ',d')


def direction(value):
 """Which way a difference goes, in the word the card uses for it."""
 return 'higher' if value > 0 else 'lower'


def holds_zero(*cells):
 """Whether every interval given holds zero, in the words of the card.

 A difference with an interval that holds zero and one whose interval does not
 read the same in prose, and the card says which of the two each column is. So
 the word comes from the two ends of the interval and not from the sentence.
 """
 inside = [one for one in cells if one['low'] <= 0 <= one['high']]
 if not inside:
  return 'excluding zero'
 if len(inside) == len(cells):
  return 'includes zero' if len(cells) == 1 else 'including zero'
 return 'with %d of the %d including zero' % (len(inside), len(cells))


def figures(raters, age, own):
 """What the card may say, each claim in the words the card uses for it."""
 fits = raters['fits']
 blocks = {}
 for fit in fits:
  blocks.setdefault(fit['construct'], set()).add('+'.join(fit['blocks']))
 for construct, seen in blocks.items():
  if len(seen) != 1:
   raise SystemExit('the %s fits use %d different block sets, so the card '
                    'cannot name one' % (construct, len(seen)))
 relation = age['relation']
 whole = own['over_all_three']
 released = age['released']['accuracy']
 columns = age['columns']['accuracy']
 rows = [r for r in raters['test']
         if r['construct'] == 'accuracy'
         and r['head_trained_on'] == released['target']
         and r['scored_against'] == released['target']]
 if len(rows) != 1:
  raise SystemExit('raters.json holds %d rows of the released accuracy head '
                   'against its own target, not one' % len(rows))
 head_row = rows[0]
 if abs(head_row['age_signed_error_gap'] - released['head_gap']) > 5e-12:
  raise SystemExit('the gap of the released accuracy head differs between '
                   'raters.json and rater-age.json: %r against %r'
                   % (head_row['age_signed_error_gap'], released['head_gap']))

 out = [
  # What changes, the shape of the run.
  '**%d fits**' % len(fits),
  '**%s training utterances**' % thousands(raters['training_utterances']),
  'the penalty from **%d** inner folds' % raters['inner_folds'],
  '**%s utterances**' % thousands(raters['test_utterances']),
  '**%s rows**' % thousands(len(raters['test'])),
  'the %d fits and the %s rows' % (len(fits), thousands(len(raters['test']))),

  # The own-column reading.
  '**%d of %d** heads score highest on their own column'
  % (whole['prefers_own'], whole['cells']),
  'in prosody every head that misses prefers column %d'
  % own['by_construct']['prosody']['misses_prefer'][0],
  'in accuracy the three that miss prefer columns %d and %d'
  % tuple(own['by_construct']['accuracy']['misses_prefer']),
  '**positive in %d of %d cells, mean %s**'
  % (whole['positive'], whole['cells'], signed(whole['mean'])),
  'highest %s and lowest %s'
  % (signed(whole['highest']), signed(whole['lowest'])),

  # THE RELEASED HEAD ON ACCURACY. The gap and its interval are a row of
  # raters.json, the row of the head on the median scored against the median,
  # and the human side of the same rows is rater-age.json, so the interval
  # read here is the row's, not the column's.
  'age difference on accuracy is %s, interval\n[%s, %s]'
  % (plain(released['head_gap']), plain(head_row['age_signed_error_gap_interval'][0]),
     plain(head_row['age_signed_error_gap_interval'][1])),
  'over %s speaker bootstrap draws' % thousands(age['resamples']),
  'at seed %d on the %d speakers' % (age['bootstrap_seed'], age['speakers']),
  '%d of them under %d' % (age['speakers_under_18'], age['split_at']),
  'On accuracy the humans score the younger speakers **%s higher [%s, %s]**'
  % (signed(released['human_difference']), signed(released['human_low']),
     signed(released['human_high'])),
  'the released head **%s** higher' % signed(released['head_own_difference']),
  'the gap of %s is\nthat shortfall' % plain(released['head_gap']),

  # THE RATER SIDE, COLUMN BY COLUMN, with the construct, the direction of
  # each difference and whether its interval holds zero inside the passage
  # the rule reads. A column that gave the younger speakers lower scores, or
  # an interval that held zero, would read as fluently as the right one.
  'On accuracy, columns 0, 1 and 2 give the younger speakers %s scores than '
  'the rest by %s, %s and %s, each %s'
  % (direction(columns['rater column 0']['difference']),
     signed(columns['rater column 0']['difference']),
     signed(columns['rater column 1']['difference']),
     signed(columns['rater column 2']['difference']),
     holds_zero(columns['rater column 0'], columns['rater column 1'],
                columns['rater column 2'])),
  'column 3 scores them %s by %s [%s, %s], which %s'
  % (direction(columns['rater column 3']['difference']),
     signed(columns['rater column 3']['difference']),
     signed(columns['rater column 3']['low']),
     signed(columns['rater column 3']['high']),
     holds_zero(columns['rater column 3'])),
  'same sign as its rater in **%d of %d cells, Pearson %s, slope %s**'
  % (relation['own_same_sign'], relation['cells'],
     signed(relation['own_pearson']), signed(relation['own_slope'])),
  'reproducing from %s\nto %s of it with a median %s'
  % (plain(relation['share_lowest'], 2), plain(relation['share_highest'], 2),
     plain(relation['share_median'], 2)),

  # Limits, where the figures that carry no interval are named.
  'No interval is given for the own-column residual, the %s, the %s,\n  the %s'
  % (plain(relation['pearson']), signed(relation['own_pearson']),
     signed(relation['own_slope'])),
  'gives Pearson %s\n  with a slope of %s and opposite signs in %d of %d cells'
  % (plain(relation['pearson']), signed(relation['slope']),
     relation['opposite_signs'], relation['cells']),
  'would give exactly\n  %s there' % plain(relation['pearson_if_heads_had_no_age_difference']),

  # And where the exposure is, which the stored blocks say.
  'only the accuracy heads\n  use PhoneticXeus**, on `%s`'
  % sorted(blocks['accuracy'])[0],
  'the fluency and prosody\n  heads use none of it, on `%s`'
  % sorted(blocks['fluency'])[0],
 ]
 if sorted(blocks['fluency']) != sorted(blocks['prosody']):
  raise SystemExit('the fluency and the prosody fits no longer use the same '
                   'block set, so the card cannot name one for both')
 return out


def same_fits(raters, train_only):
 """Whether the two records carry the same 21 fits on the same digest.

 The note says the fits are identical in every field and that the training
 digest matches. This is that statement, measured.
 """
 wrong = []
 if raters['train_features_sha256'] != train_only['train_features_sha256']:
  wrong.append('the training feature digest differs between the two records')
 mine, theirs = raters['fits'], train_only['fits']
 if len(mine) != len(theirs):
  wrong.append('one record holds %d fits and the other %d'
               % (len(mine), len(theirs)))
  return wrong
 for one, two in zip(mine, theirs):
  if one != two:
   for key in sorted(set(one) | set(two)):
    if one.get(key) != two.get(key):
     wrong.append('the %s fit on %r differs in %s: %r against %r'
                  % (one.get('construct'), one.get('target'), key,
                     one.get(key), two.get(key)))
 return wrong


def loose(card, claims):
 """Every decimal figure of Results and Limits no derived claim accounts for.

 A rule per claim catches a figure that moved. It does not catch a sentence
 ADDED to the card with a figure nobody derived, which reads as well as the
 rest and is the easier mistake to make. Every decimal below the Results
 heading has to be one a record gave, so a new figure is a divergence until a
 rule derives it. There is no list of exceptions here: this module quotes no
 figure from outside its own records.
 """
 at = card.find('## Results')
 if at < 0:
  return ['the card has no Results section, so its figures cannot be swept']
 known = set()
 for text in claims:
  known.update(re.findall(r'[+-]?\d+\.\d+', text))
 out = []
 for one in dict.fromkeys(re.findall(r'[+-]?\d+\.\d+', card[at:])):
  if one not in known:
   out.append('%s is in Results or Limits and no rule of this program '
              'derives it' % one)
 return out


def check(card, claims):
 """The claims this card does not state, in the words they are derived in."""
 missing = loose(card, claims)
 for text in claims:
  found = phrase(text).findall(card)
  if not found:
   missing.append('the card does not state %r' % ' '.join(text.split()))
  elif len(found) > 1:
   missing.append('the card states %r %d times, so moving one of them would '
                  'leave the other' % (' '.join(text.split()), len(found)))
 return missing


# THE WORDS A FIGURE WOULD STILL READ WELL WITHOUT. A figure moved to another
# construct, another column or the other direction leaves a card that reads as
# fluently as the right one, so every rule names the construct, the column and
# the direction inside the passage it reads, and the self-check exchanges them
# there and requires the refusal. A plant that only moves a digit does not
# test any of it.
SWAPS = (('accuracy', 'fluency'), ('fluency', 'prosody'),
         ('prosody', 'accuracy'), ('higher', 'lower'), ('lower', 'higher'),
         ('positive', 'negative'), ('under 18', 'over 18'),
         ('column 3', 'column 4'), ('PhoneticXeus', 'XLSR'),
         ('median', 'mean'), ('excluding zero', 'including zero'),
         ('includes zero', 'excludes zero'), ('including zero', 'excluding zero'),
         ('same sign', 'opposite sign'))


def plants(card, claims):
 """Each claim moved inside the passage its rule reads, with what it catches."""
 def move(text):
  digits = re.findall(r'\d', text)
  if not digits:
   return None
  last = digits[-1]
  return text.replace(last, str((int(last) + 1) % 10), 1)

 def flip(text):
  """The first signed figure of the claim with its sign turned over."""
  at = re.search(r'([+-])(\d+\.\d+)', text)
  if at is None:
   return None
  other = '-' if at.group(1) == '+' else '+'
  return text[:at.start()] + other + at.group(2) + text[at.end():]

 out = []
 for text in claims:
  at = phrase(text).search(card)
  if at is None:
   out.append(('the claim %r is not in the card to plant in'
               % ' '.join(text.split()), None))
   continue
  swapped = [text.replace(was, now, 1) for was, now in SWAPS if was in text]
  for altered in [move(text), flip(text), text + '1'] + swapped:
   if altered is None:
    continue
   out.append(('%r moved to %r' % (' '.join(text.split()),
                                   ' '.join(altered.split())),
               card[:at.start()] + altered + card[at.end():]))
 return out


def self_check():
 raters, age, own = (read('raters.json'), read('rater-age.json'),
                     read('own-column.json'))
 claims = figures(raters, age, own)
 with open(CARD, encoding='utf-8') as handle:
  card = handle.read()
 if check(card, claims):
  raise SystemExit('the card itself is refused, so no plant means anything:\n'
                   + '\n'.join('  ' + one for one in check(card, claims)))

 # EVERY CLAIM MOVED, in the passage its own rule reads. A rule that reads
 # nothing passes a clean run and catches nothing, which is what this
 # measures rather than asserts.
 planted = plants(card, claims)
 for what, altered in planted:
  if altered is None:
   raise SystemExit('a plant could not be built: %s' % what)
  if not check(altered, claims):
   raise SystemExit('a card with %s was accepted' % what)

 # AND A SENTENCE ADDED WITH A FIGURE NOBODY DERIVED, which every rule above
 # would pass, because each of them reads its own passage and none of them
 # reads the rest of the section.
 added = card.replace('## Limits', 'The heads agree with each other at '
                      '0.8123 on average.\n\n## Limits', 1)
 if not check(added, claims):
  raise SystemExit('a sentence with a figure no record gives was accepted')

 # AND THE IDENTITY OF THE FITS, against a record whose first fit differs in
 # one field, which is the shape the note's claim would fail in.
 broken = json.loads(json.dumps(read('raters-train-only.json')))
 broken['fits'][0]['alpha'] = broken['fits'][0]['alpha'] + 1.0
 if not same_fits(raters, broken):
  raise SystemExit('a train-only record with a different penalty on its '
                   'first fit was accepted as identical')
 moved = json.loads(json.dumps(read('raters-train-only.json')))
 moved['train_features_sha256'] = 'f' * 64
 if not same_fits(raters, moved):
  raise SystemExit('a train-only record with another training digest was '
                   'accepted as identical')
 if same_fits(raters, read('raters-train-only.json')):
  raise SystemExit('the two records as committed are reported as differing, '
                   'so this check cannot pass')
 print('self-check ok: %d plant(s) in a copy of the card, each refused, and '
       'a penalty and a digest changed in the train-only record, each caught'
       % len(planted))


def main(argv):
 if '--self-check' in argv:
  self_check()
  return 0
 raters, age, own = (read('raters.json'), read('rater-age.json'),
                     read('own-column.json'))
 claims = figures(raters, age, own)
 if '--derived' in argv:
  for text in claims:
   print(' '.join(text.split()))
  return 0
 with open(CARD, encoding='utf-8') as handle:
  card = handle.read()
 divergences = check(card, claims) + same_fits(
     raters, read('raters-train-only.json'))
 for one in divergences:
  print(one)
 print('%d divergence(s) over %d claim(s) of the card and the %d fits of two '
       'records' % (len(divergences), len(claims), len(raters['fits'])))
 return 1 if divergences else 0


if __name__ == '__main__':
 sys.exit(main(sys.argv[1:]))
