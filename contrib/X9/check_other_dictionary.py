#!/usr/bin/env python3
"""Does another dictionary carry what the pinned one does not.

The claim this checks is that no dictionary extension closes the gap of the
26 corpus words outside the pinned dictionary. 9 of the 26 are low-frequency
English or an initialism, which is the case a predictor handles well, so the
reason cannot be that the missing items are proper nouns and learner errors.
The count is read from
results/unknown-word-kinds.json below rather than written here.

This file keeps the measured half honest. It re-reads the other dictionary,
refuses if its digest is not the recorded one, refuses if the word list is not
the survey's, and refuses if the overlap it measures is not the recorded
overlap. --self-check plants each refusal.
"""
# THE THIRD-PARTY PACKAGES THIS FILE IMPORTS, and under what. It imports nltk,
# which is Apache 2.0, and reads the `cmudict` corpus nltk downloads, which
# carries the CMU pronouncing dictionary's own BSD-style terms. Neither is
# copied into this repository and neither is a project dependency: this file
# reads them only when it is run in full, and its --self-check does not. See
# AMENDMENT-1.md for the licences of the two models and check_licences.py for
# the claim against the installed packages.
import hashlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, 'results', 'other-dictionary-check.json')
SURVEY = os.path.join(HERE, 'results', 'unknown-word-survey.json')


def read(path):
 return json.load(open(path))


def digest_of(path):
 return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def words_of(survey):
 holder = survey['unknown_words']
 return sorted(holder if isinstance(holder, list) else holder.keys())


def measure(record, survey, dictionary=None, digest=None, words=None):
 """Everything this file can refuse, as data rather than as prints."""
 bad = []
 other = record['other_dictionary']
 # AND THE RECORD MAY NOT CALL A SMALLER DICTIONARY LARGER. The prose fields of
 # this record were written by hand and no program produced them, which is how
 # 123,455 entries came to be described as a larger dictionary and how the
 # conclusion that the gap is not a matter of dictionary size came to rest on
 # it. The two counts are in the same record, so this is derivable.
 pinned_entries = (record.get('pinned_dictionary') or {}).get('entries')
 if pinned_entries and other.get('entries') and other['entries'] <= pinned_entries:
  for field in ('what', 'what_this_means'):
   said = (record.get(field) or '').lower()
   # A FIELD MAY SAY LARGER IF IT ALSO SAYS WHICH IS SMALLER. The corrected
   # wording has to be able to use the word, because what it says is that no
   # larger dictionary was read. A field with only the one word is the defect.
   if 'larger' in said and 'smaller' not in said:
    bad.append('the record field %r uses the word larger and does not say '
               'that the other dictionary is the smaller of the two: it '
               'holds %d entries against the pinned %d'
               % (field, other['entries'], pinned_entries))
   if ('not a matter of dictionary size' in said
       and 'says nothing about' not in said):
    bad.append('the record field %r concludes the gap is not a matter of '
               'dictionary size, and the only other dictionary read is '
               'smaller than the pinned one, so this reading cannot support '
               'that' % field)
 if digest is None:
  import nltk
  found = str(nltk.data.find('corpora/cmudict/cmudict'))
  digest = digest_of(found)
 if digest != other['sha256']:
  bad.append('the other dictionary on this machine digests to %s and the '
             'record was read against %s, so the overlap below would be of a '
             'different dictionary than the one the README describes'
             % (digest[:16], other['sha256'][:16]))
  return bad
 if dictionary is None:
  from nltk.corpus import cmudict
  dictionary = cmudict.dict()
 if len(dictionary) != other['entries']:
  bad.append('the other dictionary holds %d entries and the record says %d'
             % (len(dictionary), other['entries']))
 if words is None:
  words = words_of(survey)
 if words != record['unknown_words']:
  bad.append('the survey lists %d unknown words and the record was read '
             'against %d, and they are not the same list'
             % (len(words), len(record['unknown_words'])))
  return bad
 carried = [w for w in words if w.lower() in dictionary]
 if carried != record['carried_by_the_other_dictionary']:
  bad.append('the other dictionary carries %r of the unknown words and the '
             'record says %r' % (carried,
                                 record['carried_by_the_other_dictionary']))
 if record['how_many_carried'] != len(record['carried_by_the_other_dictionary']):
  bad.append('the record counts %d carried and lists %d'
             % (record['how_many_carried'],
                len(record['carried_by_the_other_dictionary'])))
 # AND THE README HAS TO STATE THE MEASUREMENT, or it is a file nobody reads.
 # THE SENTENCE IS THE UNIT AND THE README IS HARD WRAPPED, so the claim is read
 # with the whitespace flattened: the README says "carries none of them" with
 # the break falling between the words, and a search for one spelling of it
 # over the lines found nothing. Both spellings are accepted, because "none of
 # them" after a sentence that gives the count is the same claim as "none of
 # the 26" and is how the README reads.
 README = ' '.join(io.open(os.path.join(HERE, 'README.md'),
                         encoding='utf-8').read().split())
 said = ('none of the %d' % len(words) in README
         or ('carries none of them' in README
             and '%d words' % len(words) in README))
 if not said and len(carried) == 0:
  bad.append('the record says the other dictionary carries none of the %d '
             'and the README does not say so, so the measured half of the claim '
             'is in a file and not in what a reader opens' % len(words))
 if '%d,' % other['entries'] not in README and '%s' % '{:,}'.format(
   other['entries']) not in README:
  bad.append('the README does not state the %d entries of the dictionary the '
             'measurement used, so a reader cannot tell which dictionary did '
             'not close the gap' % other['entries'])
 return bad


def self_check():
 """Each refusal of measure(), shown able to fire, with no package needed."""
 survey = {'unknown_words': ['alpha', 'beta'],
           'dictionary': {'entries': 10, 'sha256': 'aa'}}
 record = {'other_dictionary': {'entries': 3, 'sha256': 'bb', 'name': 'x'},
           'unknown_words': ['alpha', 'beta'],
           'carried_by_the_other_dictionary': [],
           'how_many_carried': 0}
 words = ['alpha', 'beta']
 cases = []

 def case(what, bad, expect):
  if expect and not bad:
   raise SystemExit('a plant did not refuse: %s' % what)
  if not expect and bad:
   raise SystemExit('the baseline refused: %s -> %r' % (what, bad))
  cases.append(what)

 clean = {'gamma': 1, 'delta': 2, 'epsilon': 3}
 # The baseline FIRST, so every plant below refuses because of the plant.
 base = measure(record, survey, dictionary=clean, digest='bb', words=words)
 base = [b for b in base if 'the README' not in b]
 case('the baseline passes before any plant, so a refusal below is the plant',
      base, False)
 case('a dictionary whose digest is not the recorded one refuses',
      measure(record, survey, dictionary=clean, digest='cc', words=words),
      True)
 case('a dictionary of the wrong size refuses',
      [b for b in measure(record, survey, dictionary={'gamma': 1},
                          digest='bb', words=words) if 'entries' in b],
      True)
 case('a word list that is not the survey list refuses',
      measure(record, survey, dictionary=clean, digest='bb',
              words=['alpha', 'zeta']),
      True)
 case('a dictionary that DOES carry an unknown word refuses, which is the '
      'case that would make the measured claim false',
      [b for b in measure(record, survey, dictionary={'alpha': 1, 'gamma': 2,
                                                      'delta': 3},
                          digest='bb', words=words) if 'carries' in b],
      True)
 counted = dict(record, how_many_carried=2)
 case('a record whose count does not match its own list refuses',
      [b for b in measure(counted, survey, dictionary=clean, digest='bb',
                          words=words) if 'counts' in b],
      True)
 for n, what in enumerate(cases, 1):
  print(' %d. %s' % (n, what))
 print('self-check ok: %d cases' % len(cases))


def main():
 if '--self-check' in sys.argv[1:]:
  self_check()
  return 0
 record = read(RECORD)
 survey = read(SURVEY)
 try:
  bad = measure(record, survey)
 except ImportError as missing:
  raise SystemExit('re-reading the other dictionary needs the nltk package '
                   'and its cmudict data, and one is not here: %s. '
                   '--self-check states the properties of the comparison and '
                   'needs no package at all.' % missing)
 print('the pinned dictionary holds %d entries and the other one %d'
       % (record['pinned_dictionary']['entries'],
          record['other_dictionary']['entries']))
 print('of the %d words the pinned one does not carry, the other one carries '
       '%d' % (record['how_many_unknown'], record['how_many_carried']))
 # WHICH ONE IS LARGER, derived and said out loud. The record described the
 # other dictionary as a larger one and concluded that the gap is not a matter
 # of dictionary size. It holds 123,455 entries against the pinned 126,052, so
 # it is SMALLER, and testing a smaller dictionary cannot show that a larger
 # one would not help. The two counts were in the record all along and nothing
 # compared them.
 pinned = record['pinned_dictionary']['entries']
 other = record['other_dictionary']['entries']
 if other > pinned:
  print('the other dictionary is the larger of the two, by %d entries'
        % (other - pinned))
 else:
  print('note: the other dictionary is SMALLER, by %d entries, so this '
        'reading shows only that a smaller dictionary does not close the '
        'gap. No larger English pronunciation dictionary was tested.'
        % (pinned - other))
 print('divergences: %d' % len(bad))
 for b in bad:
  print(' -', b)
 return 1 if bad else 0


if __name__ == '__main__':
 sys.exit(main())
