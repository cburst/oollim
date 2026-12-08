"""Every figure of contrib/X9/README.md, recomputed from the records, and
every figure of the three notes required to come from one.

ONE PROGRAM FOR THE README AND THE THREE NOTES. The README is what a reader of
the request has, so this reads it and ties each figure of it to the record of
the reading that produced it, and it refuses a figure of a note that no record
of this request carries.

THE SENTENCE IS THE UNIT, NOT THE LINE. The README is hard wrapped, so a figure
and its unit sit on different lines, and every rule here flattens the
whitespace first. Presence is not agreement either: a rule that asks the
document for a string is satisfied by any other occurrence of it, so each rule
binds to the sentence or the table row that makes the claim.

--self-check plants a wrong figure for each group and requires a refusal.
"""

import io
import json
import random
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORDS = {0: 'zero', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five',
         6: 'six', 9: 'nine', 13: 'thirteen', 15: 'fifteen', 21: 'twenty one',
         22: 'twenty two', 26: 'twenty six', 36: 'thirty six', 39: 'thirty nine'}


# WHERE THE FILES OF THIS MODULE ARE READ FROM. The self-check plants into
# copies under a temporary root and points this at it, so the committed files
# are never written and an interrupted run leaves nothing behind. A file the
# copy does not hold is read from the module, which is what lets the copy hold
# only the documents a plant touches.
READING = {}


def resolve(*parts):
 """The path to read, under the planted root if there is one."""
 root = READING.get('root')
 if root:
  under = os.path.join(root, *parts)
  if os.path.exists(under):
   return under
 return os.path.join(HERE, *parts)


def read(*parts):
 with io.open(resolve(*parts), encoding='utf-8') as handle:
  return json.load(handle)


def document(name):
 """One document of this module, by its path relative to the module root."""
 with io.open(resolve(*name.split('/')), encoding='utf-8') as handle:
  return handle.read()


def README():
 return document('README.md')


def pieces(text):
 """The README's sentences and table rows, each with its whitespace flattened.

 A PIECE IS NEVER TWO PARAGRAPHS. Prose that ends without a full stop joins
 what follows when the split runs on a whole document at once, and this one
 holds a fenced block of command lines and a sentence that ends in a colon,
 so a piece would run from the commands through a heading into the first
 sentence of the next section. Any rule about a figure in such a piece is
 then satisfied by any other figure in it. So the fenced blocks and the
 indented lines come out, and a heading, a list item, a table row and a blank
 line each end a block before the sentences are split.
 """
 rows, blocks, now, fenced = [], [], [], False
 for line in text.split('\n'):
  bare = line.strip()
  if bare.startswith('```'):
   fenced = not fenced
   now, _ = [], blocks.append(' '.join(now)) if now else None
   continue
  if fenced or line.startswith('    '):
   continue
  if bare.startswith('|'):
   rows.append(' '.join(line.split()))
   if now:
    blocks.append(' '.join(now))
    now = []
   continue
  if not bare or bare.startswith('#') or re.match(r'^[-*+]\s|^\d+\.\s', bare):
   if now:
    blocks.append(' '.join(now))
    now = []
   if bare and not bare.startswith('#'):
    now = [bare]
   continue
  now.append(bare)
 if now:
  blocks.append(' '.join(now))
 out = list(rows)
 for block in blocks:
  flat = ' '.join(block.split())
  out += [one.strip() for one in re.split(r'(?<=[.!?])\s+', flat) if one.strip()]
 return out


def number(n):
 forms = {r'\b%d\b' % n, r'\b%s\b' % '{:,}'.format(n)}
 if n in WORDS:
  forms.add(r'\b%s\b' % WORDS[n].replace(' ', r'\s+'))
 return '(?:%s)' % '|'.join(sorted(forms))


def claim(bad, said, where, want, what, several=False, document='README'):
 """Refuses unless the sentence that makes this claim states this figure.

 PRESENCE IS NOT AGREEMENT. One holder is the normal case and two is a
 refusal: if the search matched two sentences and any one of them carrying
 the figure satisfied the rule, a wrong figure in one would pass on the
 strength of an unrelated sentence holding the same digits. Where a figure
 belongs to more than one sentence on purpose, the caller says several=True
 and every holder has to carry it.
 """
 holders = [one for one in said
            if all(re.search(p, one, re.I) for p in where)]
 if not holders:
  bad.append('no sentence of the %s claims %s, so %s is recomputed here '
             'and stated nowhere' % (document, what, want))
  return
 if len(holders) > 1 and not several:
  bad.append('%d sentences of the %s answer the search for %s, so this '
             'rule cannot say which one claims %s: %r and %r'
             % (len(holders), document, what, holders[0][:80],
                holders[1][:80]))
  return
 missing = [one for one in holders if not re.search(want, one, re.I)]
 if missing:
  bad.append('the %s sentence about %s does not state %s: %r'
             % (document, what, want, missing[0][:130]))


def tally(bad, said, where, slot, want, what):
 """Every number written in one slot of the matching piece has to be `want`.

 A FIGURE ASKED FOR IS SATISFIED BY ITSELF WRITTEN ONCE. The note's sentence
 about the movements the table hides names the total twice, so a plant that
 changed the first to 23 passed on the strength of the second. Asking for the
 figure is not enough when the piece can hold two answers: this reads every
 number in the slot, which is the figure followed by the noun it counts, and
 refuses unless all of them agree with the record.
 """
 holders = [one for one in said
            if all(re.search(p, one, re.I) for p in where)]
 if not holders:
  bad.append('no sentence claims %s, so %s is recomputed here and stated '
             'nowhere' % (what, want))
  return
 for one in holders:
  written = [found.group(1).replace(',', '')
             for found in re.finditer(slot, one, re.I)]
  if not written:
   bad.append('the sentence about %s writes no number in the slot %r: %r'
              % (what, slot, one[:120]))
   continue
  wrong = [number for number in written if number != str(want)]
  if wrong:
   bad.append('the sentence about %s writes %s where the record gives %d: %r'
              % (what, ' and '.join(wrong), want, one[:130]))


def main(quiet=False):
 bad = []
 said = pieces(README())
 # AND THE SENTENCES OF THE NOTES, for the few figures that belong to a note
 # and not to the card. The notes are swept here for a figure no record
 # carries, and a claim about a note's own sentence is made against the
 # note's pieces rather than the README's.
 noted = {}
 for one in ('results/SURVEY-NOTE.md',
             'results/pronunciation-2026-12-05/PRONUNCIATION-NOTE.md',
             'results/agreement-2026-12-04/AGREEMENT-NOTE.md'):
  noted[one] = pieces(document(one))
 agreed = noted['results/agreement-2026-12-04/AGREEMENT-NOTE.md']
 pronounced = noted['results/pronunciation-2026-12-05/PRONUNCIATION-NOTE.md']

 # THE COVERAGE FINDING. Counted from the survey and not from its prose.
 survey = read('results', 'unknown-word-survey.json')
 splits = survey['by_split']
 total = sum(b['affected'] for b in splits.values())
 claim(bad, said, [r'references over', r'distinct words'], number(total),
       'how many references hold a missing word')
 claim(bad, said, [r'references over', r'distinct words'],
       number(survey['distinct_unknown_words']), 'how many distinct words')
 for name, label in (('train', 'training'), ('dev', 'development'),
                     ('validation', 'development'), ('test', 'test')):
  if name not in splits:
   continue
  body = splits[name]
  claim(bad, said, [r'references over', r'%s utterances' % label],
        number(body['affected']),
        'how many %s references are affected' % label)
  claim(bad, said, [r'references over', r'%s utterances' % label],
        number(body['references']),
        'how many %s utterances there are' % label)
 if survey['dictionary']['entries'] != read(
   'results', 'other-dictionary-check.json')['pinned_dictionary']['entries']:
  bad.append('the survey and the dictionary comparison disagree about how '
             'many entries the pinned dictionary holds, so the README cannot '
             'state one number')

 # THE KINDS OF THE MISSING WORDS, every word classified exactly once.
 kinds = read('results', 'unknown-word-kinds.json')['by_kind']
 counted = sum(len(v) for v in kinds.values())
 if counted != survey['distinct_unknown_words']:
  bad.append('the kinds account for %d words and the survey found %d'
             % (counted, survey['distinct_unknown_words']))
 for key, what in (('a proper name or its possessive', 'names'),
                   ('a misspelling of a common word', 'misspellings'),
                   ('low-frequency English or an initialism',
                    'low-frequency English')):
  claim(bad, said, [r'of the 26 words', what.split()[0]],
        number(len(kinds[key])), 'how many of the words are %s' % what)

# EVERY WORD CLASSIFIED EXACTLY ONCE, which the count above does not catch: a
 # word classified twice and another not at all gives the same total. Folded in
 # over the kinds, which have to partition the words rather than overlap.
 holder = survey['unknown_words']
 listed = sorted(holder if isinstance(holder, list) else holder.keys())
 classified = [w for group in kinds.values() for w in group]
 if sorted(classified) != listed:
  bad.append('the classification does not cover the survey: %r are '
             'unclassified and %r are classified and not in the survey'
             % (sorted(set(listed) - set(classified))[:6],
                sorted(set(classified) - set(listed))[:6]))
 twice = sorted({w for w in classified if classified.count(w) > 1})
 if twice:
  bad.append('%r are classified under more than one kind, so the kinds do '
             'not partition the words' % twice)

 # AND NO DOCUMENT OF THIS REQUEST MAY STILL SAY THEY ARE ALL NAMES AND TYPOS.
 # The record puts 9 of the 26 outside both kinds, which is the case a
 # grapheme-to-phoneme model handles well, so the claim cuts the other way. The
 # documents are wrapped at the paragraph, so each is read with its whitespace
 # collapsed, which is the form the sentence has.
 withdrawn = ('are proper nouns and learner errors',
              'proper nouns and learner errors',
              'an argument against spending on')
 for folder, _, names in os.walk(HERE):
  for name in sorted(names):
   if not name.endswith('.md'):
    continue
   path = os.path.join(folder, name)
   relative = os.path.relpath(path, HERE)
   flat = ' '.join(document(relative.replace(os.sep, '/')).split())
   # NO EXEMPTION FOR A SENTENCE THAT QUOTES THE CLAIM. The sweep is
   # absolute: no document of this request may state the withdrawn wording,
   # in a correction or anywhere else.
   for phrase in withdrawn:
    if phrase in flat:
     bad.append('%s states %r and the record puts 9 of the 26 words outside '
                'both kinds, so the claim does not hold'
                % (os.path.relpath(path, HERE), phrase))
     break

 # THE OTHER DICTIONARY.
 other = read('results', 'other-dictionary-check.json')
 pinned = other['pinned_dictionary']['entries']
 theirs = other['other_dictionary']['entries']
 claim(bad, said, [r'NLTK copy of CMUdict, which', r'holds'], number(theirs),
       'how many entries the NLTK copy holds')
 claim(bad, said, [r'NLTK copy of CMUdict, which', r'against the'],
       number(pinned), 'how many entries the pinned dictionary holds')
 if theirs >= pinned:
  bad.append('the README says the NLTK copy holds fewer entries and the '
             'record puts it at %d against %d' % (theirs, pinned))
 if other['how_many_carried']:
  bad.append('the README says the NLTK copy carries none of the words and '
             'the record says it carries %d' % other['how_many_carried'])

 # PRONUNCIATION ACCURACY, every cell of the table from its own record.
 spoken = read('results', 'pronunciation-2026-12-05', 'pronunciation.json')
 stress = read('results', 'pronunciation-2026-12-05', 'stress_round.json')
 share = read('results', 'pronunciation-2026-12-05', 'g2-lookup-share.json')
 held = spoken['held_out']
 rows = [
  (r'held-out dictionary words',
   [('%.4f' % held['G1']['phone_error_rate'], 'the G1 phone error rate'),
    ('%.4f' % held['G1']['word_error_rate'], 'the G1 word error rate'),
    ('%.4f' % stress['by_system']['G1']['stress_counted']['word_error_rate'],
     'the G1 word error rate with stress counted'),
    (number(held['words']), 'how many held-out words')]),
  (r'the 172 words g2p_en predicts',
   [('%.4f' % share['on_the_words_it_predicts']['G1']['phone_error_rate'],
     'the G1 phone error rate on the predicted words'),
    ('%.4f' % share['on_the_words_it_predicts']['G1']['word_error_rate'],
     'the G1 word error rate on the predicted words')]),
  (r'G2, the same 172 words',
   [('%.4f' % share['on_the_words_it_predicts']['G2']['phone_error_rate'],
     'the G2 phone error rate on the predicted words'),
    ('%.4f' % share['on_the_words_it_predicts']['G2']['word_error_rate'],
     'the G2 word error rate on the predicted words')]),
 ]
 for where, wanted in rows:
  for want, what in wanted:
   claim(bad, said, [r'^\|', where],
         re.escape(want) if want[0].isdigit() else want, what)
 would = share['g2p_en_would']
 claim(bad, said, [r'answers', r'homograph'],
       number(would['look_up_in_its_own_cmudict']),
       'how many of the held-out words g2p_en looks up')
 claim(bad, said, [r'answers', r'homograph'], number(would['predict']),
       'how many it predicts')
 claim(bad, said, [r'G2 reads'],
       re.escape('%.4f' % held['G2']['phone_error_rate']),
       'the G2 rate on every held-out word')
 # AND THE DRAW IT READS ON, in the same sentence. The count was derived and
 # required only in the table above, so a plant that changed 6,303 inside the
 # G2 sentence passed: nothing bound the figure to the sentence that uses it.
 claim(bad, said, [r'G2 reads'], r'all\s+' + number(held['words']),
       'the held-out draw the G2 rate is read on')

 if would['look_up_in_its_own_cmudict'] + would['predict'] != held['words']:
  bad.append('the lookup share accounts for %d words and the held-out draw is '
             '%d' % (would['look_up_in_its_own_cmudict'] + would['predict'],
                     held['words']))

 # THE STRESS PATTERNS, derived from the two readings of the same words.
 right = held['words'] - held['G1']['words_with_any_phone_wrong']
 counted_wrong = stress['by_system']['G1']['stress_counted'][
     'words_with_any_phone_wrong']
 moved = counted_wrong - held['G1']['words_with_any_phone_wrong']
 claim(bad, said, [r'wrong stress pattern'], number(moved),
       'how many right words have a wrong stress pattern')
 claim(bad, said, [r'wrong stress pattern'], number(right),
       'how many words G1 gets right')

 # THE CORPUS OCCURRENCES.
 corpus = spoken['corpus_words']
 for who in ('G1', 'G2'):
  body = corpus[who]
  if body['phone_edits'] != corpus['G1']['phone_edits']:
   bad.append('the README says both models differ in the same number of '
              'phones and the record gives %d for G1 and %d for %s'
              % (corpus['G1']['phone_edits'], body['phone_edits'], who))
 claim(bad, said, [r'corpus occurrences'], number(corpus['occurrences']),
       'how many corpus occurrences')
 claim(bad, said, [r'corpus occurrences'], number(corpus['G1']['phone_edits']),
       'how many phones differ')
 claim(bad, said, [r'corpus occurrences'],
       number(corpus['G1']['reference_phones']), 'how many phones there are')
 claim(bad, said, [r'corpus occurrences'],
       re.escape('%.4f' % corpus['G1']['phone_error_rate']),
       'the rate over the corpus occurrences')
 many = [w['word'] for w in corpus['per_word'] if len(w['canonical_forms']) > 1]
 if sorted(many) != sorted(corpus['words_the_corpus_gives_more_than_one_form']):
  bad.append('the record lists %s as written more than one way and the '
             'per-word table gives %s' % (
                 corpus['words_the_corpus_gives_more_than_one_form'], many))
 for word in many:
  claim(bad, pronounced, [r'not reducible by any model'], re.escape(word),
        'which word the corpus writes two ways',
        document='pronunciation note')

 # AGREEMENT, including the census of intervals.
 fitted = read('results', 'agreement-2026-12-04', 'agreement.json')

 # THE TWO SPLIT SIZES OF THE AGREEMENT SENTENCE. Nothing bound them, and a
 # plant of 2,000 in "fitted on the 2,000 training ones" passed. The
 # development count is in the record and the training count is the rows of
 # the store less that, so both come back from agreement.json.
 scored = sorted({cell['all']['rows']
                  for version in fitted['versions'].values()
                  for arm in ('R0', 'R1', 'R2')
                  for cell in version[arm].values()})
 if len(scored) != 1:
  bad.append('the agreement record scores %s rows in different cells, so the '
             'sentence cannot name one development count' % (scored,))
 else:
  # WITH THE NOUN, not the digits alone. A figure asked for as digits is
  # satisfied by any quantity of the sentence that shares them: this sentence
  # also says 2,000 resamples, so a plant of 2,001 training rows passed on the
  # strength of the resample count. Presence is not agreement inside one
  # sentence either.
  claim(bad, said, [r'fitted on the'],
        number(fitted['rows'] - scored[0]) + r'\s+training',
        'the training rows the agreement is fitted on')
  claim(bad, said, [r'Agreement, on the'],
        number(scored[0]) + r'\s+development',
        'the development utterances the agreement is read on')
  claim(bad, said, [r'paired speaker bootstrap'],
        number(fitted['resamples']) + r'\s+resamples',
        'the resamples of the paired speaker bootstrap')
 alphas = fitted['alphas']
 claim(bad, said, [r'ridge penalties'], number(len(alphas)),
       'how many penalties')
 claim(bad, said, [r'resamples at seed'], number(fitted['resamples']),
       'how many resamples')
 claim(bad, said, [r'resamples at seed'], number(fitted['seed']), 'the seed')
 claim(bad, said, [r'rows are affected'], number(len(fitted['affected'])),
       'how many rows are affected')
 claim(bad, said, [r'rows are affected'], number(fitted['rows']),
       'how many rows there are')
 claim(bad, said, [r'rows are affected'],
       number(fitted['affected_by_split']['train']),
       'how many affected rows are training rows')
 moves = {'spearman': [], 'pearson': []}
 best, best_rho = None, None
 for alpha in alphas:
  version = fitted['versions'][str(alpha)]
  base = version['R0']['accuracy']['all']
  for arm in ('R1', 'R2'):
   here = version[arm]['accuracy']['all']
   for measure in moves:
    moves[measure].append(here[measure] - base[measure])
  if best_rho is None or base['spearman'] > best_rho:
   best, best_rho = alpha, base['spearman']
 for measure in ('spearman', 'pearson'):
  for value in (min(moves[measure]), max(moves[measure])):
   claim(bad, said, [r'accuracy %s' % measure], re.escape('%+.4f' % value),
         'the %s of the %s move' % ('low end' if value < 0 else 'high end',
                                    measure))
 claim(bad, said, [r'At the best penalty'], re.escape(str(best)),
       'the best penalty')
 for arm in ('R0', 'R1', 'R2'):
  value = fitted['versions'][str(best)][arm]['accuracy']['all']['spearman']
  claim(bad, said, [r'At the best penalty', r'under %s' % arm],
        re.escape('%.4f' % value),
        'Spearman under %s at the best penalty' % arm)
 gap = max(abs(fitted['versions'][str(a)]['R2']['accuracy']['all']['pearson']
               - fitted['versions'][str(a)]['R1']['accuracy']['all']['pearson'])
           for a in alphas)
 claim(bad, said, [r'R2 against R1 by Pearson excludes zero at'],
       re.escape('%.4f' % gap),
       'the largest R2 against R1 difference in Pearson')

 # THE MOVEMENTS THE TABLE HIDES, derived from the record and bound to the
 # sentence that counts them. A table rounded to four places shows a movement
 # of a ten-thousandth as no change, so the count comes from the record and
 # never from the rounded table the reader sees.
 movements, hidden = [], []
 for alpha in alphas:
  version = fitted['versions'][str(alpha)]
  for arm in ('R1', 'R2'):
   for measure in ('accuracy', 'fluency', 'prosody'):
    for kind in ('spearman', 'pearson'):
     moved = version[arm][measure]['all'][kind]
     base = version['R0'][measure]['all'][kind]
     if moved == base:
      continue
     movements.append((arm, measure, kind, moved - base))
     if round(moved, 4) == round(base, 4):
      hidden.append((arm, measure, kind, moved - base, alpha))
 # EVERY SENTENCE OF THE NOTE THAT COUNTS THEM, and there are two: the one
 # that opens the paragraph and the one that closes it. Binding only the
 # first left the second free to disagree with it.
 tally(bad, agreed, [r'(?:movements against R0 the record holds|movements are '
                     r'read from the record)'],
       r'(\d[\d,]*)\s+movements', len(movements),
       'how many movements against R0 the record holds')
 # THE SENTENCE THAT COUNTS THEM IS NOT THE SENTENCE THAT NAMES THEM. The
 # count of the movements the table does show is one sentence further on, so
 # the search for it is a phrase of that sentence and not of the one before.
 tally(bad, agreed, [r'including the two the table gives'],
       r'other\s+(\d[\d,]*)\s+show', len(movements) - len(hidden),
       'how many movements the table does show')
 claim(bad, agreed, [r'invisible in the table'],
       r'%d\s+are invisible' % len(hidden),
       'how many of them the rounding of the table hides', document='agreement note')
 for arm, measure, kind, by, alpha in hidden:
  claim(bad, agreed, [r'invisible in the table'],
        # The arm, the measure and the kind in that order, with the verb
        # of the sentence allowed between them: the note says R2 improves
        # accuracy Spearman, and a pattern of three adjacent words missed it.
        r'%s[^.]{0,40}%s\s+%s' % (arm, measure, kind.capitalize()),
        'the %s %s %s movement the table hides' % (arm, measure, kind),
        several=True, document='agreement note')
  claim(bad, agreed, [r'invisible in the table'], '%.6f' % abs(by),
        'the size of that movement', several=True,
        document='agreement note')

 # THE MAIN RESULT: the resampled intervals of `gains`. The census below is
 # derived from them and required in the sentences that state it: how many
 # intervals there are, how many are exactly zero, how many belong to
 # accuracy, how many exclude zero and which arm pair and measure they are,
 # and that no interval against R0 excludes zero.
 cells = [(alpha, name, cell)
          for alpha in alphas
          for name, cell in fitted['versions'][str(alpha)]['gains'].items()]
 if not cells:
  bad.append('agreement.json carries no gains, so no interval of the main '
             'result is checked and a clean run here would mean nothing')
 # THE CARD SUMMARISES AND THE NOTE COUNTS. How many intervals there are and
 # how many are exactly zero is the agreement note's claim, so the two counts
 # are asked of the note, and the card is asked only what it states itself. A
 # rule that searches a document which does not make the claim passes.
 flat = [cell for _, _, cell in cells]
 claim(bad, agreed, [r'intervals this reading holds'], number(len(flat)),
       'how many intervals there are', document='agreement note')
 claim(bad, agreed, [r'intervals this reading holds'],
       number(sum(1 for c in flat if c['low'] == 0.0 and c['high'] == 0.0)),
       'how many intervals are exactly zero', document='agreement note')
 accuracy = [c for _, n, c in cells if n.split('/')[0] == 'accuracy']
 claim(bad, said, [r'accuracy intervals', r'exclude zero'],
       number(len(accuracy)), 'how many accuracy intervals there are')
 claim(bad, said, [r'accuracy intervals', r'exclude zero'],
       number(sum(1 for c in accuracy if c['excludes_zero'])),
       'how many accuracy intervals exclude zero')
 claim(bad, agreed, [r'by chance when there is nothing to'],
       number(sum(1 for c in accuracy if c['excludes_zero'])),
       'how many accuracy intervals exclude zero', document='agreement note')
 # AND WHICH ONES THEY ARE, because a count says nothing about the arm pair
 # and the measure, which is the whole claim of that sentence.
 excluding = {(n.split('/')[1], n.split('/')[2])
              for _, n, c in cells if c['excludes_zero']}
 if len(excluding) == 1:
  pair, measure = sorted(excluding)[0]
  left, right = pair.split('-')
  claim(bad, said, [r'accuracy intervals', r'exclude zero'],
        r'all\s+%s against %s in\s+%s' % (left, right, measure),
        'which arm pair and measure the intervals that exclude zero are')
  claim(bad, agreed, [r'All 5 are one contrast'],
        r'%s-%s in %s' % (left, right, measure),
        'which contrast the note names', document='agreement note')
 else:
  bad.append('the intervals that exclude zero are %s, so the README cannot '
             'say all of them are one arm pair in one measure'
             % ', '.join('%s in %s' % one for one in sorted(excluding)))
 against_r0 = [c for _, n, c in cells
               if n.split('/')[1] in ('R1-R0', 'R2-R0') and c['excludes_zero']]
 if not any(n.split('/')[1] in ('R1-R0', 'R2-R0') for _, n, _ in cells):
  bad.append('agreement.json carries no interval against R0, so the sentence '
             'that none of them excludes zero is not checked by this run')
 elif against_r0:
  bad.append('the README says no interval of R1 or R2 against R0 excludes '
             'zero and %d of them do' % len(against_r0))
 else:
  claim(bad, said, [r'against R0 excludes zero'],
        r'No interval of R1\s+or R2 against R0 excludes zero',
        'that no interval against R0 excludes zero')
 # THE LIMITS LINE, counted over the penalties of one construct and one
 # measure rather than over every cell, which is what "five of the six
 # penalties" says.
 by_penalty = [fitted['versions'][str(alpha)]['gains']
               .get('accuracy/R2-R1/pearson/all') for alpha in alphas]
 if any(one is None for one in by_penalty):
  bad.append('agreement.json is missing the accuracy R2 against R1 Pearson '
             'interval at one of the %d penalties' % len(alphas))
 else:
  claim(bad, said, [r'R2 against R1 by Pearson excludes zero at'],
        number(sum(1 for one in by_penalty if one['excludes_zero'])),
        'at how many penalties R2 against R1 excludes zero in Pearson')
  claim(bad, said, [r'R2 against R1 by Pearson excludes zero at'],
        number(len(by_penalty)), 'over how many penalties')

 # THE EDITS THAT ARE TRANSCRIPTION AND NOT MODEL ERROR, recounted from the
 # per_word table rather than quoted from the note beside it. The question is
 # the one figure the README states: how many of the edits come from a word
 # the corpus writes in more than one way or writes shorter than the
 # dictionary does. A word with one canonical form and one edit is a model
 # error, and the remainder is what the sentence calls the rest.
 def distance(a, b):
  prev = list(range(len(b) + 1))
  for i in range(1, len(a) + 1):
   cur = [i] + [0] * len(b)
   for j in range(1, len(b) + 1):
    cur[j] = min(prev[j] + 1, cur[j - 1] + 1,
                 prev[j - 1] + (a[i - 1] != b[j - 1]))
   prev = cur
  return prev[len(b)]

 # THE THREE KINDS THE NOTE NAMES, each read off the pair of phone strings:
 # a word the corpus writes in more than one way, a corpus form shorter than
 # the dictionary's, and a final S where the model gives the standard voicing
 # Z of a possessive or plural. Anything else is a disagreement of the model.
 def voicing(model, form):
  return (len(model) == len(form) and model[:-1] == form[:-1]
          and {model[-1], form[-1]} == {'S', 'Z'})

 corpus = spoken['corpus_words']
 edits = transcription = 0
 for word in corpus['per_word']:
  forms = word['canonical_forms']
  for form in forms:
   gap = distance(word['G1'], form['phones']) * form['occurrences']
   edits += gap
   if gap and (len(forms) > 1
               or len(form['phones']) < len(word['G1'])
               or voicing(word['G1'], form['phones'])):
    transcription += gap
 if edits != corpus['G1']['phone_edits']:
  bad.append('the per_word table recounts to %d edits and the rate was '
             'measured over %d, so neither figure is checked here'
             % (edits, corpus['G1']['phone_edits']))
 else:
  tally(bad, said, [r'come from how the corpus'], r'of the\s+(\d+)\s+come',
        edits, 'how many edits there are in all')
  tally(bad, said, [r'come from how the corpus'], r'(\d+)\s+of\s+184',
        edits, 'how many of the 184 phones the models differ in')
  tally(bad, said, [r'come from how the corpus'],
        r'and\s+(\d+)\s+of the \d+ come', transcription,
        'how many edits come from the transcription')
  claim(bad, said, [r'of \d+ phones, which is'],
        re.escape('%.4f' % corpus['G1']['phone_error_rate']),
        'the phone error rate on the corpus words')
  claim(bad, said, [r'of \d+ phones, which is'],
        number(corpus['G1']['reference_phones']),
        'how many reference phones there are')
  claim(bad, said, [r'corpus occurrences'], number(corpus['occurrences']),
        'how many corpus occurrences there are')

 # THE STRESS DIGITS THE SUBSTITUTION DROPS.
 arms = read('results', 'stress-both-arms-2026-12-07.json')
 for arm in ('R1', 'R2'):
  body = arms[arm]
  claim(bad, said, [r'drop the stress digit'], number(body['ah0_phones']),
        'how many AH0 phones %s supplies' % arm)
  claim(bad, said, [r'drop the stress digit'], number(body['phones']),
        'how many phones %s supplies' % arm)

# AND EVERY FIGURE OF THE THREE PUBLISHED NOTES IS DERIVABLE FROM A RECORD
 # HERE. Nothing else in this request reads those notes figure by figure, so
 # without this a reader could meet a figure in a note and find nothing behind
 # it. This is a sieve: it does not know which sentence a figure belongs to,
 # and it refuses a figure no record of this request carries, which is the
 # property that makes the note checkable at all. Its own coverage is measured
 # and printed, because a sieve whose derivable set covers the space passes
 # anything.
 derivable = set()
 for name in ('results/unknown-word-survey.json', 'results/unknown-word-kinds.json',
              'results/other-dictionary-check.json',
              'results/stress-in-the-substitution.json',
              'results/stress-both-arms-2026-12-07.json',
              'results/pronunciation-2026-12-05/pronunciation.json',
              'results/pronunciation-2026-12-05/stress_round.json',
              'results/pronunciation-2026-12-05/g2-lookup-share.json',
              'results/agreement-2026-12-04/agreement.json'):
  def walk(value):
   if isinstance(value, dict):
    for key, sub in value.items():
     walk(key)
     walk(sub)
   elif isinstance(value, (list, tuple)):
    for sub in value:
     walk(sub)
   elif isinstance(value, bool):
    pass
   elif isinstance(value, int):
    derivable.add(str(value))
    derivable.add('{:,}'.format(value))
   elif isinstance(value, float):
    for places in range(1, 11):
     derivable.add('%.*f' % (places, value))
     derivable.add('%+.*f' % (places, value))
    derivable.add(repr(value))
    for scale in (100.0,):
     for places in range(0, 4):
      derivable.add('%.*f' % (places, scale * value))
   elif isinstance(value, str):
    for found in re.findall(r'\d+(?:,\d{3})*(?:\.\d+)?', value):
     derivable.add(found)
  walk(read(*name.split('/')))
 # AND A DIFFERENCE OF TWO CORRELATIONS OF THE SAME CELL. The notes read the
 # moves off the record rather than off the rounded table, which is the right
 # thing to do and puts figures like 0.000042 in the prose: that is R2 against
 # R0 in Spearman at one penalty, derived and not stated anywhere. Only pairs
 # within one penalty, measure and construct are taken, which is what a move
 # of the substitution means.
 fitted_here = read('results', 'agreement-2026-12-04', 'agreement.json')
 for alpha in fitted_here['alphas']:
  cell = fitted_here['versions'][str(alpha)]
  for construct in cell['R0']:
   for over in ('all', 'affected'):
    for measure in ('pearson', 'spearman'):
     values = []
     for arm in ('R0', 'R1', 'R2'):
      body = (cell.get(arm) or {}).get(construct) or {}
      body = body.get(over) or {}
      if measure in body:
       values.append(body[measure])
     for one in values:
      for other in values:
       gap = one - other
       for places in range(1, 9):
        derivable.add('%.*f' % (places, gap))
        derivable.add('%+.*f' % (places, gap))
       derivable.add('%.3e' % gap)

 # A difference, a sum and a share of any two integers of a record is derived
 # from it, which is what the notes do when they say how many moved.
 whole = sorted({int(v) for v in derivable if v.isdigit() and int(v) < 200000})
 # AND WHAT ONE UNIT OF A DENOMINATOR IS WORTH. The note says a single edit
 # over 184 phones moves the rate by 0.0054 and a single word over 39 moves it
 # by 0.0256, which is how it shows the table cannot order the two models. Both
 # are one over a count the record carries.
 for one in whole:
  if one:
   for places in range(1, 7):
    derivable.add('%.*f' % (places, 1.0 / one))
 for one in whole:
  for other in whole:
   if other and one >= other:
    derivable.add(str(one - other))
    if other:
     derivable.add('%.1f' % (100.0 * other / one) if one else '0.0')
     derivable.add('%.2f' % (100.0 * other / one) if one else '0.00')
 # Identifiers, dates, versions and code spans are not figures.
 def figures_of(text):
  text = re.sub(r'`[^`]*`', ' ', text)
  text = re.sub(r'```.*?```', ' ', text, flags=re.S)
  text = re.sub(r'\b\d{1,2}\s+(?:January|February|March|April|May|June|July|'
                r'August|September|October|November|December)\s+\d{4}\b',
                ' ', text)
  text = re.sub(r'\b(?:20|19)\d{2}-\d{2}-\d{2}\b', ' ', text)
  text = re.sub(r'\bv\d+(?:\.\d+)*\b', ' ', text)
  text = re.sub(r'\b\d{1,2}:\d{2}(?::\d{2})?\b', ' ', text)
  return set(re.findall(r'(?<![A-Za-z0-9.,:/-])'
                        r'\d+(?:,\d{3})*(?:\.\d+)?(?:e[-+]?\d+)?'
                        r'(?![A-Za-z0-9/-])', text))
 NAMED = {
  '0.05': 'the level, which is the rule and not a measurement',
  '0.95': 'the level, which is the rule and not a measurement',
  '1.8': 'the chance expectation over the 36 intervals, derived in the note',
  '3': 'the count of PROTOCOL parts not done, which is a fact about the plan',
  # A FIGURE THE NOTE DERIVES RATHER THAN READS, named with what it comes from.
  '0.0109': 'the rate over the 2 edits that are model errors, which the note '
            'derives from the 15 and the 13 beside it',
 }
 # THE SHARE OF THE DICTIONARY THE ALIGNER REFUSED, derived from the record
 # this request publishes, which holds both numbers it needs: the refusals and
 # the entries given.
 pinned = spoken['models']['g1-full.fst']
 derivable.add('%.3f' % (100.0 * pinned['alignment_refused']
                         / spoken['dictionary']['entries']))
 # IN DIGITS, so the figure can be bound. A count written as a word is a
 # count no rule about a number reaches and no reader can hold against a
 # record.
 tally(bad, pronounced, [r'of 126,052 is'],
       r'(\d[\d,]*) of 126,052', pinned['alignment_refused'],
       'the entries the pinned dictionary refused to align')
 tally(bad, pronounced, [r'as examples, so'],
       r'keeps (\d[\d,]*) of the', len(pinned['refused_examples']),
       'how many of the refused entries the record keeps as examples')
 tally(bad, pronounced, [r'as examples, so'],
       r'other (\d[\d,]*)',
       pinned['alignment_refused'] - len(pinned['refused_examples']),
       'how many refused entries the record does not show')
 claim(bad, pronounced, [r'of 126,052 is'],
       re.escape('%.3f per cent'
                 % (100.0 * pinned['alignment_refused']
                    / spoken['dictionary']['entries'])),
       'the share of the dictionary the aligner refused',
       document='pronunciation note')

 # EVERY PERCENTAGE OF THE DERIVED SECTION AGAINST THE ARITHMETIC OF ITS OWN
 # LINE. The sieve accepts 99.5 per cent of one-place figures from 0 to 100,
 # measured below, so a percentage of that shape passing the sieve says
 # nothing. Each line of that section states the figures the percentage comes
 # from, and this does the arithmetic of the line: one less a rate, or one
 # number over another. A line whose arithmetic no form here reaches is named,
 # so the rule cannot pass by failing to parse.
 section = re.search(r'^## Figures derived here$(.*?)(?=^## |\Z)',
                     document('results/pronunciation-2026-12-05/'
                              'PRONUNCIATION-NOTE.md'),
                     re.S | re.M)
 if not section:
  bad.append('the pronunciation note has no "Figures derived here" section, '
             'so its percentages rest on the sieve alone')
 else:
  items = re.findall(r'^- ([\d.]+) per cent\s*(\(.*?)(?=^- |\Z)',
                     section.group(1), re.S | re.M)
  if len(items) < 6:
   bad.append('the derived section of the pronunciation note holds %d '
              'percentage item(s), and fewer than six means this rule is '
              'reading the wrong thing' % len(items))
  for said, why in items:
   flat_line = ' '.join(why.split())
   one_less = re.match(r'\s*\(= 100 x \(1 - ([\d.]+)\)\)', why)
   ratio = re.match(r'\s*\(= 100 x ([\d.]+) / ([\d.]+)\)', why)
   if one_less:
    want = 100.0 * (1.0 - float(one_less.group(1)))
   elif ratio:
    bottom = float(ratio.group(2))
    want = 100.0 * float(ratio.group(1)) / bottom if bottom else None
   else:
    bad.append('the derived item for %s per cent states no arithmetic this '
               'rule can do, so the figure is checked by nothing: %r'
               % (said, flat_line[:90]))
    continue
   places = len(said.split('.')[1]) if '.' in said else 0
   if want is None or ('%.*f' % (places, want)) != said:
    bad.append('the derived item says %s per cent and its own arithmetic '
               'gives %s: %r'
               % (said, 'nothing' if want is None else '%.*f' % (places, want),
                  flat_line[:90]))

 swept, tied, allowed = 0, 0, 0
 # AN ENTRY THAT NO DOCUMENT USES IS A HOLE LEFT OPEN. NAMED excuses a figure
 # from the sweep by hand, so an entry whose figure has gone excuses nothing
 # today and would excuse the same digits written tomorrow for another
 # reason. The 0.0006 of a withdrawn heading was such an entry.
 whole_text = ' '.join(document(one) for one in (
     'README.md', 'results/SURVEY-NOTE.md',
     'results/pronunciation-2026-12-05/PRONUNCIATION-NOTE.md',
     'results/agreement-2026-12-04/AGREEMENT-NOTE.md'))
 for figure, why in sorted(NAMED.items()):
  if figure not in whole_text:
   bad.append('NAMED excuses %s, as %s, and no document of this request '
              'states it, so that entry excuses nothing and would excuse the '
              'same digits written for another reason' % (figure, why))
 for name in ('README.md', 'results/SURVEY-NOTE.md',
              'results/pronunciation-2026-12-05/PRONUNCIATION-NOTE.md',
              'results/agreement-2026-12-04/AGREEMENT-NOTE.md'):
  here = figures_of(document(name))
  for figure in sorted(here):
   swept += 1
   if figure in derivable or figure.replace(',', '') in derivable:
    tied += 1
   elif figure in NAMED:
    allowed += 1
   else:
    bad.append('%s states %s and no record of this request carries it or '
               'derives it, so a reader meets a figure with nothing behind it'
               % (name, figure))
 # THE SIEVE'S OWN COVERAGE. A derivable set wide enough to accept a random
 # figure is not a sieve, and the sums and shares above widen it a long way.
 rng = random.Random(11)
 loose = sum(1 for _ in range(4000)
             if '%.4f' % rng.random() in derivable) / 4000.0
 if loose > 0.05:
  bad.append('%d derivable value(s) accept %.1f per cent of meaningless '
             'four-place figures, so this sweep proves nothing'
             % (len(derivable), 100 * loose))

 # AND PER FORMAT, because four places is the format the sieve is strong at
 # and the documents also write integers, two places and three. One number
 # for all of them says the sieve is strong where it is weak: measured, the
 # integers up to 999 are 99 per cent covered, so an integer in this range
 # passing the sieve means almost nothing, and the reader should be told
 # which figures rest on the sieve and which rest on a rule above.
 by_format = {}
 for label, draw in (
         ('integers up to 999', lambda r: str(r.randrange(1000))),
         ('integers up to 9,999', lambda r: str(r.randrange(10000))),
         ('one place from 0 to 100', lambda r: '%.1f' % (r.random() * 100)),
         ('two places', lambda r: '%.2f' % (r.random() * 100)),
         ('three places', lambda r: '%.3f' % r.random()),
         ('four places', lambda r: '%.4f' % r.random())):
  rng = random.Random(11)
  hits = sum(1 for _ in range(4000) if draw(rng) in derivable)
  by_format[label] = hits / 4000.0

 if not quiet:
  print('figures swept over the README and the three notes: %d, %d tied to a '
        'record, %d allowed by name' % (swept, tied, allowed))
  print('  what the sieve would accept at random, by format: '
        + ', '.join('%s %.1f%%' % (label, 100 * by_format[label])
                    for label in by_format))
  weak = [label for label in by_format if by_format[label] > 0.5]
  if weak:
   print('  the sieve is no check at %s, so a figure of that shape rests on '
         'the rules above and not on the sweep'
         % ' or '.join(weak))
  print('divergences: %d' % len(bad))
  for one in bad:
   print(' -', one)
 return 1 if bad else 0


PLANTS = (
 ('39 references over', '38 references over', 'the coverage count'),
 ('| 0.0653 |', '| 0.0753 |', 'a cell of the pronunciation table'),
 ('13 are names', '12 are names', 'the kinds of the missing words'),
 ('123,455 entries', '123,456 entries', 'the other dictionary'),
 ('0.8168 under R1', '0.8178 under R1', 'a correlation at the best penalty'),
 ('of 79 phones in R1', 'of 78 phones in R1', 'the stress digits of R1'),
 ('answers 6,131', 'answers 6,231', 'the lookup share'),
 ('460 of the 4,622', '461 of the 4,622', 'the stress patterns'),
 # The plants below bind the interval census and the sentences that share a
 # search.
 ('the 108 intervals this reading holds', 'the 107 intervals this reading holds',
  'the interval census',
  'results/agreement-2026-12-04/AGREEMENT-NOTE.md'),
 ('72 are exactly', '70 are exactly', 'how many intervals are exactly zero',
  'results/agreement-2026-12-04/AGREEMENT-NOTE.md'),
 ('nothing to find, and 5\n  do', 'nothing to find, and 4\n  do',
  'how many accuracy intervals exclude zero',
  'results/agreement-2026-12-04/AGREEMENT-NOTE.md'),
 ('13 of the 15 come', '12 of the 15 come', 'the transcription attribution'),
 ('1 of the 500 development', '2 of the 500 development',
  'the affected development references'),
 ('at five of the six penalties', 'at four of the six penalties',
  'at how many penalties R2 against R1 excludes zero'),
 ('by at\n  most 0.0011', 'by at\n  most 0.0021',
  'the largest R2 against R1 difference'),
 ('all R2 against R1 in Pearson', 'all R1 against R0 in Pearson',
  'which arm pair excludes zero'),
 ('R2-R1 in Pearson', 'R2-R1 in Spearman', 'the contrast the note names',
  'results/agreement-2026-12-04/AGREEMENT-NOTE.md'),
 ('The 5 of `henny`', 'The 5 of `hennu`', 'the word the corpus writes two ways',
  'results/pronunciation-2026-12-05/PRONUNCIATION-NOTE.md'),
 ('No interval of R1\nor R2 against R0 excludes zero',
  'One interval of R1\nor R2 against R0 excludes zero',
  'the sentence about the intervals against R0'),
 ('of 184 phones, which is 0.0815', 'of 184 phones, which is 0.0915',
  'the phone error rate on the corpus words'),
 ('and 17 of the 2,500', 'and 18 of the 2,500',
  'the affected test references'),
)


# THE FOLDED RULES, each with the file its plant is written into. The entry
# for the withdrawn claim named README.md and its plant goes into the survey
# note, so the table said one thing and the run did another: the count below
# comes from this table, and the paths are checked against what was planted.
FOLDED = (
 ('results/unknown-word-kinds.json', 'by_kind',
  'a word classified under two kinds'),
 ('results/SURVEY-NOTE.md', 'withdrawn-claim',
  'the withdrawn claim in a document'),
 ('results/SURVEY-NOTE.md', 'untied-figure',
  'a figure of a note that no record carries'),
)


def self_check():
 import shutil
 import tempfile
 from pathlib import Path
 original = README()
 ok = True
 work = tempfile.mkdtemp(prefix='x9-plants-')

 def plant(name, body, why, expect_refusal=True):
  """Write one file of the module into the planted root and run the program."""
  where = Path(work, name)
  where.parent.mkdir(parents=True, exist_ok=True)
  where.write_text(body, encoding='utf-8')
  try:
   refused = main(quiet=True) != 0
  finally:
   where.unlink()
  if refused != expect_refusal:
   print('  FAILED: %s %s' % (why, 'passed' if expect_refusal
                              else 'was refused'))
   return False
  print('  refused when %s was planted' % why)
  return True

 try:
  READING['root'] = work
  for case in PLANTS:
   old, new, why = case[0], case[1], case[2]
   name = case[3] if len(case) > 3 else 'README.md'
   body = Path(HERE, name).read_text(encoding='utf-8')
   if body.count(old) != 1:
    print('  FAILED: %s holds %d copy(ies) of %r, so this plant says '
          'nothing' % (name, body.count(old), old))
    ok = False
    continue
   ok = plant(name, body.replace(old, new), why) and ok
 finally:
  READING.pop('root', None)
  shutil.rmtree(work, ignore_errors=True)
 # THE TWO FOLDED RULES, planted in the files they read rather than in the
 # README, because that is where their defect would live.
 work = tempfile.mkdtemp(prefix='x9-folded-')
 try:
  READING['root'] = work

  planted = []

  def plant(name, body, why):
   planted.append(name)
   where = Path(work, name)
   where.parent.mkdir(parents=True, exist_ok=True)
   where.write_text(body, encoding='utf-8')
   try:
    refused = main(quiet=True) != 0
   finally:
    where.unlink()
   if not refused:
    print('  FAILED: %s passed' % why)
    return False
   print('  refused when %s was planted' % why)
   return True

  body = read('results', 'unknown-word-kinds.json')
  groups = sorted(body['by_kind'])
  body['by_kind'][groups[0]] = list(body['by_kind'][groups[0]]) + [
      body['by_kind'][groups[1]][0]]
  ok = plant('results/unknown-word-kinds.json',
             json.dumps(body, indent=1, sort_keys=True) + '\n',
             'a word classified under two kinds') and ok
  # AND THE SIEVE OVER THE PUBLISHED NOTES, planted with a figure no record of
  # this request carries or derives, which is all it claims to catch.
  before = document('results/SURVEY-NOTE.md')
  ok = plant('results/SURVEY-NOTE.md',
             before + '\nThe rate over those words was 0.4731.\n',
             'a figure no record carries') and ok
  ok = plant('results/SURVEY-NOTE.md',
             before + '\nThe missing items are proper nouns and learner '
                      'errors.\n',
             'the withdrawn claim in a document') and ok
  # AND THE TABLE HAS TO NAME WHAT WAS PLANTED. A census that disagrees with
  # the run is a census of nothing.
  if sorted(planted) != sorted(one[0] for one in FOLDED):
   print('  FAILED: FOLDED names %r and the plants were written into %r'
         % (sorted(one[0] for one in FOLDED), sorted(planted)))
   ok = False
 finally:
  READING.pop('root', None)
  shutil.rmtree(work, ignore_errors=True)
 if main(quiet=True) != 0:
  print('  FAILED: the README as committed does not pass')
  ok = False
 else:
  print('  the README as committed passes')
 print('self-check %s: %d plant(s)' % ('ok' if ok else 'FAILED',
                                      len(PLANTS) + len(FOLDED)))
 return 0 if ok else 1


if __name__ == '__main__':
 if '--self-check' in sys.argv[1:]:
  sys.exit(self_check())
 sys.exit(main())
