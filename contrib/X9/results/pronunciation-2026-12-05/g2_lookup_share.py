#!/usr/bin/env python3
"""How much of the G2 held-out rate is a dictionary lookup rather than a prediction.

THE DEFECT THIS MEASURES. g2p_en does not predict every word it is given. Its
`__call__` checks a homograph table, then the NLTK `cmudict` corpus it
downloads on first use, and only calls `predict` for what is left:

    elif word in self.cmu:  # lookup CMU dict
        pron = self.cmu[word][0]
    else: # predict for oov
        pron = self.predict(word)

The held-out split of this module draws 5 per cent of the PINNED dictionary.
Nothing stops those words from being in the dictionary g2p_en reads, and the
note recorded the risk as a caveat without measuring it. So the published G2
rate of 0.0084 is mostly the rate at which one copy of CMUdict agrees with
another.

WHAT THIS PROGRAM DOES. It rebuilds the same held-out draw from the same
dictionary and the same seed, asks g2p_en which of those words it would look
up, and reports both models on the words that are left, which are the only
ones where g2p_en predicts anything. It reads the G1 model rather than
training one, so it does not repeat the expensive half of the run.

The G1 model path must hold no space: phonetisaurus-apply returns nothing for
a model whose path does, silently, which is the reason the main run copies the
model to a temporary directory first.
"""
# THE THIRD-PARTY PACKAGES THIS FILE IMPORTS, and under what. It imports
# g2p_en 2.1.0, which is Apache 2.0 and requires distance 0.1.3, whose licence
# file is the GNU General Public License version 2, and nltk with its cmudict
# corpus. Nothing of any of them is
# copied into this repository and none is a project dependency: this file
# reads them only when it is run in full, and its --self-check does not. See
# AMENDMENT-1.md for how that was read and check_licences.py for the claim
# against the installed packages.
import argparse, hashlib, importlib.util, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 42
HELD_OUT_FRACTION = 0.05


def load_pronounce():
 """The module's own definitions, so this agrees with it by construction."""
 path = HERE.parent.parent / 'pronounce.py'
 spec = importlib.util.spec_from_file_location('x9_pronounce', path)
 module = importlib.util.module_from_spec(spec)
 spec.loader.exec_module(module)
 return module


def arpabet_only(reference, where):
 """Refuses a reference whose phones are not phones.

 THE DEFECT THIS WOULD HAVE CAUGHT. This program used to read the dictionary
 with a loader of its own, whose docstring said it did what the release does.
 It did not: the release drops everything after a # on a line and that loader
 kept it, so the 16 words of the pinned dictionary whose line carries a
 comment got the comment words as reference phones. One of them, tubbercurry,
 falls in the held-out draw and among the words g2p_en predicts, and three
 comment words counted as three reference phones it had to get right. The
 loader is the release function now, and this refuses the shape anyway,
 because the next loader to be written by hand will be written by hand.
 """
 bad = []
 for word, phones in reference.items():
  for phone in phones:
   if not phone.isupper() and not phone.isdigit():
    bad.append((word, phone))
   elif not all(c.isalnum() for c in phone):
    bad.append((word, phone))
 if bad:
  raise SystemExit('%s gives %d phones that are not ARPAbet symbols, the '
                   'first being %r for %r. A dictionary comment read as a '
                   'phone is a reference phone the model has to get right'
                   % (where, len(bad), bad[0][1], bad[0][0]))
 return reference


def rates(words, reference, predict, bare, edit_distance):
 edits = phones = wrong = 0
 for word in words:
  want = bare(reference[word])
  got = bare(predict(word))
  one = edit_distance(want, got)
  edits += one
  phones += len(want)
  wrong += 1 if one else 0
 return {'phone_edits': edits, 'reference_phones': phones,
         'phone_error_rate': edits / phones, 'words': len(words),
         'words_with_any_phone_wrong': wrong,
         'word_error_rate': wrong / len(words)}


def self_check(module):
 """Five properties. Four plant a failing input and the first does not.

 The first asks whether a string is in g2p_en.G2p.__call__, which there is
 nothing to plant against: a version without the lookup branch is a
 different package and this reports that rather than simulating it. The
 other four each run a case that must be refused: a different seed, a model
 that drops a phone, a stress digit, and a dictionary line that is a
 comment. The docstring said each of the five was shown able to fail.
 """
 ok = True
 print('the lookup branch of g2p_en is there to find')
 import inspect
 import g2p_en
 source = inspect.getsource(g2p_en.G2p.__call__)
 for wanted in ('in self.cmu', 'self.predict(word)', 'homograph2features'):
  if wanted not in source:
   print('  FAILED: %r is not in g2p_en.G2p.__call__, so this version does '
         'not decide the way this program assumes' % wanted)
   ok = False
 if ok:
  print('  g2p_en %s checks a homograph table, then its own CMUdict, and '
        'predicts only what is left' % g2p_en.__dict__.get('__version__', ''))

 print('the draw is the module\'s own draw')
 words = ['w%04d' % i for i in range(1000)]
 kept, out = module.held_out(words)
 again_kept, again_out = module.held_out(words)
 if out != again_out:
  print('  FAILED: the draw moved between two calls of one seed')
  ok = False
 if sorted(kept + out) != sorted(words) or set(kept) & set(out):
  print('  FAILED: the draw is not a partition')
  ok = False
 other = module.held_out(words, seed=SEED + 1)[1]
 if other == out:
  print('  FAILED: a different seed gave the same draw, so the seed does '
        'nothing')
  ok = False
 else:
  print('  %d of %d held out, the same every call, and a different seed '
        'gives a different draw' % (len(out), len(words)))

 print('the rate is zero against the reference and not zero against a change')
 reference = {'a': ['AH0', 'T'], 'b': ['K', 'AE1', 'T']}
 perfect = rates(['a', 'b'], reference, lambda w: reference[w],
                 module.bare, module.edit_distance)
 if perfect['phone_error_rate'] != 0.0:
  print('  FAILED: a model that returns the reference reads %r' % perfect)
  ok = False
 moved = rates(['a', 'b'], reference, lambda w: reference[w][:-1],
               module.bare, module.edit_distance)
 if moved['phone_error_rate'] <= 0.0:
  print('  FAILED: a model that drops a phone reads %r' % moved)
  ok = False
 else:
  print('  the reference reads 0.0000 and dropping one phone reads %.4f'
        % moved['phone_error_rate'])

 print('the stress digit goes and the phone stays')
 if module.bare(['AH0', 'ER1', 'T']) != ['AH', 'ER', 'T']:
  print('  FAILED: bare() gave %r' % module.bare(['AH0', 'ER1', 'T']))
  ok = False
 else:
  print('  bare([\'AH0\', \'ER1\', \'T\']) is [\'AH\', \'ER\', \'T\']')

 print('the loader is the release function and a comment is not a phone')
 if not module.load_dictionary.__module__.endswith('text_reference'):
  print('  FAILED: load_dictionary comes from %r, so this is not the '
        'release function' % module.load_dictionary.__module__)
  ok = False
 import tempfile
 with tempfile.TemporaryDirectory() as room:
  planted = Path(room) / 'planted.dict'
  planted.write_text('alpha AE1 L F AH0 # place, greek\n'
                     'alpha(2) AE1 L F AA0\n'
                     'beta B EY1 T AH0\n', encoding='utf-8')
  read = module.load_dictionary(planted)
  if sorted(read) != ['alpha', 'beta'] or read['alpha'] != ['AE1', 'L', 'F', 'AH0']:
   print('  FAILED: the release loader read the planted line as %r' % read)
   ok = False
  by_hand = {}
  for line in planted.read_text(encoding='utf-8').splitlines():
   parts = line.split()
   if parts and '(' not in parts[0]:
    by_hand.setdefault(parts[0], parts[1:])
  try:
   arpabet_only(by_hand, 'a loader that keeps the comment')
  except SystemExit as refused:
   print('  the comment is gone, and the shape check refuses a loader that '
         'keeps it: %s' % str(refused).split('.')[0])
  else:
   print('  FAILED: the shape check passed a reference holding %r'
         % by_hand['alpha'])
   ok = False

 print('self-check ' + ('ok' if ok else 'FAILED'))
 return 0 if ok else 1


def nltk_identity():
 """The NLTK cmudict copy this run read, by digest, or why it could not be."""
 try:
  import nltk
 except ImportError as missing:
  return {'read': False, 'why': 'the nltk package is not here: %s' % missing}
 try:
  found = nltk.data.find('corpora/cmudict/cmudict')
 except Exception as missing:                       # noqa: BLE001
  return {'read': False, 'why': 'the cmudict corpus is not here: %s' % missing}
 blob = Path(str(found)).read_bytes()
 return {'read': True, 'name': Path(str(found)).name,
         'sha256': hashlib.sha256(blob).hexdigest(),
         'what': 'the copy of cmudict the NLTK data directory holds, which is '
                 'what g2p_en reads and what this module does not pin'}


def main():
 ap = argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--dictionary', type=Path, help='the pinned cmudict.dict')
 ap.add_argument('--g1-model', type=Path,
                 help='g1-held-out.fst, at a path holding no space')
 ap.add_argument('--output', type=Path, default=HERE / 'g2-lookup-share.json')
 ap.add_argument('--self-check', action='store_true')
 args = ap.parse_args()
 module = load_pronounce()
 if args.self_check:
  return self_check(module)
 if not args.dictionary or not args.g1_model:
  ap.error('--dictionary and --g1-model are both needed')
 if ' ' in str(args.g1_model):
  ap.error('the G1 model path holds a space and phonetisaurus-apply returns '
           'nothing for one, silently: copy the model elsewhere first')

 # The release's own loader, not a copy of it. A copy of it is what this
 # program had, and it disagreed with the release on 16 words.
 reference = arpabet_only(module.load_dictionary(args.dictionary),
                          'the pinned dictionary')
 digest = hashlib.sha256(args.dictionary.read_bytes()).hexdigest()
 kept, drawn = module.held_out(sorted(reference))
 import g2p_en
 g2p = g2p_en.G2p()
 looked_up = [w for w in drawn if w in g2p.cmu]
 homographs = [w for w in drawn if w in g2p.homograph2features]
 predicted = sorted(set(drawn) - set(looked_up) - set(homographs))
 if not predicted:
  raise SystemExit('g2p_en would look up every one of the %d held-out words, '
                   'so its rate carries no prediction at all' % len(drawn))

 from_g1 = module.predict_g1(predicted, str(args.g1_model))
 absent = [w for w in predicted if w not in from_g1]
 if absent:
  raise SystemExit('the G1 model returned nothing for %d of the %d words, '
                   'the first being %r, which is what a model path holding a '
                   'space does' % (len(absent), len(predicted), absent[0]))

 def from_g2(word):
  # THE SAME RULE AS THE MODULE'S OWN READER, and from the same place. This
  # had its own copy of the filter, which kept every token that was neither a
  # space nor an apostrophe, so anything else g2p_en returned would have
  # become a phone the model was credited or charged for. The pattern is
  # pronounce.py's and a token that does not match it is refused here too.
  kept = []
  for token in g2p(word):
   if not token.strip() or token == "'":
    continue
   if not module.ARPABET.match(token):
    raise SystemExit('g2p_en returned %r for %r, which is neither an ARPAbet '
                     'symbol nor a token this drops, so it would be counted '
                     'as a phone' % (token, word))
   kept.append(token)
  if not kept:
   raise SystemExit('g2p_en returned no phone at all for %r' % word)
  return kept

 report = {
     'schema_version': 1,
     'what_this_is': 'the share of the G2 held-out rate that is a lookup in '
                     'the NLTK cmudict corpus g2p_en downloads on first use, '
                     'and both models read on '
                     'the words it actually predicts',
     'dictionary': {'path': args.dictionary.name, 'sha256': digest,
                    'distinct_words': len(reference),
                    'read_by': 'pronunciation.text_reference.load_dictionary, '
                               'the release function itself'},
     # THE OTHER DICTIONARY'S DIGEST, in the record that depends on it. The
     # note said another record holds the digest of the copy these figures
     # were read against. That record was written a day later by a different
     # program, and this one carried no digest of the NLTK copy at all, so
     # nothing tied the figures to the data they came from.
     'nltk_cmudict': nltk_identity(),
     'g1_model': {'path': args.g1_model.name,
                  'sha256': hashlib.sha256(args.g1_model.read_bytes()).hexdigest()},
     'draw': {'seed': SEED, 'fraction': HELD_OUT_FRACTION,
              'held_out': len(drawn), 'trained_on': len(kept)},
     'g2p_en_would': {
         'look_up_in_its_own_cmudict': len(looked_up),
         'resolve_as_a_homograph': len(homographs),
         'predict': len(predicted),
         'share_it_looks_up': len(looked_up) / len(drawn),
         'share_it_predicts': len(predicted) / len(drawn),
     },
     'on_the_words_it_predicts': {
         'G1': rates(predicted, reference, lambda w: from_g1[w],
                     module.bare, module.edit_distance),
         'G2': rates(predicted, reference, from_g2,
                     module.bare, module.edit_distance),
     },
 }
 pair = report['on_the_words_it_predicts']
 report['on_the_words_it_predicts']['G2_rate_over_G1_rate'] = (
     pair['G2']['phone_error_rate'] / pair['G1']['phone_error_rate'])
 args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n',
                        encoding='utf-8')
 # THE LOG IS THIS PROGRAM'S OUTPUT AND NOTHING ELSE. It used to open with
 # five lines of prose about what the reference comes from and close with a
 # paragraph about a repeat, both written by hand into a file named .log. A
 # reader cannot tell written text from printed text in such a file, so the
 # prose is in PRONUNCIATION-NOTE.md now and what identifies this run is
 # printed: the clock read here rather than stated, and the digest of each
 # input, which is what a figure of this run can be checked against.
 # THE WORD sha256 BESIDE THE HEX, because a bare sixteen characters of hex
 # says nothing about what the digits are. The word says it, and then the
 # label makes it a digest of a file they can run sha256sum on.
 print('read at %s, from the dictionary sha256 %s and the G1 model sha256 %s'
       % (time.strftime('%H:%M:%S'),
          report['dictionary']['sha256'][:16],
          report['g1_model']['sha256'][:16]))
 print('g2p_en would look up %d of the %d held-out words, %.1f per cent, and '
       'predict %d' % (len(looked_up), len(drawn),
                       100.0 * len(looked_up) / len(drawn), len(predicted)))
 for name in ('G1', 'G2'):
  one = pair[name]
  print('%s on those %d: phone error rate %.4f, word error rate %.4f'
        % (name, one['words'], one['phone_error_rate'],
           one['word_error_rate']))
 print('written: %s' % args.output)
 return 0


if __name__ == '__main__':
 sys.exit(main())
