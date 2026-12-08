#!/usr/bin/env python3
"""What ignoring the stress digit buys the two G2P systems.

Every rate of this module is read with the stress digit removed from both
sides, because that is what the protocol fixed. That choice is defensible and
it is also unmeasured: a reader cannot tell from the record whether G1 places
stress well, badly, or not at all, and the difference decides whether a
pronunciation this module calls correct is one a listener would accept.

This reads the SAVED held-out model rather than training one, so it measures
the model the record describes and not a fresh one that happens to be built
the same way. It refuses if the model's digest is not the recorded digest.

The held-out draw is reproduced from the same fraction and seed the record
carries, and the program refuses if the draw it rebuilds is not the recorded
size, because a rate over a different sample of words is a different rate.
"""
# THE THIRD-PARTY PACKAGES THIS FILE IMPORTS, and under what. The counting is
# standard library only. A full run reads the pronunciations G1 and G2 already
# wrote to this directory's records, so neither phonetisaurus nor g2p_en is
# imported here and no licence of theirs reaches this file. See AMENDMENT-1.md
# for the licences of the two models.
import argparse
import hashlib
import io
import json
import os
import pathlib
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, MODULE)

import pronounce  # noqa: E402


def digest(path):
 with open(path, 'rb') as handle:
  return hashlib.sha256(handle.read()).hexdigest()


def real_path(written, repo):
 """A recorded path with the <repo> placeholder expanded.

 The recorded paths use <repo>/ for the repository root, so a recorded path
 cannot be opened as it stands and the caller has to say where the repository
 is.
 """
 if written.startswith('<repo>'):
  if repo is None:
   raise SystemExit('the record writes this path as %r and --repo was not '
                    'given, so there is nothing to open' % written)
  return os.path.join(repo, written[len('<repo>/'):])
 return written


def both_rounds(reference, hypothesis):
 """The two rates over one set of (reference, hypothesis) pairs.

 The stress-ignored round strips the digit from both sides, which is what the
 protocol compares. The stress-counted round compares the phones as the
 dictionary and the model write them, so a correct phone with the wrong
 stress is an error.
 """
 ignored = pronounce.rates([(pronounce.bare(r), pronounce.bare(h))
                            for r, h in zip(reference, hypothesis)])
 counted = pronounce.rates(list(zip(reference, hypothesis)))
 return {'stress_ignored': ignored, 'stress_counted': counted,
         'phone_error_rate_the_digit_hides':
             counted['phone_error_rate'] - ignored['phone_error_rate'],
         'word_error_rate_the_digit_hides':
             counted['word_error_rate'] - ignored['word_error_rate']}


def main():
 ap = argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--record', default=os.path.join(HERE, 'pronunciation.json'))
 ap.add_argument('--repo', help='where <repo> in a recorded path points')
 ap.add_argument('--dictionary', help='the pinned cmudict.dict. The record '
                 'stores its NAME and its sha256 and not a path, so this has '
                 'to be given, and it is refused if the digest differs')
 ap.add_argument('--output', default=os.path.join(HERE, 'stress_round.json'))
 ap.add_argument('--skip-g2', action='store_true',
                 help='G1 only. G2 loads the released g2p_en model')
 ap.add_argument('--self-check', action='store_true')
 a = ap.parse_args()

 if a.self_check:
  return self_check()

 record = json.loads(io.open(a.record, encoding='utf-8').read())
 held = record['held_out']

 model = record['models']['g1-held-out.fst']
 path = real_path(model['path'], a.repo)
 if not os.path.exists(path):
  raise SystemExit('the record names the held-out model at %s and it is not '
                   'there, so this cannot measure the model the record '
                   'describes' % path)
 got = digest(path)
 if got != model['sha256']:
  raise SystemExit('the model on disk has sha256 %s and the record says %s, '
                   'so it is not the model the rates were read from'
                   % (got[:16], model['sha256'][:16]))

 # THE DICTIONARY IS THE REFERENCE, so it has to be the recorded one. The
 # record stores the file's name and its sha256 and no path, so a reader has
 # to say where their copy is and this refuses a copy that is not the same
 # file: every rate below is an edit distance against its entries.
  # The default below is where the dictionary sits in the tree this module was
 # written in. The upstream main does not carry speech/resources/text-reference-v1,
 # so a reader of the request will not have it there and passes --dictionary.
 # The refusal below says that rather than failing on an open.
 want = record['dictionary']
 default = os.path.join(MODULE, '..', '..', 'speech', 'resources',
                        'text-reference-v1', want['path'])
 chosen = a.dictionary or os.path.normpath(default)
 if not os.path.exists(chosen):
  raise SystemExit('the record names the dictionary %s with sha256 %s and no '
                   'path. %s does not exist, so pass --dictionary'
                   % (want['path'], want['sha256'][:16], chosen))
 mine = digest(chosen)
 if mine != want['sha256']:
  raise SystemExit('%s has sha256 %s and the record says %s, so it is not the '
                   'dictionary the rates were read against'
                   % (chosen, mine[:16], want['sha256'][:16]))
 dictionary = pronounce.load_dictionary(pathlib.Path(chosen))
 kept, out = pronounce.held_out(dictionary.keys(),
                                fraction=held['fraction'], seed=held['seed'])
 if len(out) != held['words'] or len(kept) != held['trained_on']:
  raise SystemExit('the draw rebuilt from fraction %s and seed %s holds %d '
                   'words over %d trained on, and the record says %d over '
                   '%d, so this is not the sample the rates were read from'
                   % (held['fraction'], held['seed'], len(out), len(kept),
                      held['words'], held['trained_on']))

 report = {'schema_version': 'x9-stress-round-v1',
           'what_this_reads': ('the two G2P systems over the same held-out '
                               'words as the record, once with the stress '
                               'digit removed from both sides, which is what '
                               'the protocol compares, and once with it '
                               'counted'),
           'model_sha256': got,
           'dictionary': {'path': want['path'], 'sha256': mine},
           'held_out_words': len(out), 'trained_on': len(kept),
           'fraction': held['fraction'], 'seed': held['seed'],
           'by_system': {}}

 # THE MODEL IS COPIED SOMEWHERE WITHOUT A SPACE before it is read.
 # phonetisaurus-apply returns nothing at all for a model whose path holds
 # one, and this repository's own root holds one, so reading the model where
 # it sits gave no pronunciation for any of the 6,303 words and the program
 # refused, which is the refusal doing its job. pronounce.py solves this the
 # same way and says why in NO_SPACE_REASON.
 import shutil
 readable = pronounce.readable_dir()
 copied = os.path.join(str(readable), 'g1-held-out.fst')
 shutil.copy(path, copied)
 if digest(copied) != model['sha256']:
  raise SystemExit('the copy of the model is not the model')
 try:
  guessed = pronounce.predict_g1(out, copied)
 except ImportError as missing:
  raise SystemExit('reading the saved model needs the phonetisaurus package '
                   'and it is not installed here: %s. --self-check states the '
                   'properties of the two rounds and needs no package at all.'
                   % missing)
 missing = [w for w in out if w not in guessed]
 if missing:
  raise SystemExit('the saved model returned no pronunciation for %d of the '
                   'held-out words, the first being %s, and the record says '
                   'it returned one for all of them, so this is not the same '
                   'decode' % (len(missing), missing[:3]))
 words = [w for w in out]
 report['by_system']['G1'] = both_rounds([dictionary[w] for w in words],
                                         [guessed[w] for w in words])

 # THE RECORDED RATE HAS TO COME BACK. If the stress-ignored round here does
 # not reproduce the record's own figure, the two are not reading the same
 # thing and the difference between the rounds means nothing.
 recorded = held['G1']['phone_error_rate']
 mine = report['by_system']['G1']['stress_ignored']['phone_error_rate']
 if abs(mine - recorded) > 1e-12:
  raise SystemExit('the stress-ignored rate here is %.12f and the record says '
                   '%.12f, so this is not reading the record\'s pairs'
                   % (mine, recorded))

 # G2 TOO, with the record's own caveat carried over: 6,131 of its 6,303
 # held-out answers come from its lookup table, so its held-out rate is not
 # comparable to G1's and the record says so. The stress question is still
 # worth asking of it: a system that places stress badly and a system that
 # places it well read the same under the protocol's comparison.
 if not a.skip_g2:
  try:
   g2 = pronounce.predict_g2(out)
  except ImportError as missing:
   raise SystemExit('reading G2 needs the g2p_en package and it is not '
                    'installed here: %s. Pass --skip-g2 for G1 alone.'
                    % missing)
  have = [w for w in words if g2.get(w)]
  report['by_system']['G2'] = both_rounds([dictionary[w] for w in have],
                                          [g2[w] for w in have])
  # THE CAVEAT OF THE RECORD THIS READS, not a second wording of it. The
  # share answered by lookup is measured, and two wordings of one caveat is
  # one of them going stale.
  report['by_system']['G2']['caveat'] = (
      'descriptive, as in the record this reads. g2p_en answers 6,131 of the '
      '6,303 held-out words by lookup, see g2-lookup-share.json')
  recorded_g2 = held.get('G2', {}).get('phone_error_rate')
  mine_g2 = report['by_system']['G2']['stress_ignored']['phone_error_rate']
  if recorded_g2 is not None and abs(mine_g2 - recorded_g2) > 1e-12:
   raise SystemExit('the stress-ignored G2 rate here is %.12f and the record '
                    'says %.12f, so this is not reading the record\'s pairs'
                    % (mine_g2, recorded_g2))

 io.open(a.output, 'w', encoding='utf-8').write(
     json.dumps(report, indent=1, sort_keys=True) + '\n')
 g1 = report['by_system']['G1']
 print('G1 over %d held-out words, model sha256 %s'
       % (len(words), got[:12]))
 print(' stress ignored  PER %.4f  WER %.4f'
       % (g1['stress_ignored']['phone_error_rate'],
          g1['stress_ignored']['word_error_rate']))
 print(' stress counted  PER %.4f  WER %.4f'
       % (g1['stress_counted']['phone_error_rate'],
          g1['stress_counted']['word_error_rate']))
 print(' the digit hides PER %+.4f  WER %+.4f'
       % (g1['phone_error_rate_the_digit_hides'],
          g1['word_error_rate_the_digit_hides']))
 g2r = report['by_system'].get('G2')
 if g2r:
  print('G2 over %d of them, descriptive and not comparable to G1'
        % g2r['stress_ignored']['words'])
  print(' stress ignored  PER %.4f  WER %.4f'
        % (g2r['stress_ignored']['phone_error_rate'],
           g2r['stress_ignored']['word_error_rate']))
  print(' stress counted  PER %.4f  WER %.4f'
        % (g2r['stress_counted']['phone_error_rate'],
           g2r['stress_counted']['word_error_rate']))
  print(' the digit hides PER %+.4f  WER %+.4f'
        % (g2r['phone_error_rate_the_digit_hides'],
           g2r['word_error_rate_the_digit_hides']))
 print('written: %s' % a.output)
 return 0


def self_check():
 """Properties of both_rounds, each shown able to fail."""
 said = []

 def case(text):
  said.append(text)
  print(' %d. %s' % (len(said), text))

 # A hypothesis identical to the reference is right in both rounds.
 same = both_rounds([['AA1', 'B']], [['AA1', 'B']])
 assert same['stress_ignored']['phone_error_rate'] == 0.0, same
 assert same['stress_counted']['phone_error_rate'] == 0.0, same
 assert same['phone_error_rate_the_digit_hides'] == 0.0, same
 case('an exact pronunciation is right in both rounds and the digit hides '
      'nothing')

 # ONLY the stress differs: the ignored round is perfect and the counted one
 # is wrong on every phone that carries a digit. This is the case the whole
 # program exists for, and if it did not separate the two the difference
 # would always read zero.
 stress = both_rounds([['AA1', 'B', 'IY2']], [['AA0', 'B', 'IY0']])
 assert stress['stress_ignored']['phone_error_rate'] == 0.0, stress
 assert stress['stress_counted']['phone_edits'] == 2, stress
 assert stress['stress_counted']['word_error_rate'] == 1.0, stress
 assert stress['phone_error_rate_the_digit_hides'] > 0, stress
 case('a pronunciation whose phones are all right and whose stress is all '
      'wrong reads 0.0000 ignored and %.4f counted, so the difference is the '
      'digit and nothing else'
      % stress['stress_counted']['phone_error_rate'])

 # A wrong phone is wrong in both rounds, so the difference is not just a
 # second copy of the error rate.
 wrong = both_rounds([['AA1', 'B']], [['AA1', 'D']])
 assert wrong['stress_ignored']['phone_edits'] == 1, wrong
 assert wrong['stress_counted']['phone_edits'] == 1, wrong
 assert wrong['phone_error_rate_the_digit_hides'] == 0.0, wrong
 case('a wrong phone is wrong in both rounds, so the difference reports the '
      'digit and not the error rate over again')

 # The counted round can never be better than the ignored one: stripping a
 # digit can only merge two symbols into one and never split them.
 for reference, hypothesis in ((['EY1'], ['EY2']), (['K', 'AE1'], ['K', 'AE0']),
                               (['OW0', 'N'], ['OW1', 'M'])):
  both = both_rounds([reference], [hypothesis])
  assert (both['stress_counted']['phone_error_rate']
          >= both['stress_ignored']['phone_error_rate']), (reference, both)
 case('over three pairs the counted round is never better than the ignored '
      'one, which is what stripping a symbol can do and all it can do')

 print('self-check ok: %d cases' % len(said))
 return 0


if __name__ == '__main__':
 raise SystemExit(main())
