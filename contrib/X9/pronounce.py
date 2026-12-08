"""X9. The two grapheme to phoneme models, and how good their pronunciations are.

The score-blind half of X9, which is the "Pronunciation accuracy" section of
PROTOCOL.md. No head is fitted here and no utterance is scored, so nothing in
this file can move a reported correlation. The agreement half, which refits the
released heads on R0, R1 and R2, is a separate run and a separate file.

THE THIRD-PARTY PACKAGES THIS FILE IMPORTS, and under what. g2p_en 2.1.0 is
Apache 2.0 and requires distance 0.1.3, whose licence file is the GNU General
Public License version 2, and nltk with its cmudict corpus. Nothing of any of
them is copied into this repository and none is a dependency of the release.

G1 is Phonetisaurus, the primary model the protocol fixes. Two G1 models are
trained. One sees the whole pinned dictionary and is the model an application
would carry. The other sees 95 per cent of it, drawn uniformly with seed 42, and
is the only one whose held-out rates mean anything, because a model asked about
a word it was trained on is being asked nothing.

G2 is g2p_en, used as distributed, and the protocol already says how to read
it: 6,131 of the 6,303 held-out words it answers come from its own lookup
table rather than from its model, measured by `g2_lookup_share.py`, so a
held-out word it gets right is usually a word it holds. Its rates are
descriptive and it replaces G1 only if G1 fails technically, which would need
a dated amendment.

The words of SpeechOcean762 that fall outside the dictionary are compared
against the canonical phones the corpus distributes, with the position markers
and the stress removed. Of those 26 words, 13 are proper names or
possessives and 4 are misspellings, so what this measures is partly how the
corpus chose to transcribe a misspelling, and the note says so rather than
reading the rate as accuracy.

The tokenizer is the release's own, copied from `speech/pronunciation/text_reference.py`
because the word list it builds is not returned by its function, only the count.
A copy that drifts is worse than no copy, so `check_tokenizer` holds the copy
against the release on every reference of all three partitions and refuses a
single disagreement.
"""
import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'speech')]

from pronunciation.text_reference import load_dictionary, text_to_phones   # noqa: E402

HELD_OUT_FRACTION = 0.05
SEED = 42
# The copy of the release tokenizer. Held against the release by check_tokenizer.
WORD_PATTERN = r"[a-z]+(?:'[a-z]+)*|[^\W_]+"
# The markers the corpus puts on its canonical phones: begin, inside, end and a
# word that is one phone. The protocol says to remove them and the stress.
POSITION_MARKERS = ('_B', '_I', '_E', '_S')
# An ARPAbet symbol, with the stress digit g2p_en puts on a vowel. Anything
# else that comes back from a generator is refused rather than kept as a
# phone or dropped without a count.
ARPABET = re.compile(r'^[A-Z]+[0-2]?$')
# phonetisaurus-apply cannot read a model whose path holds a space. It does not
# say so: predict returns an empty result and the caller sees a model that
# decodes nothing. Measured with one lexicon of 3,000 words and one
# model trained twice, the only difference being the directory:
#
#     /tmp/.../g2p-nospace/m.fst        trains, and predict returns 3 of 3
#     /tmp/.../g2p with a space/m.fst   trains, and predict returns 0 of 3
#
# This was first hit under a path holding a space, so
# every model is trained and read under a directory without one and copied to
# the output afterwards for the record.
NO_SPACE_REASON = ('phonetisaurus-apply returns nothing for a model whose path '
                   'holds a space, without saying so')


def refuse_repeated(rows):
 """A recording that arrives twice would have its words counted twice.

 `survey.py` has refused this since it was written, and this file did not, which
 is how the first run of 5 December 2026 came to report 44 occurrences of the
 corpus words when there are 39. Three manifests were passed, `train`, `validate`
 and `test`, and the twenty rows of `validate` are all inside `train`, so 5,020
 references held 5,000 distinct ids. Five of the twenty carry a word outside the
 pinned dictionary, `balt`, `liya`, `dora's`, `hadi` and `deeps`, and each was
 measured twice. Both error rates of the corpus-word table were wrong.

 Knowing which manifests to pass is not a guard. The guard is here.
 """
 seen = Counter(r['recording_id'] for r in rows)
 repeated = [k for k, v in seen.items() if v > 1]
 if repeated:
  raise ValueError(f'{len(repeated)} recording id(s) appear in more than one '
                   f'manifest, for example {repeated[:3]}, so every word of those '
                   f'references would be counted once per appearance. Pass each '
                   f'partition once')


def sha256(path):
 digest = hashlib.sha256()
 with open(path, 'rb') as handle:
  for block in iter(lambda: handle.read(1 << 20), b''):
   digest.update(block)
 return digest.hexdigest()


def words_of(text):
 """The release tokenization, as a list. The release returns only the count."""
 normalized = unicodedata.normalize('NFKC', text).replace('’', "'").lower()
 return re.findall(WORD_PATTERN, normalized)


def check_tokenizer(rows, dictionary):
 """Refuses one disagreement between the copied tokenizer and the release.

 The copy exists because the release function returns the number of words and
 not the words. Every reference of every partition goes through both, and both
 the count and the unknown words have to agree, because the index of a word is
 what lines a generated pronunciation up with the canonical phones of the
 corpus. A tokenizer that splits one reference differently would compare a
 pronunciation against the phones of another word and report a rate.
 """
 for row in rows:
  mine = words_of(row['reference_text'])
  _, status = text_to_phones(row['reference_text'], dictionary)
  unknown = [w for w in mine if w not in dictionary]
  if len(mine) != status['words'] or unknown != list(status['unknown_words']):
   raise ValueError(
       f"the copied tokenizer and the release disagree on {row['recording_id']}: "
       f"{len(mine)} words against {status['words']} and unknown {unknown} "
       f"against {list(status['unknown_words'])}. The text is "
       f"{row['reference_text']!r}")
 return len(rows)


def bare(phones):
 """ARPAbet without the stress digit, which is what the protocol compares."""
 return [re.sub(r'\d+$', '', p) for p in phones]


def unmarked(phones):
 """Corpus canonical phones without the position marker and without stress."""
 out = []
 for phone in phones:
  for marker in POSITION_MARKERS:
   if phone.endswith(marker):
    phone = phone[:-len(marker)]
    break
  out.append(phone)
 return bare(out)


def edit_distance(a, b):
 """Levenshtein over two phone sequences."""
 previous = list(range(len(b) + 1))
 for i, left in enumerate(a, 1):
  current = [i]
  for j, right in enumerate(b, 1):
   current.append(min(previous[j] + 1, current[j - 1] + 1,
                      previous[j - 1] + (left != right)))
  previous = current
 return previous[-1]


def rates(pairs):
 """Phone error rate and word error rate over (reference, hypothesis) pairs.

 The phone rate is the total edit distance over the total reference phone
 count, which is the corpus-level rate and not the mean of per-word rates. The
 two differ and the protocol asks for the first. The word rate is the share of
 words with any phone wrong.
 """
 if not pairs:
  raise ValueError('no pairs to score, and a rate over nothing is not zero')
 distance = sum(edit_distance(r, h) for r, h in pairs)
 reference_phones = sum(len(r) for r, _ in pairs)
 if not reference_phones:
  raise ValueError('the references hold no phones')
 wrong = sum(1 for r, h in pairs if r != h)
 return {'phone_error_rate': distance / reference_phones,
         'word_error_rate': wrong / len(pairs),
         'words': len(pairs), 'reference_phones': reference_phones,
         'phone_edits': distance, 'words_with_any_phone_wrong': wrong}


def held_out(words, fraction=HELD_OUT_FRACTION, seed=SEED):
 """A uniform draw of the dictionary words, as the protocol fixes it."""
 import numpy as np
 ordered = sorted(words)
 rng = np.random.default_rng(seed)
 size = int(round(len(ordered) * fraction))
 if not 0 < size < len(ordered):
  raise ValueError(f'a {fraction} draw of {len(ordered)} words is {size} words')
 picked = set(rng.choice(len(ordered), size=size, replace=False).tolist())
 return ([w for i, w in enumerate(ordered) if i not in picked],
         [w for i, w in enumerate(ordered) if i in picked])


def readable_dir():
 """A directory phonetisaurus-apply can read a model out of."""
 import tempfile
 made = Path(tempfile.mkdtemp(prefix='x9-g2p-'))
 if ' ' in str(made):
  raise ValueError(f'the temporary directory {made} holds a space, and '
                   f'{NO_SPACE_REASON}. Set TMPDIR to a path without one')
 return made


def train_model(lexicon, model_path, readable):
 """One Phonetisaurus model, with the entries its aligner dropped counted.

 The aligner refuses some entries of the pinned dictionary and says so on the
 inherited file descriptors of the process, not through its Python caller. On
 this dictionary it refuses entries like 'w . s' and 'x m l', which are
 abbreviations whose letters and phones it cannot line up. A model trained on
 fewer words than it was given is a different model, so the count belongs in
 the report rather than in whatever terminal the run happened to use.

 The redirection is at the file-descriptor level because the binaries write to
 fd 1 and fd 2 directly, which contextlib.redirect_stdout does not reach.
 """
 import os
 import shutil
 import tempfile
 # THE GUARD BEFORE THE IMPORT. The import came first, so on a machine without
 # phonetisaurus a reader got an ImportError traceback from inside this
 # function instead of either message that would help them, and --self-check
 # exited 1 without saying which package it wanted.
 if ' ' in str(readable):
  raise ValueError(f'{readable} holds a space, and {NO_SPACE_REASON}')
 try:
  import phonetisaurus
 except ImportError as missing:
  raise SystemExit(
      'this needs the phonetisaurus package and it is not installed here: %s. '
      'The commands of this module that read no model run without it, and the '
      'README says which those are.' % missing)
 working = Path(readable) / Path(model_path).name
 with tempfile.TemporaryFile('w+') as sink:
  saved = os.dup(1), os.dup(2)
  try:
   os.dup2(sink.fileno(), 1)
   os.dup2(sink.fileno(), 2)
   phonetisaurus.train({w: [list(p)] for w, p in lexicon.items()}, working,
                       env=phonetisaurus.guess_environment())
  finally:
   os.dup2(saved[0], 1)
   os.dup2(saved[1], 2)
   os.close(saved[0])
   os.close(saved[1])
  sink.seek(0)
  spoken = sink.read()
 refused = [line.split(':', 1)[1].strip()
            for line in spoken.splitlines() if line.startswith('Alignment failed:')]
 if not working.exists():
  raise ValueError(f'the trainer left no model at {working}. Its output was:\n'
                   + spoken[-2000:])
 # The copy is for the record. The one that gets read is the one in `readable`.
 Path(model_path).parent.mkdir(parents=True, exist_ok=True)
 shutil.copy2(working, model_path)
 return {'path': str(model_path), 'read_from': str(working),
         'given': len(lexicon), 'alignment_refused': len(refused),
         'trained_on': len(lexicon) - len(refused),
         'refused_examples': sorted(refused)[:12]}


def predict_g1(words, model_path):
 import phonetisaurus
 out = {}
 for word, phones in phonetisaurus.predict(
         list(words), model_path, env=phonetisaurus.guess_environment()):
  out.setdefault(word, list(phones))
 return out


def predict_g2(words, dropped=None):
 """g2p_en as distributed. It returns stress digits and spaces for word gaps.

 WHAT IS DROPPED, AND WHY IT IS COUNTED RATHER THAN FILTERED. g2p_en returns a
 space where it reads a word gap and an apostrophe inside a possessive, and
 neither is a phone. The filter here used to keep everything else, which means
 a token that is neither a phone nor one of those two became a phone: the
 word would read as a different pronunciation, the edit distance would count
 the junk as a phone the model had to get right, and nothing would say so. A
 hyphenated word is the obvious candidate, and the 172 that go through here
 are the held-out words g2p_en predicts rather than looks up, not 172
 hyphenated words.

 On the inputs measured before this guard was written, the 172 held-out words
 g2p_en predicts and the 26 corpus words outside the dictionary, no token was
 of a third kind, so no figure of this module moves. The guard is for the next
 input, not for these.

 Pass a dict as `dropped` to receive the counts by kind.
 """
 from g2p_en import G2p
 g2p = G2p()
 out = {}
 counts = {'a space between words': 0, 'an apostrophe': 0}
 for word in words:
  kept = []
  for token in g2p(word):
   if not token.strip():
    counts['a space between words'] += 1
   elif token == "'":
    counts['an apostrophe'] += 1
   elif ARPABET.match(token):
    kept.append(token)
   else:
    raise ValueError(
        f'g2p_en returned {token!r} for {word!r}, which is neither an ARPAbet '
        f'symbol nor one of the two tokens this drops. Keeping it would make '
        f'it a phone and counting it as a drop would hide it, so this refuses '
        f'and the caller decides')
  if not kept:
   raise ValueError(
       f'g2p_en returned no phone at all for {word!r}, and a word with an '
       f'empty pronunciation reads as every phone of the reference missing')
  out[word] = kept
 if dropped is not None:
  dropped.update(counts)
 return out


def cleaned_argv(args):
 """The arguments with this machine's paths written as the project's root."""
 here = Path(__file__).resolve()
 root = None
 for parent in here.parents:
  if (parent / 'contrib').is_dir():
   root = parent
   break
 out = []
 for arg in args:
  if not arg.startswith('/'):
   out.append(arg)
   continue
  path = Path(arg)
  if root is not None:
   try:
    out.append('<repo>/%s' % path.relative_to(root).as_posix())
    continue
   except ValueError:
    pass
  out.append('<elsewhere>/%s' % path.name)
 return ' '.join(out)


def corpus_canonical(path):
 """recording id to word index to the canonical phones the corpus ships."""
 table = defaultdict(dict)
 for line in Path(path).read_text().splitlines():
  key, _, value = line.strip().partition('\t')
  if not key:
   continue
  rid, _, index = key.rpartition('.')
  table[rid][int(index)] = value.split()
 return table


def reconcile(per_word, model, reported):
 """Refuses a per-word table that does not add up to the reported rate.

 The table is a summary and the rate is the measurement, and a summary that
 loses something is worse than no summary, because it is the thing a reader
 counts from. This recomputes the edits and the reference phones from the
 table alone and refuses a disagreement.

 Written after a table that carried one canonical form per word reached 10
 edits where the rate counted 15. The missing 5 were the second form the corpus
 gives for one name.
 """
 edits = phones = 0
 for entry in per_word:
  hypothesis = entry.get(model)
  if hypothesis is None:
   continue
  for form in entry['canonical_forms']:
   edits += edit_distance(form['phones'], hypothesis) * form['occurrences']
   phones += len(form['phones']) * form['occurrences']
 if (edits, phones) != (reported['phone_edits'], reported['reference_phones']):
  raise ValueError(
      f'the per-word table of {model} adds up to {edits} phone edits over '
      f'{phones} reference phones, and the rate was measured over '
      f"{reported['phone_edits']} edits and {reported['reference_phones']} "
      f'phones. The table is what a reader counts from, so a table that loses '
      f'an occurrence or a canonical form would be read as the measurement')
 return {'phone_edits': edits, 'reference_phones': phones}


def self_check():
 """The checks that guard what this file computes. Each one can fail."""
 # 1. The stress digit goes and the phone stays.
 if bare(['AH0', 'R', 'AW1', 'N', 'D']) != ['AH', 'R', 'AW', 'N', 'D']:
  raise AssertionError('bare did not strip the stress digits')
 if bare(['AH0']) == ['AH0']:
  raise AssertionError('bare left the stress digit, so it cannot strip one')

 # 2. The position marker goes, and a one-phone word carries _S and not _B.
 if unmarked(['AH0_B', 'R_I', 'AW1_E']) != ['AH', 'R', 'AW']:
  raise AssertionError('unmarked did not strip the position markers')
 if unmarked(['AY0_S']) != ['AY']:
  raise AssertionError('unmarked did not handle the single-phone marker _S')
 # A phone whose name ends in a marker-like string is not mangled: NG has no
 # marker and must survive. This is why the markers are matched at the end only.
 if unmarked(['NG']) != ['NG']:
  raise AssertionError('unmarked mangled a phone with no marker')
 # The marker is matched at the end and nowhere else. No corpus phone carries
 # one in the middle, so this pins the convention instead of guarding a
 # difference that was seen, and it is here because the substitution that
 # matches anywhere passed the three cases above.
 if unmarked(['A_BC']) != ['A_BC']:
  raise AssertionError('unmarked stripped a marker that is not at the end, '
                       'giving %r' % unmarked(['A_BC']))

 # 3. The edit distance is the usual one, and it is not a count of mismatches.
 if edit_distance(list('abc'), list('abc')) != 0:
  raise AssertionError('the distance of a sequence to itself is not zero')
 if edit_distance(list('abc'), list('axc')) != 1:
  raise AssertionError('one substitution is not distance one')
 if edit_distance(list('abc'), list('ac')) != 1:
  raise AssertionError('one deletion is not distance one')
 if edit_distance([], list('abc')) != 3:
  raise AssertionError('the distance from nothing is not the length')

 # 4. The phone rate is the corpus rate and not the mean of per-word rates.
 # One word of 1 phone fully wrong and one word of 9 phones right give 1/10
 # as a corpus rate and 1/2 as a mean of rates, and the protocol asks the first.
 pairs = [(['A'], ['B']), (list('ABCDEFGHI'), list('ABCDEFGHI'))]
 got = rates(pairs)
 if abs(got['phone_error_rate'] - 0.1) > 1e-12:
  raise AssertionError('the phone rate is %r and not the corpus rate 0.1'
                       % got['phone_error_rate'])
 if abs(got['word_error_rate'] - 0.5) > 1e-12:
  raise AssertionError('the word rate is %r and not 0.5' % got['word_error_rate'])

 # 5. A rate over nothing is refused rather than reported as zero.
 try:
  rates([])
 except ValueError:
  pass
 else:
  raise AssertionError('a rate over no pairs was reported')

 # 6. The held-out draw is the same draw every run, and it is a partition.
 kept, out = held_out(['w%04d' % i for i in range(1000)])
 again, out_again = held_out(['w%04d' % i for i in range(1000)])
 if out != out_again:
  raise AssertionError('the held-out draw moved between two runs of one seed')
 if len(out) != 50:
  raise AssertionError('a 5 per cent draw of 1000 words took %d' % len(out))
 if set(kept) & set(out) or len(set(kept) | set(out)) != 1000:
  raise AssertionError('the two parts are not a partition of the words')
 # A different seed has to give a different draw, or the draw is not a draw.
 if held_out(['w%04d' % i for i in range(1000)], seed=43)[1] == out:
  raise AssertionError('seed 43 drew the same words as seed 42')

 # 7. The copied tokenizer agrees with the release on the shapes that matter
 # here: a sentence joined to the next without a space, which the corpus splits
 # into two words, and an apostrophe, which it keeps inside one.
 dictionary = {'we': ['W'], 'same': ['S'], 'i': ['AY'], 'it': ['IH']}
 if words_of('WE SAME.I IT') != ['we', 'same', 'i', 'it']:
  raise AssertionError('the tokenizer did not split a sentence join: %r'
                       % words_of('WE SAME.I IT'))
 if words_of("JAYME'S") != ["jayme's"]:
  raise AssertionError('the tokenizer split an apostrophe word: %r'
                       % words_of("JAYME'S"))
 rows = [{'recording_id': 'x', 'reference_text': 'WE SAME.I IT'}]
 check_tokenizer(rows, dictionary)
 # And the guard has to refuse a tokenizer that disagrees, or it guards nothing.
 global WORD_PATTERN
 keep = WORD_PATTERN
 try:
  WORD_PATTERN = r'\S+'
  try:
   check_tokenizer(rows, dictionary)
  except ValueError:
   pass
  else:
   raise AssertionError('check_tokenizer accepted a tokenizer that splits on '
                        'whitespace, which gives 3 words where the release '
                        'gives 4')
 finally:
  WORD_PATTERN = keep
 # 8. The directory a model is read out of holds no space, and a caller that
 # passes one is refused. This is the defect that stopped the first run of this
 # file: the models were written under a project path whose own name holds a
 # space, and phonetisaurus-apply returned no pronunciation for any of the
 # 6,303 held-out words while saying only that it could not open the file.
 # The guard on undecoded words caught it, and this is the guard on the cause.
 where = readable_dir()
 if ' ' in str(where):
  raise AssertionError('readable_dir returned %r, which holds a space' % str(where))
 # The directory below is named 'a b' and not 'a path with spaces', because the
 # first form of this case asked whether the word 'space' appeared in the error.
 # It did, as part of the path, in the unrelated error the trainer raised once
 # the guard was removed, so the case passed with the guard gone.
 try:
  train_model({'a': ['AH']}, where / 'm.fst', Path('/tmp/x9 a b'))
 except Exception as exc:
  # Any exception is caught and not just ValueError, because with the guard
  # removed the trainer itself fails and the message is a subprocess traceback.
  # That is still a failure, but it does not say what went wrong, so the case
  # names the reason it is looking for.
  if NO_SPACE_REASON not in str(exc):
   raise AssertionError(
       'train_model did not refuse a directory holding a space. It stopped for '
       'another reason instead, %s: %s. A run that gets past this guard trains '
       'a model that decodes nothing.' % (type(exc).__name__, str(exc)[:160]))
 else:
  raise AssertionError('train_model accepted a directory holding a space, and '
                       'a model written there decodes nothing')
 import shutil
 shutil.rmtree(where, ignore_errors=True)

 # 9. The per-word table has to add up to the rate, and a table that keeps one
 # canonical form per word does not. Two forms of one word, five occurrences
 # each, against a pronunciation that matches the first: the rate counts five
 # edits and a table holding only the first form counts none.
 table = [{'word': 'henny', 'occurrences': 10, 'G1': ['HH', 'EH', 'N', 'IY'],
           'canonical_forms': [{'phones': ['HH', 'EH', 'N', 'IY'], 'occurrences': 5},
                               {'phones': ['HH', 'EH', 'N', 'IH'], 'occurrences': 5}]}]
 got = reconcile(table, 'G1', {'phone_edits': 5, 'reference_phones': 40})
 if got != {'phone_edits': 5, 'reference_phones': 40}:
  raise AssertionError('reconcile read %r from a table it should add to 5 and 40'
                       % got)
 lossy = [dict(table[0], canonical_forms=[{'phones': ['HH', 'EH', 'N', 'IY'],
                                           'occurrences': 10}])]
 try:
  reconcile(lossy, 'G1', {'phone_edits': 5, 'reference_phones': 40})
 except ValueError:
  pass
 else:
  raise AssertionError('reconcile accepted a table that keeps one canonical '
                       'form of a word the corpus gives two, which is the '
                       'defect it was written for')
 # A recording that arrives twice has to be refused, and one that arrives once
 # has to be accepted. This guard was missing on 5 December 2026 and a run that
 # passed overlapping manifests reported 44 occurrences of the corpus words
 # where there are 39.
 refuse_repeated([{'recording_id': 'a'}, {'recording_id': 'b'}])
 try:
  refuse_repeated([{'recording_id': 'a'}, {'recording_id': 'b'},
                   {'recording_id': 'a'}])
 except ValueError as problem:
  if 'more than one manifest' not in str(problem):
   raise AssertionError('a repeated recording was refused for the wrong reason: '
                        + str(problem))
 else:
  raise AssertionError('a recording appearing in two manifests was accepted, and '
                       'its words would be counted once per appearance')
 # The token guard of predict_g2, which needs no g2p_en: the rule is a
 # pattern and the pattern is what is checked. A phone with a stress digit and
 # one without are phones, and the four kinds this module has met or could
 # meet are told apart. Without this the pattern could accept everything and
 # the refusal in predict_g2 would never fire.
 for phone in ('AH0', 'T', 'ZH', 'ER1', 'AA2'):
  if not ARPABET.match(phone):
   raise AssertionError(f'{phone} is an ARPAbet symbol and the pattern '
                        f'refuses it, so predict_g2 would refuse a real run')
 for other in ('-', '.', "'", '', ' ', 'ah0', 'AH3', 'AH01'):
  if ARPABET.match(other):
   raise AssertionError(f'{other!r} is not an ARPAbet symbol and the pattern '
                        f'accepts it, so a token that is not a phone would be '
                        f'counted as one')
 print('self-check ok: 12 cases')


def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--dictionary', type=Path, help='the pinned cmudict.dict')
 ap.add_argument('--manifest', type=Path, action='append',
                 help='a corpus manifest, repeatable for the partitions')
 ap.add_argument('--text-phone', type=Path,
                 help='resource/text-phone of SpeechOcean762, the canonical phones')
 ap.add_argument('--output', type=Path)
 ap.add_argument('--expect-sha256', default='',
                 help='the sha256 the dictionary must have, from its receipt')
 ap.add_argument('--skip-g2', action='store_true',
                 help='leave g2p_en out, for a run that only needs G1')
 ap.add_argument('--self-check', action='store_true',
                 help='run the checks of this file and stop')
 a = ap.parse_args()

 if a.self_check:
  self_check()
  return
 # THE INVOCATION, into the log, with this machine's paths written as the
 # project's root. The log of 5 December opened with a prose header and no
 # arguments, so which manifests had been passed had to be read out of that
 # prose. A path inside the repository is written as <repo>/..., one outside it
 # as <elsewhere>/<name>.
 print('argv: %s' % cleaned_argv(sys.argv[1:]), flush=True)
 for need in ('dictionary', 'manifest', 'text_phone', 'output'):
  if getattr(a, need) is None:
   ap.error('--%s is required unless --self-check' % need.replace('_', '-'))

 digest = sha256(a.dictionary)
 if a.expect_sha256 and digest != a.expect_sha256:
  raise ValueError(f'the dictionary hashes to {digest} and the receipt says '
                   f'{a.expect_sha256}, so this is not the pinned dictionary and '
                   f'no rate measured against it describes the pinned resource')
 dictionary = load_dictionary(a.dictionary)
 # THE WORD sha256 IS PART OF THE FIGURE. A bare twelve hex digits beside a
 # file says nothing about what the digits are, so the line says it.
 print(f'dictionary sha256 {digest[:12]}, {len(dictionary)} entries',
       flush=True)

 rows = []
 for path in a.manifest:
  loaded = json.loads(path.read_text())
  rows += loaded['rows'] if isinstance(loaded, dict) else loaded
 refuse_repeated(rows)
 checked = check_tokenizer(rows, dictionary)
 print(f'the copied tokenizer agrees with the release on all {checked} references',
       flush=True)

 a.output.mkdir(parents=True, exist_ok=True)
 report = {'schema_version': 'x9-pronunciation-v1',
           'fits_nothing_and_scores_no_utterance': True,
           'dictionary': {'path': a.dictionary.name, 'sha256': digest,
                          'entries': len(dictionary)},
           'references_checked': checked,
           'held_out': {'fraction': HELD_OUT_FRACTION, 'seed': SEED},
           'models': {}, 'corpus_words': {}}

 # The two G1 models. The held-out one is the only one asked about words it has
 # not seen, and the full one is what an application would carry.
 kept, out = held_out(dictionary.keys())
 report['held_out']['words'] = len(out)
 report['held_out']['trained_on'] = len(kept)
 print(f'G1 trains on {len(kept)} words and is asked about {len(out)}', flush=True)

 models = a.output / 'models'
 models.mkdir(exist_ok=True)
 readable = readable_dir()
 report['models_read_from'] = str(readable)
 report['no_space_reason'] = NO_SPACE_REASON
 built = {'g1-held-out.fst': train_model({w: dictionary[w] for w in kept},
                                         models / 'g1-held-out.fst', readable),
          'g1-full.fst': train_model(dictionary, models / 'g1-full.fst', readable)}
 for name, how in built.items():
  report['models'][name] = dict(how, sha256=sha256(models / name),
                                bytes=(models / name).stat().st_size)
  print('  %-16s given %6d, aligner refused %3d, trained on %6d'
        % (name, how['given'], how['alignment_refused'], how['trained_on']),
        flush=True)

 # Held-out rates. The reference is the dictionary entry, stress ignored.
 guessed = predict_g1(out, built['g1-held-out.fst']['read_from'])
 missing = [w for w in out if w not in guessed]
 if missing:
  raise ValueError(f'G1 returned no pronunciation for {len(missing)} held-out '
                   f'words, the first being {missing[:3]}. The protocol treats a '
                   f'model that does not decode as a technical failure, which is '
                   f'a dated amendment and not something to average over')
 pairs = [(bare(dictionary[w]), bare(guessed[w])) for w in out]
 report['held_out']['G1'] = rates(pairs)
 print('  G1 held out  PER %.4f  WER %.4f'
       % (report['held_out']['G1']['phone_error_rate'],
          report['held_out']['G1']['word_error_rate']), flush=True)

 if not a.skip_g2:
  # THE COUNTS, INTO THE RECORD. predict_g2 takes a dict to fill and both call
  # sites passed nothing, so the README's claim that the counts of what is
  # dropped are returned rather than discarded was true of the function and
  # false of every run: no record of this module carried one.
  dropped_held_out = {}
  g2 = predict_g2(out, dropped=dropped_held_out)
  g2_pairs = [(bare(dictionary[w]), bare(g2[w])) for w in out if g2.get(w)]
  report['held_out']['G2'] = rates(g2_pairs)
  # MEASURED AND NOT GUESSED. The share of held-out words g2p_en answers by
  # lookup was measured by g2_lookup_share.py, so the caveat states it rather
  # than saying the dictionary behind the model is undocumented.
  report['held_out']['G2']['caveat'] = (
      'descriptive. g2p_en answers 6,131 of the 6,303 held-out words by '
      'lookup, see g2-lookup-share.json')
  print('  G2 held out  PER %.4f  WER %.4f  (descriptive)'
        % (report['held_out']['G2']['phone_error_rate'],
           report['held_out']['G2']['word_error_rate']), flush=True)

 # The SpeechOcean762 words outside the dictionary, against the corpus phones.
 canonical = corpus_canonical(a.text_phone)
 occurrences = []
 for row in rows:
  words = words_of(row['reference_text'])
  rid = row['recording_id']
  for index, word in enumerate(words):
   if word in dictionary:
    continue
   if rid not in canonical or index not in canonical[rid]:
    raise ValueError(f'{rid} word {index} is {word!r}, outside the dictionary, '
                     f'and the corpus ships no canonical phones at that index. '
                     f'The word index is how a generated pronunciation is lined '
                     f'up with the corpus, so this cannot be skipped')
   occurrences.append({'recording_id': rid, 'split': row.get('split'),
                       'index': index, 'word': word,
                       'canonical': unmarked(canonical[rid][index])})
 report['corpus_words']['occurrences'] = len(occurrences)
 report['corpus_words']['distinct'] = len({o['word'] for o in occurrences})
 print(f"{len(occurrences)} occurrences of "
       f"{report['corpus_words']['distinct']} words outside the dictionary",
       flush=True)

 distinct = sorted({o['word'] for o in occurrences})
 g1_corpus = predict_g1(distinct, built['g1-full.fst']['read_from'])
 by_model = {'G1': g1_corpus}
 if not a.skip_g2:
  dropped_corpus = {}
  by_model['G2'] = predict_g2(distinct, dropped=dropped_corpus)
 for name, table in by_model.items():
  pairs = [(o['canonical'], bare(table[o['word']])) for o in occurrences
           if table.get(o['word'])]
  report['corpus_words'][name] = rates(pairs)
  print('  %s on the corpus words  PER %.4f  WER %.4f'
        % (name, report['corpus_words'][name]['phone_error_rate'],
           report['corpus_words'][name]['word_error_rate']), flush=True)

 # Per word, so the note can say which words the models miss and why. Several
 # of these are proper names and several are misspellings, and a rate over them
 # is not a rate over English.
 #
 # Every canonical form is carried and not the first one. The corpus gives two
 # forms for one of these words, the name 'henny', HH EH N IY in five of its ten
 # occurrences and HH EH N IH in the other five, so no pronunciation can match
 # both and five of the fifteen phone edits of this table are unavoidable. An
 # earlier form of this showed the first form alone, and a recount from it
 # reached 10 edits where the rates above count 15. The table was wrong and the
 # rates were right.
 per_word = []
 for word in distinct:
  mine = [o for o in occurrences if o['word'] == word]
  shapes = Counter(tuple(o['canonical']) for o in mine)
  entry = {'word': word, 'occurrences': len(mine),
           'canonical_forms': [{'phones': list(shape), 'occurrences': count}
                               for shape, count in shapes.most_common()]}
  for name, table in by_model.items():
   if table.get(word):
    entry[name] = bare(table[word])
  per_word.append(entry)
 report['corpus_words']['per_word'] = sorted(
     per_word, key=lambda e: (-e['occurrences'], e['word']))
 for name in by_model:
  report['corpus_words'][name]['reconciled_from_the_table'] = reconcile(
      per_word, name, report['corpus_words'][name])
 many = [e['word'] for e in per_word if len(e['canonical_forms']) > 1]
 report['corpus_words']['words_the_corpus_gives_more_than_one_form'] = many
 if many:
  print('the corpus gives more than one canonical form for %s, so no '
        'pronunciation matches every occurrence' % ', '.join(many), flush=True)

 # WHAT THE READER OF g2p_en DROPPED, by kind, in the record. The guard refuses
 # a token that is neither a space nor an apostrophe, and the README states the
 # counts it saw. Without this block those counts existed only inside one run
 # and no document could be checked against them.
 if not a.skip_g2:
  report['g2p_en_tokens_dropped'] = {
   'what': 'tokens the reader of g2p_en discarded, by kind, over the two sets '
           'it reads. The guard refuses any kind not named here rather than '
           'charging the model for a token that is not a phone',
   'held_out_words': dict(sorted(dropped_held_out.items())),
   'corpus_words': dict(sorted(dropped_corpus.items())),
  }
 (a.output / 'pronunciation.json').write_text(
     json.dumps(report, indent=1, sort_keys=True) + '\n')
 print('\nwritten: %s'
       % cleaned_argv([str(a.output / 'pronunciation.json')]))


if __name__ == '__main__':
 main()
