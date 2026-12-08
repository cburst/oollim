"""Which SpeechOcean762 references hold words outside the pinned dictionary?

The first thing X9 needs and the cheapest. PROTOCOL.md states counts that were
recorded before any pronunciation was generated: 22 affected training
references, 21 in training and 1 in development, 17 affected test references,
and 2,483 covered test references. This reproduces them from the corpus and the
dictionary, so that the protocol's own figures are checked rather than carried.

It uses the release's own tokenizer and dictionary loader, `text_to_phones` and
`load_dictionary` of `speech/pronunciation/text_reference.py`, because what counts as a
word outside the dictionary depends on how the text is normalized and split, and
a second implementation of that would be measuring something else. The release
code is pure Python and imports nothing heavy, so this runs beside anything.

Nothing is generated here. No pronunciation, no model, no training. The output is
a list of words and the references they fall in, which is what the G1 and G2 work
needs as its input.
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / 'speech')]

# The counts PROTOCOL.md records, so that a disagreement is visible rather than
# quietly replaced by whatever this run finds.
RECORDED = {'affected_train_and_dev': 22, 'affected_train': 21,
            'affected_dev': 1, 'affected_test': 17, 'covered_test': 2483,
            # The Cost section says the phone diagnostics of 39 utterances have
            # to be re-extracted, which is the same quantity counted over all
            # three splits, so it is checked here too.
            'affected_everywhere': 39}


def sha256(path):
 digest = hashlib.sha256()
 with open(path, 'rb') as handle:
  for block in iter(lambda: handle.read(1 << 20), b''):
   digest.update(block)
 return digest.hexdigest()


def survey(rows, dictionary, to_phones):
 """Per split, the references with an unknown word and the words themselves."""
 by_split = {}
 words = Counter()
 for row in rows:
  _, status = to_phones(row['reference_text'], dictionary)
  unknown = list(status['unknown_words'])
  entry = by_split.setdefault(row['split'], {'references': 0, 'affected': [],
                                             'covered': 0})
  entry['references'] += 1
  if unknown:
   entry['affected'].append({'recording_id': row['recording_id'],
                             'speaker_id': row['speaker_id'],
                             'reference_text': row['reference_text'],
                             'unknown_words': unknown})
   words.update(unknown)
  else:
   entry['covered'] += 1
 return by_split, words


def self_check():
 """Five properties of survey(), each shown to be able to fail.

 survey() had no self-check while the module's other two programs did, so
 nothing here established that it counts what the protocol's figures mean. The
 counts it produces are compared against RECORDED and a disagreement is
 reported, but a counter that is wrong in the same way on both sides of that
 comparison would agree with itself.
 """
 def to_phones(text, dictionary):
  """A stand-in for the release tokenizer: split on spaces, no normalizing."""
  words = text.split()
  missing = [w for w in words if w not in dictionary]
  return [dictionary[w] for w in words if w in dictionary], {
   'unknown_words': missing}

 known = {'THE': ['DH', 'AH'], 'CAT': ['K', 'AE', 'T']}
 rows = [
  {'split': 'train', 'recording_id': 'r1', 'speaker_id': 's1',
   'reference_text': 'THE CAT'},
  {'split': 'train', 'recording_id': 'r2', 'speaker_id': 's1',
   'reference_text': 'THE ZZZ'},
  {'split': 'train', 'recording_id': 'r3', 'speaker_id': 's2',
   'reference_text': 'QQQ ZZZ'},
  {'split': 'test', 'recording_id': 'r4', 'speaker_id': 's3',
   'reference_text': 'THE CAT'},
 ]
 by_split, words = survey(rows, known, to_phones)

 # 1. A REFERENCE IS COUNTED ONCE, however many unknown words it holds. r3 has
 #    two, and the affected count has to be 2 and not 3.
 assert by_split['train']['references'] == 3, by_split['train']
 assert len(by_split['train']['affected']) == 2, (
  'two of three training references hold an unknown word and survey() counted '
  '%d, so it is counting words where the protocol counts references'
  % len(by_split['train']['affected']))

 # 2. COVERED AND AFFECTED PARTITION THE SPLIT. Nothing is in both or neither.
 for name, entry in by_split.items():
  assert entry['covered'] + len(entry['affected']) == entry['references'], (
   '%s has %d references, %d covered and %d affected, which do not add up'
   % (name, entry['references'], entry['covered'], len(entry['affected'])))

 # 3. THE SPLITS DO NOT MIX. The test reference is covered and does not land
 #    in the training counts.
 assert by_split['test'] == {'references': 1, 'affected': [], 'covered': 1}, (
  'the test split reads %r' % by_split['test'])

 # 4. THE WORD COUNTER COUNTS OCCURRENCES, not references. ZZZ is in two
 #    references and QQQ in one.
 assert dict(words) == {'ZZZ': 2, 'QQQ': 1}, dict(words)

 # 5. A WORD IN THE DICTIONARY IS NEVER UNKNOWN, which is the property that
 #    would break silently if the dictionary were loaded case-folded on one
 #    side only. Lower-cased keys make every word unknown here, and survey()
 #    has to say so rather than quietly cover them.
 folded, _ = survey(rows, {k.lower(): v for k, v in known.items()}, to_phones)
 assert folded['train']['covered'] == 0 and folded['test']['covered'] == 0, (
  'with a dictionary whose keys do not match the text, %d reference(s) were '
  'still counted as covered'
  % (folded['train']['covered'] + folded['test']['covered']))

 # And the comparison against RECORDED has to be able to disagree: the planted
 # counts above are nothing like the protocol's, so every entry must disagree.
 agreeing = [name for name, value in
             (('affected_train', len(by_split['train']['affected'])),
              ('covered_test', by_split['test']['covered']))
             if RECORDED[name] == value]
 assert not agreeing, ('the planted survey agrees with the protocol on %r, so '
                       'that comparison would pass on data it has never seen'
                       % agreeing)
 # AND THE THREE REFUSALS THE NOTE NAMES, each shown to fire, which is what
 # that sentence claims. Before this they were inline in main() and nothing
 # planted them.
 fired = []
 try:
  refuse_wrong_dictionary('aaaa', 'bbbb')
 except ValueError as said:
  fired.append(('a dictionary whose hash is not the receipt hash', str(said)))
 refuse_wrong_dictionary('aaaa', 'aaaa')
 refuse_wrong_dictionary('aaaa', None)
 try:
  refuse_overlapping_manifests([{'recording_id': 'x'}, {'recording_id': 'x'},
                                {'recording_id': 'y'}])
 except ValueError as said:
  fired.append(('a recording id in more than one manifest', str(said)))
 refuse_overlapping_manifests([{'recording_id': 'x'}, {'recording_id': 'y'}])
 try:
  refuse_disagreement_with_the_protocol(
      {'train': {'agrees': True}, 'test': {'agrees': False}})
 except ValueError as said:
  fired.append(('a disagreement with the figures the protocol records',
                str(said)))
 refuse_disagreement_with_the_protocol({'train': {'agrees': True}})
 if len(fired) != 3:
  raise SystemExit('three refusals are named and %d fired, so the note cannot '
                   'say each is shown to fire: %r'
                   % (len(fired), [name for name, _ in fired]))
 for name, said in fired:
  print(' refusal fires: %s' % name)
 print('self-check ok: 5 properties, a reference with two unknown words counted '
       'once, covered and affected adding to the split, the splits kept apart, '
       'occurrences counted for words, and a dictionary that matches nothing '
       'covering nothing')


# THE THREE REFUSALS, as functions so that each can be shown to fire. They were
# inline in main(), which meant SURVEY-NOTE.md said "three refusals, each shown
# to fire" while --self-check showed five properties that are not these three.
# A claim that a refusal fires is a claim a program can check completely, and
# this one could not be checked at all.
def refuse_wrong_dictionary(digest, expected):
 if expected and digest != expected:
  raise ValueError(f'the dictionary hashes to {digest} and the receipt says '
                   f'{expected}, so this is not the pinned dictionary and '
                   f'any count from it describes a different resource')


def refuse_overlapping_manifests(rows):
 seen = Counter(r['recording_id'] for r in rows)
 repeated = [k for k, v in seen.items() if v > 1]
 if repeated:
  raise ValueError(f'{len(repeated)} recording ids appear in more than one '
                   f'manifest, for example {repeated[:3]}, so the counts would '
                   f'double-count them')


def refuse_disagreement_with_the_protocol(comparison):
 disagree = [k for k, v in comparison.items() if not v['agrees']]
 if disagree:
  raise ValueError(
      f'the survey disagrees with PROTOCOL.md on {disagree}. One of the two is '
      f'wrong, and which one decides how many references X9 has to generate '
      f'pronunciations for, so this is not something to carry forward quietly.')


def main():
 if '--self-check' in sys.argv[1:]:
  self_check()
  return 0
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--dictionary', type=Path, required=True,
                 help='the pinned cmudict.dict')
 ap.add_argument('--manifest', type=Path, action='append', required=True,
                 help='a corpus manifest, repeatable for the training and test '
                      'partitions')
 ap.add_argument('--output', type=Path, required=True)
 ap.add_argument('--expect-sha256', default='',
                 help='the sha256 the dictionary must have, from its receipt')
 a = ap.parse_args()

 from pronunciation.text_reference import load_dictionary, text_to_phones, VERSION

 digest = sha256(a.dictionary)
 refuse_wrong_dictionary(digest, a.expect_sha256)
 dictionary = load_dictionary(a.dictionary)

 rows = []
 for path in a.manifest:
  loaded = json.loads(path.read_text())
  part = loaded['rows'] if isinstance(loaded, dict) else loaded
  for row in part:
   rows.append(row)
 refuse_overlapping_manifests(rows)

 by_split, words = survey(rows, dictionary, text_to_phones)
 report = {'schema_version': 'x9-unknown-word-survey-v1',
           'normalization': VERSION,
           'dictionary': {'path': a.dictionary.name, 'sha256': digest,
                          'entries': len(dictionary)},
           'manifests': [p.name for p in a.manifest],
           'by_split': {k: {'references': v['references'],
                            'covered': v['covered'],
                            'affected': len(v['affected']),
                            'rows': v['affected']}
                        for k, v in sorted(by_split.items())},
           'distinct_unknown_words': len(words),
           'unknown_words': dict(sorted(words.items(), key=lambda kv: (-kv[1], kv[0])))}

 found = {k: v['affected'] for k, v in report['by_split'].items()}
 print(f"dictionary sha256 {digest[:12]}, {len(dictionary)} entries, "
       f"normalization {VERSION}")
 for split, entry in report['by_split'].items():
  print(f"  {split:11} {entry['references']:5d} references, "
        f"{entry['affected']:4d} with a word outside the dictionary, "
        f"{entry['covered']:5d} covered")
 print(f"  {report['distinct_unknown_words']} distinct unknown words")

 # The protocol's own figures, compared rather than assumed. A disagreement is
 # reported and refused, because either the protocol's count or this survey is
 # wrong and the difference decides how much work X9 has.
 comparison = {}
 train = found.get('train', 0)
 dev = found.get('validation', 0)
 test = found.get('test', 0)
 covered_test = report['by_split'].get('test', {}).get('covered')
 pairs = [('affected_train', train), ('affected_dev', dev),
          ('affected_train_and_dev', train + dev)]
 if 'test' in report['by_split']:
  pairs += [('affected_test', test), ('covered_test', covered_test),
            ('affected_everywhere', train + dev + test)]
 for name, value in pairs:
  comparison[name] = {'recorded': RECORDED[name], 'found': value,
                      'agrees': RECORDED[name] == value}
 report['against_the_protocol'] = comparison
 a.output.parent.mkdir(parents=True, exist_ok=True)
 a.output.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
 print('\nagainst the figures PROTOCOL.md records:')
 for name, row in comparison.items():
  mark = 'agrees' if row['agrees'] else 'DIFFERS'
  print(f"  {name:24} recorded {row['recorded']:5} found {row['found']:5}  {mark}")
 print('written:', a.output)
 refuse_disagreement_with_the_protocol(comparison)


if __name__ == '__main__':
 main()
