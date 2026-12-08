#!/usr/bin/env python3
"""X15. Phone-level and word-level scores from the saved PhoneticXeus logits.

Runs on the assembled X4 store and the corpus labels. No audio, no new
extraction, no private data.

GOP-SF, as the protocol of this module fixes the variant: GOP-SF(l_i) = L_CTC(L_SD, O) - L_CTC(L_C, O)
with the substitution and deletion graph, after Cao, Fan, Svendsen and Salvi,
"Segmentation-free Goodness of Pronunciation", IEEE/ACM TASLP 34, 2026, pages
796 to 807.

One reading had to be fixed, and it is stated rather than buried. The formula
as written carries no index on L_SD, yet the method gives one score per
canonical phone. The reading here is that L_SD frees one position at a time:
for phone i the graph keeps every other canonical phone and lets position i be
any phone of the inventory or be deleted. With every position free at once the
difference would be one number for the whole utterance, which is not what a
per-phone score means.

The likelihoods live in `ctc_graphs.py`, which implements only the standard CTC
forward over single tokens and writes the substitution and deletion graph as a
sum over disjoint sequence families, so there is no hand-written transition rule
to get wrong. That forward is checked against `torch.nn.functional.ctc_loss`,
including on repeated tokens, and the batched path against one row at a time.

P2, the utterance-only setting of Vidal and Ferrer, is optional in the protocol
and needs training. It is not implemented here.
"""
import argparse, hashlib, json, sys, time
from pathlib import Path

import numpy as np

PHONE_CLASSES = {
 'stops': ('P', 'T', 'K', 'B', 'D', 'G'),
 'affricates': ('CH', 'JH'),
 'fricatives': ('F', 'V', 'TH', 'DH', 'S', 'Z', 'SH', 'ZH', 'HH'),
 'nasals': ('M', 'N', 'NG'),
 'liquids and glides': ('L', 'R', 'W', 'Y'),
}
SEED = 42
RESAMPLES = 2000

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'speech'), str(HERE)]
from pronunciation.phone_features import IPA, reference_tokens, MAPPING_VERSION  # noqa: E402
from ctc_graphs import check_against_torch, gop_sf                        # noqa: E402


def phone_class(name):
 for label, members in PHONE_CLASSES.items():
  if name in members:
   return label
 return 'vowels'


def canonical_table(path, allowed):
 """Canonical phones per utterance and word, from the release reader."""
 import re
 words = {}
 for line in Path(path).read_text().splitlines():
  if not line.strip():
   continue
  key, phones = line.replace('\\t', '\t').split('\t')
  utterance, word = key.rsplit('.', 1)
  if utterance not in allowed:
   continue
  words.setdefault(utterance, {})[int(word)] = [re.sub(r'_[BIES]$', '', p)
                                                for p in phones.split()]
 return words


def mapped_spans(phones, vocabulary):
 """The release mapping, and which token positions each phone occupies.

 The dictionary phones are in the machine-readable alphabet and the recognizer
 vocabulary is in the international one, so the release table is what bridges
 them. Looking a dictionary phone up in the vocabulary directly places nothing
 at all, so the lookup goes through the table and a placement of zero phones is
 refused rather than scored.

 Five phones of the table, the diphthongs, map to two tokens each. Their token
 positions are returned as a span so a caller can see which scores belong to one
 phone, and the concatenation is checked against the release function so the
 spans cannot drift from what the release produces.
 """
 import re
 spans, flat = [], []
 for phone in phones:
  base = re.sub('[012]$', '', phone)
  tokens = ['ə'] if phone == 'AH0' else IPA.get(base)
  if tokens is None or any(token not in vocabulary for token in tokens):
   spans.append(None)
   continue
  spans.append((len(flat), len(flat) + len(tokens)))
  flat.extend(tokens)
 release, unknown = reference_tokens(phones, vocabulary)
 if flat != release:
  raise ValueError('the spans do not concatenate to what the release mapping returns, '
                   f'{len(flat)} tokens against {len(release)}')
 return flat, spans, unknown

def main():
 ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
 ap.add_argument('--features', type=Path)
 ap.add_argument('--corpus', type=Path)
 ap.add_argument('--output', type=Path)
 ap.add_argument('--limit', type=int, default=0)
 ap.add_argument('--progress', type=int, default=50,
                 help='print a line every this many utterances, 0 to '
                      'silence. The pass takes hours and a run that prints '
                      'nothing until the end cannot be told from a hung one.')
 ap.add_argument('--self-check-only', action='store_true')
 a = ap.parse_args()

 if a.self_check_only:
  check_against_torch()
  return
 if not (a.features and a.corpus and a.output):
  ap.error('--features, --corpus and --output are required unless --self-check-only')
 check_against_torch()

 manifest = json.loads((a.features / 'manifest.json').read_text())
 vocabulary = json.loads((a.features / 'vocabulary.json').read_text())
 blank_id = int(vocabulary['blank_id'])
 tokens = list(vocabulary['vocabulary'])
 index_of = {t: i for i, t in enumerate(tokens)}
 inventory = np.array([i for t, i in index_of.items()
                       if i != blank_id and not t.startswith('<')], int)

 rows = manifest['rows'][:a.limit] if a.limit else manifest['rows']
 allowed = {r['recording_id'] for r in rows}
 canonical = canonical_table(a.corpus / 'resource' / 'text-phone', allowed)
 # The per-phone labels live in the aggregated file. The detail file carries
 # one entry per rater and has no per-phone field at all, so reading it would
 # leave every label absent. The field is required below rather than assumed.
 scores_file = json.loads((a.corpus / 'resource' / 'scores.json').read_text())
 if 'phones-accuracy' not in scores_file[rows[0]['recording_id']]['words'][0]:
  raise ValueError('the aggregated score file has no per-phone field, so the labels '
                   'this module needs are not where it expects them')

 report = {'schema_version': 'x15-segment-scores-v1',
           'features_sha256': manifest['features_sha256'],
           'reading_of_l_sd': 'one position freed at a time, substitution or deletion',
           'inventory_size': int(len(inventory)), 'blank_id': blank_id,
           'utterances': len(rows), 'smoke_test': bool(a.limit),
           'release_mapping': MAPPING_VERSION,
           'phone_label_scale': '0 to 2, as the aggregated score file gives it',
           'word_label_scale': '0 to 10',
           'phones': [], 'skipped': []}

 started = time.monotonic()
 for done, r in enumerate(rows):
  if a.progress and done and not done % a.progress:
   spent = time.monotonic() - started
   rate = spent / done
   print('%d of %d utterances, %.0f s spent, %.3f s each, %.0f s left'
         % (done, len(rows), spent, rate, rate * (len(rows) - done)),
         flush=True)
  rid = r['recording_id']
  if rid not in canonical or not r.get('ctc_alignable', True):
   report['skipped'].append(rid)
   continue
  key = hashlib.sha256(rid.encode()).hexdigest()
  with np.load(a.features / 'logits' / f'{key}.npz') as f:
   logits = f['logits'].astype(np.float64)
  shifted = logits - logits.max(-1, keepdims=True)
  log_probs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
  words = canonical[rid]
  labels = scores_file[rid]['words']
  if len(labels) != len(words):
   report['skipped'].append(rid)
   continue
  # The phones of the label file and of the dictionary file are aligned by
  # position, so the two lists are compared before any label is read. Aligning
  # by position without checking is how a label silently lands on another phone.
  misaligned = [w for w in sorted(words) if list(labels[w].get('phones', [])) != words[w]]
  if misaligned:
   report['misaligned'] = report.get('misaligned', 0) + len(misaligned)
   report['skipped'].append(rid)
   continue
  sequence = [(w, position, phone) for w in sorted(words)
              for position, phone in enumerate(words[w])]
  mapped, spans, unknown = mapped_spans([p for _, _, p in sequence], tokens)
  if not mapped:
   report['skipped'].append(rid)
   continue
  flat = [index_of[token] for token in mapped]
  scores, reference = gop_sf(log_probs, np.array(flat, int), blank_id, inventory)
  unplaced = len(unknown)
  placement = [(w, position, phone, span)
               for (w, position, phone), span in zip(sequence, spans) if span is not None]
  for w, position, phone, (start, stop) in placement:
   multi = stop - start > 1
   # A phone that occupies two token positions is a diphthong. Its score is left
   # absent rather than combined from the two positions: the method frees one
   # position at a time, and freeing two positions jointly is a different graph,
   # not the sum or the mean of two separate scores. The two values are kept
   # beside it so the choice is visible and can be revisited.
   score = float(scores[start]) if not multi else None
   phone_labels = labels[w].get('phones-accuracy')
   label = float(phone_labels[position]) if phone_labels and position < len(phone_labels) else None
   report['phones'].append({'recording_id': rid, 'speaker_id': r['speaker_id'],
                            'word': w, 'position': position, 'phone': phone,
                            'phone_class': phone_class(phone),
                            'gop_sf': score,
                            'token_span': [int(start), int(stop)],
                            'one_token': not multi,
                            'scores_of_the_span': [float(scores[k])
                                                   for k in range(start, stop)],
                            'label': label,
                            'word_label': float(labels[w]['accuracy'])
                            if labels[w].get('accuracy') is not None else None})
  report.setdefault('unplaced', 0)
  report['unplaced'] += unplaced

 a.output.mkdir(parents=True, exist_ok=True)
 # THE FIGURE GOES IN BEFORE THE RECORD IS WRITTEN, so that the duration the
 # lines below print is the duration the record carries. Set after the write,
 # the record holds no seconds field and the printed figure has no source in
 # it.
 report['seconds'] = round(time.monotonic() - started, 1)
 (a.output / 'segment_scores.json').write_text(
     json.dumps(report, indent=1, sort_keys=True, default=float) + '\n')
 print(f"phones scored {len(report['phones'])}  skipped utterances {len(report['skipped'])}")
 print(f"{report['seconds']:.0f} s over {len(rows)} utterances, "
       f"{report['seconds'] / max(len(rows), 1):.3f} s each")
 print(f"written: {a.output / 'segment_scores.json'}")


if __name__ == '__main__':
 main()
