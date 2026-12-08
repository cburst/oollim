#!/usr/bin/env python3
"""Count the canonical phones the release mapping sends to two tokens.

WHAT IT READS. The counts the card states, 3,175 of 46,694 canonical phones
and the breakdown AY 1,231, EY 800, OW 771, AW 337 and OY 36, are a property
of the saved scores: every phone there carries the `one_token` field the
method sets while reading it. They are counted here and written to a record,
which is what the checkers read, so no figure of the card is a literal and no
figure checks itself.

The scores file lives outside this module, with the other large products of
the runs, so the path is an argument.
"""
import argparse, collections, hashlib, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def counts(phones):
 """Totals and the per-phone breakdown, by the phone without its stress."""
 missing = [p for p in phones if 'one_token' not in p]
 if missing:
  raise SystemExit('%d of the %d phones carry no one_token field, the first '
                   'being %r, so this reading cannot say which map to two '
                   'tokens' % (len(missing), len(phones), missing[0]))
 two = [p for p in phones if not p['one_token']]
 if not two:
  # A SHARE OF ZERO IS WHAT A FIELD THAT IS ALWAYS TRUE LOOKS LIKE. The
  # mapping sends five diphthongs to two tokens each and they occur in any
  # reading of this corpus, so none at all means the field, not the corpus.
  raise SystemExit('not one of the %d phones maps to two tokens, which is '
                   'what one_token always being true looks like rather than '
                   'a property of this corpus' % len(phones))
 bare = collections.Counter(re.sub(r'\d+$', '', p['phone']) for p in two)
 return {
     'canonical_phones': len(phones),
     'phones_mapping_to_two_tokens': len(two),
     'share_mapping_to_two_tokens': len(two) / len(phones),
     'by_phone': dict(sorted(bare.items())),
     'by_phone_with_stress': dict(sorted(collections.Counter(
         p['phone'] for p in two).items())),
 }


def self_check():
 """Three properties, each shown able to fail."""
 ok = True
 made = [{'phone': 'AY1', 'one_token': False},
         {'phone': 'AY0', 'one_token': False},
         {'phone': 'W', 'one_token': True},
         {'phone': 'OY2', 'one_token': False}]
 got = counts(made)
 print('the stress digit is dropped and the phone is kept')
 if got['by_phone'] != {'AY': 2, 'OY': 1}:
  print('  FAILED: the breakdown is %r' % got['by_phone'])
  ok = False
 else:
  print('  AY1 and AY0 count as two AY, and OY2 counts as one OY')
 print('a one-token phone is not counted')
 if got['phones_mapping_to_two_tokens'] != 3:
  print('  FAILED: %d of 4 counted' % got['phones_mapping_to_two_tokens'])
  ok = False
 else:
  print('  3 of the 4 planted phones counted, and the share is %.4f'
        % got['share_mapping_to_two_tokens'])
 print('the breakdown sums to the total')
 if sum(got['by_phone'].values()) != got['phones_mapping_to_two_tokens']:
  print('  FAILED: %d against %d' % (sum(got['by_phone'].values()),
                                     got['phones_mapping_to_two_tokens']))
  ok = False
 else:
  print('  the per-phone counts add up to the total')
 # AND A FILE WHERE NOTHING MAPS TO TWO TOKENS has to refuse rather than
 # report a share of zero, because that is what a missing field looks like.
 print('a reading with no two-token phone refuses')
 try:
  counts([{'phone': 'W', 'one_token': True}])
 except SystemExit:
  print('  it refuses')
 else:
  print('  FAILED: it reported a share of zero instead of refusing')
  ok = False
 print('self-check ' + ('ok' if ok else 'FAILED'))
 return 0 if ok else 1


def main():
 ap = argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--scores', type=Path,
                 help='segment_scores.json over the training partition')
 ap.add_argument('--output', type=Path, default=HERE / 'two-token-phones.json')
 ap.add_argument('--self-check', action='store_true')
 args = ap.parse_args()
 if args.self_check:
  return self_check()
 if not args.scores:
  ap.error('--scores is needed')
 raw = args.scores.read_bytes()
 loaded = json.loads(raw)
 report = counts(loaded['phones'])
 report['schema_version'] = 1
 report['release_mapping'] = loaded['release_mapping']
 report['read_from'] = {'name': args.scores.name,
                        'sha256': hashlib.sha256(raw).hexdigest()}
 args.output.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n',
                        encoding='utf-8')
 print('%d of %d canonical phones map to two tokens, %.4f per cent'
       % (report['phones_mapping_to_two_tokens'],
          report['canonical_phones'],
          100.0 * report['share_mapping_to_two_tokens']))
 print('  ' + ', '.join('%s %s' % (k, '{:,}'.format(v))
                        for k, v in report['by_phone'].items()))
 print('written: %s' % args.output)
 return 0


if __name__ == '__main__':
 sys.exit(main())
