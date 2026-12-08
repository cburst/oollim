"""Every figure of SDPA-COMPARE-NOTE.md against comparison.json.

The note's whole content is that four quantities are zero and that three
predictions failed. A checker for a document of zeroes has one job and it is not
the obvious one: it has to be able to fail. So it derives each expectation from
the record, requires the note to state it, and plants a non-zero difference into
a copy of the record to confirm that a note of zeroes would then be refused.

Usage:
  python3 check_figures.py
"""
import copy, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
NOTE = os.path.join(HERE, 'SDPA-COMPARE-NOTE.md')
RECORD = os.path.join(HERE, 'comparison.json')


def expectations(record):
 """What the note has to say, derived from the record."""
 wanted = {}
 wanted['recordings'] = str(record['recordings'])
 for name, block in record['by_block'].items():
  difference = block['difference']
  wanted['block %s max' % name] = format_figure(difference['max'])
  wanted['block %s zero rows' % name] = '%d of %d' % (difference['zero_rows'],
                                                      difference['n'])
 for name, construct in record['by_construct'].items():
  difference = construct['difference']
  wanted['construct %s max' % name] = format_figure(difference['max'])
  wanted['construct %s over threshold' % name] = ROW % (
   name, construct['over_release_threshold'], difference['n'])
 return wanted


# The row of the construct table, which is where the count is claimed. A
# requirement written as a row cannot be met by a digit somewhere else.
ROW = r'\|\s*%s\s*\|[^|]*\|\s*%d of %d\s*\|'


def format_figure(value):
 """Zero as a document writes it, and anything else to three digits."""
 return 'exactly zero' if value == 0 else '%.3e' % value


def says(note, text):
 """Whether the note states this, with the thousands separator either way."""
 if text.startswith(r'\|'):
  return bool(re.search(text, note))
 if text == 'exactly zero':
  # THE BARE WORD IS NOT THE CLAIM. "exactly zero" used to be satisfied by any
  # "zero" in the note, so "the difference is not zero" passed a rule about a
  # difference that is zero. The forms accepted are the ones that state it.
  return bool(re.search(r'exactly zero|\bzero on every\b|0\.0+e\+00', note))
 grouped = text.replace(',', '')
 return text in note or grouped in note or (
  re.sub(r'(\d)(\d{3})\b', r'\1,\2', grouped) in note)


def check(note, record):
 missing = []
 for name, text in expectations(record).items():
  if not says(note, text):
   missing.append('%s: the record gives %r and the note does not say it'
                  % (name, text))
 return missing


def moved(value):
 """The same quantity, changed by the smallest amount that is visible."""
 if isinstance(value, bool):
  return not value
 if isinstance(value, int):
  return value - 1 if value else 1
 if isinstance(value, float):
  return 4.5e-06 if value == 0 else value * 2
 return value


def each_field(record):
 """Every field of the record an expectation is derived from, by path."""
 out = [('recordings',)]
 for name in record['by_block']:
  for leaf in ('max', 'zero_rows', 'n'):
   out.append(('by_block', name, 'difference', leaf))
 for name in record['by_construct']:
  out.append(('by_construct', name, 'difference', 'max'))
  out.append(('by_construct', name, 'over_release_threshold'))
 return out


def self_check():
 with open(RECORD, encoding='utf-8') as handle:
  record = json.load(handle)
 note = open(NOTE, encoding='utf-8').read()
 if check(note, record):
  raise AssertionError('the note does not match its own record, so the '
                       'planting below would prove nothing')
 refused, blind, unmovable = 0, [], []
 for path in each_field(record):
  planted = copy.deepcopy(record)
  holder = planted
  for step in path[:-1]:
   holder = holder[step]
  was = holder[path[-1]]
  now = moved(was)
  if now == was:
   unmovable.append('/'.join(str(one) for one in path))
   continue
  holder[path[-1]] = now
  if check(note, planted):
   refused += 1
  else:
   blind.append(('/'.join(str(one) for one in path), was, now))
 for where, was, now in blind:
  print('  PASSED: %s moved from %r to %r and the note was still accepted'
        % (where, was, now))
 for where in unmovable:
  print('  note: %s could not be moved' % where)
 if blind:
  raise AssertionError('%d of %d planted record(s) were accepted, so those '
                       'rules cannot fail' % (len(blind),
                                              refused + len(blind)))
 print('self-check ok: %d field(s) of the record moved one at a time, each '
       'making the note of zeroes refuse' % refused)


def main():
 self_check()
 if '--self-check' in sys.argv:
  return 0
 with open(RECORD, encoding='utf-8') as handle:
  record = json.load(handle)
 with open(NOTE, encoding='utf-8') as handle:
  note = handle.read()
 missing = check(note, record)
 for line in missing:
  print('  ' + line)
 print('divergences: %d over %d figure(s) derived from the record'
       % (len(missing), len(expectations(record))))
 return 1 if missing else 0


if __name__ == '__main__':
 sys.exit(main())
