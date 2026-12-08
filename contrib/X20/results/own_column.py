"""Does a head really prefer the column it learned, once the easy columns are
accounted for?

A count of the heads that score highest on their own column has no clean
baseline. A chance of one in five assumes the five columns are equally easy to
predict, and they are not: in prosody every head that misses prefers column 2,
and in accuracy the three that miss prefer columns 0 and 3. Against such a
baseline a count says very little.

So the statistic here removes the row effect, that some heads are simply
better, and the column effect, that some raters are simply easier to predict,
from the five by five matrix of Spearman correlations, and asks only whether
the diagonal is above what those two effects predict. That is a double
centring, and the residual on the diagonal is the own-column preference with
the easy columns taken out.

  python3 own_column.py --self-check
  python3 own_column.py
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RATERS = 5
CONSTRUCTS = ('accuracy', 'fluency', 'prosody')


def matrix_of(rows, construct):
 """The five by five Spearman matrix, heads down and columns across."""
 names = ['rater column %d' % index for index in range(RATERS)]
 out = np.full((RATERS, RATERS), np.nan)
 for down, head in enumerate(names):
  for across, column in enumerate(names):
   found = [row['spearman'] for row in rows
            if row['construct'] == construct
            and row['head_trained_on'] == head
            and row['scored_against'] == column]
   if len(found) != 1:
    raise SystemExit('%s, head %s against %s: %d row(s), expected one'
                     % (construct, head, column, len(found)))
   out[down, across] = found[0]
 return out


def residual(matrix):
 """Row effect and column effect removed. The diagonal is what is left."""
 return (matrix - matrix.mean(1, keepdims=True)
         - matrix.mean(0, keepdims=True) + matrix.mean())


def self_check():
 # A matrix with NO own-column preference, built as a pure row plus column
 # effect, must leave a diagonal of zero. This is the case that would make a
 # count of "seven of fifteen" look like a finding.
 rows = np.array([1.0, 2.0, 3.0, 4.0, 5.0]).reshape(-1, 1)
 columns = np.array([0.5, 0.1, 0.9, 0.2, 0.3]).reshape(1, -1)
 additive = rows + columns
 assert np.abs(np.diag(residual(additive))).max() < 1e-12, (
     'an additive matrix left something on the diagonal')
 # A planted own-column bonus must show up on the diagonal, at 0.8 of its
 # planted size and not at its full size: double centring puts a fifth of any
 # diagonal bonus into the row and column means it removes, so what survives
 # is (1 - 1/5) of it. The residual is therefore a shrunken effect and not an
 # effect size.
 planted = additive + np.eye(RATERS) * 0.04
 found = np.diag(residual(planted))
 assert (found > 0).all(), found
 shrunk = 0.04 * (1 - 1.0 / RATERS)
 assert abs(found.mean() - shrunk) < 1e-12, (found.mean(), shrunk)
 # A bonus on ONE cell off the diagonal must not count as own-column.
 off = additive.copy()
 off[0, 1] += 0.5
 assert np.diag(residual(off))[0] < 0, np.diag(residual(off))
 # The double centring is symmetric in the sense that transposing swaps the
 # roles and leaves the diagonal alone.
 assert np.abs(np.diag(residual(planted))
               - np.diag(residual(planted.T))).max() < 1e-12
 print('self-check ok: a matrix that is only a row effect plus a column '
       'effect leaves a diagonal of exactly zero, a planted own-column bonus '
       'shows at 0.8 of its planted size because double centring removes a '
       'fifth of it, a bonus off the diagonal counts against it '
       'rather than for it, and transposing leaves the diagonal alone')


def main():
 parser = argparse.ArgumentParser()
 parser.add_argument('--self-check', action='store_true')
 parsed = parser.parse_args()
 self_check()
 if parsed.self_check:
  return 0
 with open(os.path.join(HERE, 'raters.json'), encoding='utf-8') as handle:
  rows = json.load(handle)['test']
 out = {
  'schema_version': 'x20-own-column-v1',
  'what_this_is': ('the own-column preference with the row effect and the '
                   'column effect removed from the five by five Spearman '
                   'matrix, read in place of the count of heads that score '
                   'highest on their own column'),
  'why_not_the_count': ('a chance of one in five assumes the five columns '
                        'are equally easy to predict. They are not: in '
                        'prosody every head that misses prefers column 2'),
  'metric': 'Spearman, on the reserved partition',
  'by_construct': {},
 }
 everything = []
 for construct in CONSTRUCTS:
  matrix = matrix_of(rows, construct)
  diagonal = np.diag(residual(matrix))
  everything.extend(diagonal.tolist())
  prefers = []
  for down in range(RATERS):
   best = int(np.argmax(matrix[down]))
   prefers.append({'head': down, 'prefers': best, 'own': best == down})
  out['by_construct'][construct] = {
   'diagonal_residual': diagonal.tolist(),
   'positive': int((diagonal > 0).sum()),
   'of': RATERS,
   'mean': float(diagonal.mean()),
   'prefers': prefers,
   'prefers_own': sum(1 for one in prefers if one['own']),
   'misses_prefer': sorted(set(one['prefers'] for one in prefers
                               if not one['own'])),
  }
 everything = np.asarray(everything)
 out['over_all_three'] = {
  'cells': int(everything.size),
  'positive': int((everything > 0).sum()),
  'mean': float(everything.mean()),
  'lowest': float(everything.min()),
  'highest': float(everything.max()),
  'prefers_own': sum(out['by_construct'][one]['prefers_own']
                     for one in CONSTRUCTS),
 }
 leaf = os.path.join(HERE, 'own-column.json')
 with open(leaf, 'w', encoding='utf-8') as handle:
  json.dump(out, handle, indent=1, sort_keys=True, default=float)
  handle.write('\n')
 for construct in CONSTRUCTS:
  found = out['by_construct'][construct]
  print('  %-9s diagonal %s  positive %d of %d  prefers own %d  misses '
        'prefer %s'
        % (construct,
           ' '.join('%+.4f' % one for one in found['diagonal_residual']),
           found['positive'], found['of'], found['prefers_own'],
           found['misses_prefer']))
 found = out['over_all_three']
 print('  over all three: positive %d of %d, mean %+.4f, prefers own %d of %d'
       % (found['positive'], found['cells'], found['mean'],
          found['prefers_own'], found['cells']))
 print('written to %s' % leaf)
 return 0


if __name__ == '__main__':
 sys.exit(main())
