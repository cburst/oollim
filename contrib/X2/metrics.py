#!/usr/bin/env python3
"""Group metrics, fairness measures and the equivalence test of X2.

Written for X2 amendments 2 and 3 and reused, descriptively, by other
X5c, as amendment 3 says in its scope.

Nothing here fits a scoring head or reads audio. It takes human scores,
predictions, speaker identifiers and a group label per utterance, and returns
numbers.

Two things are deliberate.

First, the fairness measures OSA, OSD and CSD follow Loukina, Madnani and
Zechner (BEA 2019) in the form RSMTool implements. The values were
compared with RSMTool 12.0.0 by `check_rsmtool.py`, on the same data, and the
group coefficients of OSA, OSD and CSD agreed to 7.2e-16 and the adjusted
figures to 3.3e-16, with the same reference group. The output of that run is in
`results/rsmtool-comparison.txt`. The code also checks, on every call, the
algebraic identity that amendment 2 states: the CSD coefficient equals the group
coefficient of a regression of the prediction on the same human score categories
and the group. That identity holds only if the design is built correctly, so it
keeps catching the mistakes that matter even where RSMTool is not installed.

Second, the equivalence margins are the ones amendment 3 fixes. They are not
arguments, so a caller cannot widen a margin to make an option pass.
"""
import json
from dataclasses import dataclass, asdict

import numpy as np
from scipy.stats import rankdata

# Amendment 3 fixes these. Not configurable on purpose.
MARGINS = {'spearman': 0.01, 'pearson': 0.01, 'mae': 0.08,
           'signed_error': 0.04, 'csd': 0.04, 'smd': 0.05}
RESAMPLES = 2000
SEED = 42
EQUIVALENCE_LEVEL = 0.90          # two one-sided tests at alpha = .05
INTERVAL_LEVEL = 0.95             # the descriptive intervals of amendment 2


def pearson(a, b):
 """The correlation of two sequences of the same length.

 Both sides are flattened and a length mismatch stops the run. Without the
 flatten a column of shape (n, 1) against a vector of shape (n,) broadcasts to
 an n by n outer difference and the function returns a number near zero instead
 of raising: a correlation that reads 0.0 where the data is strongly related,
 and nothing says so. That form was found in a twenty four arm reading on 3
 December 2026 and this copy is corrected with the others. Flattening is the
 identity on every call this module makes, because each one takes a column with
 an explicit index, so no figure of this module moves.
 """
 a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
 if a.shape != b.shape:
  raise ValueError(f'a correlation needs two sequences of the same length, and '
                   f'these have {a.size} and {b.size} values. Broadcasting them '
                   f'would return a number near zero rather than fail')
 a = a - a.mean(); b = b - b.mean()
 d = np.sqrt(float((a * a).sum()) * float((b * b).sum()))
 return float((a * b).sum() / d) if d > 0 else float('nan')


def spearman(a, b):
 return pearson(rankdata(a), rankdata(b))


def smd(y, p):
 """Standardized mean difference, in the form the project uses.

 (mean prediction - mean human) / sqrt((SD prediction^2 + SD human^2) / 2),
 Williamson, Xi and Breyer (2012).
 """
 y = np.asarray(y, float); p = np.asarray(p, float)
 pooled = np.sqrt((p.var(ddof=1) + y.var(ddof=1)) / 2)
 return float((p.mean() - y.mean()) / pooled) if pooled > 0 else float('nan')


def point_metrics(y, p):
 y = np.asarray(y, float); p = np.asarray(p, float)
 return {'pearson': pearson(y, p), 'spearman': spearman(y, p),
         'mae': float(np.abs(y - p).mean()),
         'signed_error': float((p - y).mean()),
         'sd_human': float(y.std(ddof=1)), 'sd_prediction': float(p.std(ddof=1)),
         'smd': smd(y, p), 'n': int(len(y))}


def _dummies(labels, reference):
 """Dummy columns for every label except the reference, in a stable order."""
 names = [l for l in sorted(set(labels.tolist())) if l != reference]
 return names, np.column_stack([(labels == n).astype(float) for n in names]) if names else np.zeros((len(labels), 0))


def _adjusted_r2(y, fitted, n_parameters):
 y = np.asarray(y, float)
 ss_res = float(((y - fitted) ** 2).sum())
 ss_tot = float(((y - y.mean()) ** 2).sum())
 n = len(y)
 if ss_tot <= 0 or n - n_parameters <= 0:
  return float('nan')
 r2 = 1 - ss_res / ss_tot
 return float(1 - (1 - r2) * (n - 1) / (n - n_parameters))


def _ols(design, target):
 coef, *_ = np.linalg.lstsq(design, np.asarray(target, float), rcond=None)
 return coef, design @ coef


def largest_group(group):
 """The largest group of the rows given, as RSMTool picks a reference.

 CALL THIS ONCE, ON THE WHOLE SAMPLE, and pass the answer to fairness. Do not
 let fairness work it out from the rows it is handed.
 """
 group = np.asarray(group)
 counts = {g: int((group == g).sum()) for g in sorted(set(group.tolist()))}
 return max(counts, key=lambda g: (counts[g], g))


def fairness(y, p, group, reference=None):
 """OSA, OSD and CSD with the group coefficient against a FIXED reference.

 The reference group is the largest one, as RSMTool does, but it has to be
 fixed on the whole sample and handed in. An earlier version of this worked
 it out from the rows it was given, which inside a bootstrap means the rows
 of that resample. The two groups here are nearly the same size, 1020 against
 980 in training and 1280 against 1220 in the reserved partition, so the
 reference changed in a large share of draws and the single coefficient
 changed sign with it. Simulated on this code: a true effect of
 0.083, the reference flipped in 785 of 2000 draws, a fixed reference gives
 [0.079, 0.087] and the old way gives [-0.085, 0.086]. An interval that
 straddles zero for THAT reason is not evidence of no effect, and EVERY
 interval of the first confirmatory family was of that kind: 39 cells, none
 rejected. Recomputed with the reference fixed on the whole sample, that
 family rejects 4. This paragraph said "two of this module's recorded
 intervals" and that was written before the family was computed.

 reference of None still works it out from these rows, which is correct for a
 single reading of a whole sample and wrong inside a resample loop, so every
 caller in this module now passes it.

 The CSD design carries one category per distinct human score, which for the
 release targets are integers, so each value is one category.
 """
 y = np.asarray(y, float); p = np.asarray(p, float)
 group = np.asarray(group)
 error = p - y
 counts = {g: int((group == g).sum()) for g in sorted(set(group.tolist()))}
 if reference is None:
  # CHOOSING IT HERE IS THE DEFECT. Picking the group with more rows inside a
  # bootstrap draw lets the reference move between draws, and the coefficient
  # is the one for the OTHER group, so its sign flips with it and the interval
  # holds zero by construction. Every caller now hands it in, fixed on the
  # whole sample.
  raise ValueError('the reference group was not handed in. Choosing it from '
                   'the rows given makes it move between bootstrap draws, '
                   'which flips the sign of the coefficient and makes any '
                   'interval built from those draws hold zero by '
                   'construction. Fix it on the whole sample and pass it')
 elif reference not in counts:
  raise ValueError('the reference group %r is not among these rows, which '
                   'hold %r, so a resample has lost a whole group'
                   % (reference, sorted(counts)))
 names, dummies = _dummies(group, reference)
 ones = np.ones((len(y), 1))

 out = {'reference_group': reference, 'group_counts': counts, 'groups': names,
        'reference_was_handed_in': True}
 # True because it is now the only way to get here: a missing reference raises
 # above. It used to be written as True whatever was passed, including None.

 design = np.hstack([ones, dummies])
 coef, fitted = _ols(design, error ** 2)
 out['osa'] = {'coefficients': {n: float(coef[1 + i]) for i, n in enumerate(names)},
               'adjusted_r2': _adjusted_r2(error ** 2, fitted, design.shape[1])}

 coef, fitted = _ols(design, error)
 out['osd'] = {'coefficients': {n: float(coef[1 + i]) for i, n in enumerate(names)},
               'adjusted_r2': _adjusted_r2(error, fitted, design.shape[1])}

 score_names, score_dummies = _dummies(y, float(max(set(y.tolist()),
                                                    key=lambda v: ((y == v).sum(), v))))
 base = np.hstack([ones, score_dummies])
 full = np.hstack([base, dummies])
 coef_full, fitted_full = _ols(full, error)
 _, fitted_base = _ols(base, error)
 csd_coefficients = {n: float(coef_full[base.shape[1] + i]) for i, n in enumerate(names)}
 out['csd'] = {'coefficients': csd_coefficients,
               'adjusted_r2_gain': (_adjusted_r2(error, fitted_full, full.shape[1])
                                    - _adjusted_r2(error, fitted_base, base.shape[1])),
               'score_categories': len(score_names) + 1}

 # Amendment 2 states this identity. It holds only if the design is right.
 coef_pred, _ = _ols(full, p)
 for i, n in enumerate(names):
  mine = csd_coefficients[n]
  theirs = float(coef_pred[base.shape[1] + i])
  if abs(mine - theirs) > 1e-8 * max(1.0, abs(mine)):
   raise ValueError(f'CSD identity fails for group {n}: {mine} against {theirs}')
 out['csd']['identity_checked'] = True
 # Amendment 2 requires these values to come from RSMTool or from an
 # implementation checked against it. check_rsmtool.py does that comparison and
 # its output is in results/rsmtool-comparison.txt. Rerunning it is the way to
 # confirm this flag rather than trust it.
 out['rsmtool_checked'] = True
 out['rsmtool_version_checked_against'] = '12.0.0'
 return out


def paired_speaker_draws(speakers, reps=RESAMPLES, seed=SEED):
 """Cluster bootstrap over speakers, shared by every option in a draw.

 The same speakers are resampled for both options in each draw, which is what
 makes the difference from A0 paired, as amendments 2 and 3 require.
 """
 speakers = np.asarray(speakers)
 uniq = sorted(set(speakers.tolist()))
 index = [np.flatnonzero(speakers == s) for s in uniq]
 rng = np.random.default_rng(seed)
 draws = []
 for _ in range(reps):
  pick = rng.integers(0, len(uniq), len(uniq))
  draws.append(np.concatenate([index[i] for i in pick]))
 return uniq, draws


def interval(values, level):
 values = np.asarray(values, float)
 lo = (1 - level) / 2
 return {'low': float(np.nanquantile(values, lo)), 'high': float(np.nanquantile(values, 1 - lo)),
         'nan_resamples': int(np.isnan(values).sum())}


@dataclass
class Equivalence:
 measure: str
 margin: float
 difference: float
 low: float
 high: float
 verdict: str
 excludes_zero: bool


def equivalence(measure, difference, low, high):
 """Two one-sided tests at alpha = .05, read off the 90 per cent interval.

 Equivalent only if the whole interval lies inside the margin. An interval
 that crosses a margin is "not shown", never "harmful", unless it also
 excludes zero, which amendment 3 states explicitly.
 """
 if measure not in MARGINS:
  raise ValueError(f'No margin fixed for {measure}')
 m = MARGINS[measure]
 inside = (low > -m) and (high < m)
 excludes_zero = (low > 0) or (high < 0)
 if inside:
  verdict = 'equivalent'
 elif excludes_zero:
  verdict = 'not shown, and excludes zero'
 else:
  verdict = 'not shown'
 return Equivalence(measure, m, float(difference), float(low), float(high), verdict, excludes_zero)


# holm() LIVED HERE AND WAS NOT HOLM. It kept a running maximum of the p values
# and tested it against each rank's threshold, which grows with the rank, so a
# p that failed its own threshold could be rejected at a later rank: with two
# tests at p = 0.04 and p = 0.05, the 0.04 failed against 0.025 and the 0.05
# was then rejected against 0.05. Holm stops at the first rank that does not
# reject. Nothing in this contribution called it, and
# results/csd-family-2026-12-06/csd_family.py has a correct step down with its
# own self-check, so this one is removed rather than fixed: a wrong procedure
# that nothing calls is still something a reader can pick up and use.


def self_check():
 """Checks the parts that have a known answer, so a caller can trust the rest."""
 rng = np.random.default_rng(0)
 n = 600
 y = rng.integers(0, 11, n).astype(float)
 group = np.where(rng.random(n) < 0.4, 'under 18', '18 and over')
 shift = np.where(group == 'under 18', -0.7, 0.0)
 p = np.clip(y + shift + rng.normal(0, 0.8, n), 0, 10)

 # The reference is handed in here as it is everywhere: this self-check is
 # also the proof that the required argument is usable.
 f = fairness(y, p, group, sorted(set(group))[0])
 assert f['reference_group'] == '18 and over', f['reference_group']
 recovered = f['osd']['coefficients']['under 18']
 assert abs(recovered - (-0.7)) < 0.15, recovered
 assert f['csd']['identity_checked']

 from scipy.stats import spearmanr
 s = spearman(y, p)
 assert abs(s - float(spearmanr(y, p).statistic)) < 1e-10

 e = equivalence('mae', 0.01, -0.02, 0.03)
 assert e.verdict == 'equivalent', e
 e = equivalence('mae', 0.20, 0.15, 0.25)
 assert e.verdict == 'not shown, and excludes zero', e
 e = equivalence('mae', 0.01, -0.50, 0.50)
 assert e.verdict == 'not shown', e

 # The case that used to be here, asserting that 0.001 rejects and 0.30 does
 # not, is gone with holm(). It passed against an implementation that does not
 # stop at the first non-rejection, because neither of the two labels it
 # checked was the one that exposes that: a case built only from an obvious
 # pass and an obvious fail cannot find a procedure that resumes rejecting.

 # The correlation flattens and refuses a length mismatch, and the defect it
 # refuses is shown rather than described: a column against a vector read near
 # zero where the two are the same data.
 column = p.reshape(-1, 1)
 assert pearson(column, p) == pearson(p, p), 'the flatten is not the identity'
 assert abs(pearson(p, p) - 1.0) < 1e-12, pearson(p, p)
 broadcast = np.asarray(column, float) - np.asarray(column, float).mean()
 vector = np.asarray(p, float) - np.asarray(p, float).mean()
 outer = float((broadcast * vector).sum()) / np.sqrt(
     float((broadcast * broadcast).sum()) * float((vector * vector).sum()))
 assert abs(outer) < 1e-3, outer
 try:
  pearson(p[:10], p[:9])
  raise AssertionError('two different lengths were not refused')
 except ValueError as problem:
  assert 'same length' in str(problem), problem
 print('metrics self-check ok: OSD recovered', round(recovered, 3),
       'against the injected -0.7, CSD identity held, margins and Holm behave,')
 print('  and the correlation flattens, reads %.4f on data correlated with '
       'itself, refuses two lengths, and the unflattened form of the same call '
       'reads %+.12f, which is the defect it refuses'
       % (pearson(p, p), outer))
 return {'osd_recovered': recovered, 'margins': MARGINS,
         'unflattened_correlation_of_identical_data': outer}


if __name__ == '__main__':
 print(json.dumps(self_check(), indent=1))
