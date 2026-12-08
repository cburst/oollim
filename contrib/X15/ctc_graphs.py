#!/usr/bin/env python3
"""Exact CTC likelihoods for the graphs GOP-SF needs, with a check against torch.

Only one primitive is implemented, the standard CTC forward over a sequence of
single tokens, because that one can be checked against
`torch.nn.functional.ctc_loss`. Every graph GOP-SF needs is then written as a
sum of such sequences over disjoint path sets, which keeps the arithmetic exact
and leaves no hand-written transition rule to get wrong.

For phone i the substitution and deletion graph is

    P(L_SD(i), O) = sum over p in the inventory of P(canonical with i replaced
                    by p, O)  +  P(canonical with i removed, O)

The two families are disjoint, since one family emits something at position i
and the other does not, so the probabilities add. Substituting the canonical
phone itself is one of the terms, which is why GOP-SF is never positive.

The forward is batched over the candidates: one pass over the frames, with
numpy over the whole candidate set, and the blank-skipping transition masked
per candidate. Without the batching this would be one pass per candidate phone.

Forward variables are normalized at every frame and the normalizer is
accumulated, which is what the protocol of this module asks for.
"""
import numpy as np

NEG = -np.inf


def _logaddexp_many(arrays):
 out = arrays[0]
 for other in arrays[1:]:
  out = np.logaddexp(out, other)
 return out


def sequence_log_likelihood(log_probs, targets, blank_id):
 """Batched standard CTC forward. targets is (batch, length) of token ids.

 Returns the log likelihood per row. Rows may hold different tokens but must
 share the length, which is what the substitution graphs need.
 """
 log_probs = np.asarray(log_probs, float)
 targets = np.atleast_2d(np.asarray(targets, int))
 frames, _ = log_probs.shape
 batch, length = targets.shape
 if length == 0:
  return log_probs[:, blank_id].sum() * np.ones(batch)
 states = 2 * length + 1
 emit = np.empty((frames, batch, states))
 emit[:, :, 0::2] = log_probs[:, blank_id][:, None, None]
 emit[:, :, 1::2] = log_probs[:, targets.reshape(-1)].reshape(frames, batch, length)
 # The skip from one token straight to the next is allowed only when they differ.
 differs = np.ones((batch, length), bool)
 differs[:, 1:] = targets[:, 1:] != targets[:, :-1]

 alpha = np.full((batch, states), NEG)
 alpha[:, 0] = emit[0, :, 0]
 alpha[:, 1] = emit[0, :, 1]
 total = np.zeros(batch)
 for t in range(1, frames):
  previous = alpha
  stay = previous
  back = np.concatenate([np.full((batch, 1), NEG), previous[:, :-1]], axis=1)
  skip = np.concatenate([np.full((batch, 2), NEG), previous[:, :-2]], axis=1)
  allowed = np.zeros((batch, states), bool)
  allowed[:, 1::2] = differs                     # token states only
  skip = np.where(allowed, skip, NEG)
  alpha = _logaddexp_many([stay, back, skip]) + emit[t]
  shift = np.max(alpha, axis=1)
  shift = np.where(np.isfinite(shift), shift, 0.0)
  alpha = alpha - shift[:, None]
  total += shift
 return total + np.logaddexp(alpha[:, -1], alpha[:, -2])


def gop_sf(log_probs, canonical, blank_id, inventory):
 """GOP-SF per canonical phone, by the sum of disjoint graphs above."""
 canonical = np.asarray(canonical, int)
 reference = float(sequence_log_likelihood(log_probs, canonical[None, :], blank_id)[0])
 scores = np.empty(len(canonical))
 for i in range(len(canonical)):
  substituted = np.repeat(canonical[None, :], len(inventory), axis=0)
  substituted[:, i] = inventory
  parts = sequence_log_likelihood(log_probs, substituted, blank_id)
  deleted = np.delete(canonical, i)
  parts = np.append(parts, sequence_log_likelihood(log_probs, deleted[None, :], blank_id)[0])
  scores[i] = reference - float(_logaddexp_many([np.array(v) for v in parts]))
 return scores, reference


def check_against_torch(seed=0, frames=36, tokens=7, length=5, tolerance=1e-6):
 """The primitive against torch, and the properties GOP-SF must satisfy."""
 import torch
 rng = np.random.default_rng(seed)
 logits = rng.normal(0, 2, (frames, tokens))
 shifted = logits - logits.max(-1, keepdims=True)
 log_probs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))

 worst = 0.0
 for trial in range(12):
  target = rng.integers(1, tokens, length)
  mine = float(sequence_log_likelihood(log_probs, target[None, :], 0)[0])
  theirs = -float(torch.nn.functional.ctc_loss(
      torch.from_numpy(log_probs).unsqueeze(1), torch.from_numpy(target).unsqueeze(0),
      torch.tensor([frames]), torch.tensor([length]), blank=0, reduction='sum',
      zero_infinity=False))
  worst = max(worst, abs(mine - theirs))
 if worst > tolerance * 10:
  raise ValueError(f'the forward disagrees with torch ctc_loss by {worst}')

 # repeated tokens exercise the masked skip
 repeated = np.array([3, 3, 4, 4, 4], int)
 mine = float(sequence_log_likelihood(log_probs, repeated[None, :], 0)[0])
 theirs = -float(torch.nn.functional.ctc_loss(
     torch.from_numpy(log_probs).unsqueeze(1), torch.from_numpy(repeated).unsqueeze(0),
     torch.tensor([frames]), torch.tensor([len(repeated)]), blank=0, reduction='sum',
     zero_infinity=False))
 repeat_gap = abs(mine - theirs)
 if repeat_gap > tolerance * 10:
  raise ValueError(f'the forward disagrees with torch on repeated tokens by {repeat_gap}')

 # the batched path must equal one row at a time
 batch = rng.integers(1, tokens, (5, length))
 together = sequence_log_likelihood(log_probs, batch, 0)
 apart = np.array([sequence_log_likelihood(log_probs, row[None, :], 0)[0] for row in batch])
 batch_gap = float(np.abs(together - apart).max())
 if batch_gap > tolerance:
  raise ValueError(f'the batched forward disagrees with the single rows by {batch_gap}')

 canonical = np.array([2, 5, 3, 6], int)
 scores, _ = gop_sf(log_probs, canonical, 0, np.arange(1, tokens))
 if np.any(scores > tolerance):
  raise ValueError(f'GOP-SF must not be positive, got {scores.max()}')
 print(f'CTC graph check ok: against torch {worst:.2e} over 12 sequences, '
       f'{repeat_gap:.2e} on repeated tokens, batched against single {batch_gap:.2e}, '
       f'and the {len(scores)} GOP-SF values are at or below zero (max {scores.max():.2e})')
 return {'torch_gap': worst, 'repeat_gap': repeat_gap, 'batch_gap': batch_gap,
         'max_score': float(scores.max())}


def enumerate_log_likelihood(log_probs, targets, blank_id):
 """The same likelihood by brute force, for the smallest cases.

 Enumerates every path of length T over the vocabulary, collapses repeats,
 removes the blank, and sums the probability of the paths whose result equals
 the target. This depends on no library and on no recurrence, so it is the
 check that does not share a possible mistake with the forward algorithm.

 Only usable for a handful of frames and tokens: the work is V to the power T.
 """
 import itertools
 log_probs = np.asarray(log_probs, float)
 frames, vocabulary = log_probs.shape
 targets = tuple(int(v) for v in np.asarray(targets).reshape(-1))
 total = -np.inf
 for path in itertools.product(range(vocabulary), repeat=frames):
  collapsed = []
  for k, v in enumerate(path):
   if k == 0 or v != path[k - 1]:
    collapsed.append(v)
  if tuple(v for v in collapsed if v != blank_id) != targets:
   continue
  value = sum(log_probs[t, v] for t, v in enumerate(path))
  total = np.logaddexp(total, value)
 return float(total)


def check_against_enumeration(seed=1, frames=7, tokens=3, length=2, tolerance=1e-9):
 """The forward against exhaustive enumeration, which the protocol requires.

 The comparison against the library is in `check_against_torch`. This one
 shares nothing with either implementation, so a recurrence that is wrong in the
 same way as the library would still be caught here.
 """
 rng = np.random.default_rng(seed)
 worst = 0.0
 cases = 0
 for trial in range(6):
  logits = rng.normal(0, 1.5, (frames, tokens))
  shifted = logits - logits.max(-1, keepdims=True)
  log_probs = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
  target = rng.integers(1, tokens, length)
  mine = float(sequence_log_likelihood(log_probs, target[None, :], 0)[0])
  theirs = enumerate_log_likelihood(log_probs, target, 0)
  if not np.isfinite(theirs):
   continue
  cases += 1
  worst = max(worst, abs(mine - theirs))
 if not cases:
  raise ValueError('no enumerated case had a path, so nothing was compared')
 if worst > tolerance:
  raise ValueError(f'the forward disagrees with exhaustive enumeration by {worst}')
 print(f'CTC enumeration check ok: the forward agrees with exhaustive enumeration of '
       f'all {tokens ** frames} paths to {worst:.2e} over {cases} cases')
 return {'cases': cases, 'worst': worst, 'paths_per_case': tokens ** frames}


if __name__ == '__main__':
 import json
 out = {'torch': check_against_torch(), 'enumeration': check_against_enumeration()}
 print(json.dumps(out, indent=1, default=float))
