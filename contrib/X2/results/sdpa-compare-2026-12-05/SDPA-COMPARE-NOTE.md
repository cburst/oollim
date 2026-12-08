# The released attention path against this module A1, over 2,500 recordings

Read at 14:57 on 5 December 2026, and first read at 20:49 on 4 December with
the same result. The records of that first reading are on the evidence branch.
The protocol and its four predictions are in
`contrib/X2/SDPA-COMPARISON-PROTOCOL.md` and were committed on 4 December,
before any figure of either reading existed. This is the reading amendment 11
said was owed.

The protocol is the version committed before the first reading, with the word
naming who raised an objection replaced in 1 place. No prediction changed.

## The result

**The two implementations produce identical features. Every block and every
construct differs by exactly zero on every one of the 2500 recordings.**

| block | columns | largest difference | rows at exactly zero |
|---|---|---|---|
| `xlsr` | 2048 | exactly zero | 2500 of 2500 |
| `xeus` | 2048 | exactly zero | 2500 of 2500 |
| `phoneticxeus` | 2048 | exactly zero | 2500 of 2500 |
| `ipa` | 17 | exactly zero | 2500 of 2500 |

| construct | largest difference | over the release threshold of 0.0001 |
|---|---|---|
| accuracy | exactly zero | 0 of 2500 |
| fluency | exactly zero | 0 of 2500 |
| prosody | exactly zero | 0 of 2500 |

The two feature stores are also **byte for byte identical**, same sha256 and
same size, written ten hours apart into different directories with different
inodes. That is a stronger statement than the table only if `numpy.savez` is
deterministic, so that was tested rather than assumed: two archives of the same
arrays written 1.2 s apart have the same sha256, so npz carries no timestamp
and identical bytes mean identical arrays. The table is read from the arrays by
`contrib/X2/sdpa_compare.py` and does not depend on the file identity.

## Three of the four predictions failed

| prediction | outcome |
|---|---|
| 1. the XLS-R block differs by exactly zero, as the control | **holds**, 2,500 of 2,500 rows at zero |
| 2. the PhoneticXeus block is where a difference is most likely, because only there do the two run genuinely different SDPA implementations | **fails**: exactly zero |
| 3. the XEUS block may differ at the scale the release reports, around 1e-06 | **fails**: exactly zero |
| 4. the difference grows with duration, the release's own two points going from 0.66 to 13.1 per cent of its threshold | **fails**: there is no difference to grow. Every duration band, from under 2 s to the one recording over 20 s, reads zero |

A failed prediction is reported as a failed prediction. Three of four is worth
stating plainly: the reasoning behind them was about which code runs, and the
answer turned out to be about what that code computes. On the plain
`MultiHeadedAttention` instances, which is all 38 this corpus reaches, both
paths end in the same `scaled_dot_product_attention` call with the same
arguments, so the arithmetic is not merely equivalent, it is the same
arithmetic. What the predictions anticipated was two implementations. What the
corpus contains is two routes to one.

## What this does and does not license

- It is a corpus-wide reading of **this corpus**, all 2,500 recordings of the
  training partition, against the release's own two inputs. The release's statement that
  its checks establish "numerical preservation on the tested inputs, not
  corpus-wide statistical equivalence" is now answered for these recordings.
- It says nothing about the relative-position classes. The protocol predicted
  that branch would never fire here and the record agrees, 38 patched and 0
  refused over 89,300 attention forwards, so the release's hand-built relative
  bias is **untested by this reading**. That is the one place a difference could
  still live, and a corpus with those classes would be needed to look.
- No timing and no memory figure comes out of this. Both passes carried
  `--not-a-measurement` with a reason.

## Two things the records say that the protocol claimed otherwise

Found while reading the two receipts, and recorded because the protocol said
the conditions were matched and one of them was not.

- **`OMP_NUM_THREADS`.** The patch pass records `omp_num_threads` of `"4"` and
  the release pass records `null`. The protocol's control section lists
  OMP_NUM_THREADS 4 among the conditions "the release pass was launched with
  every one of" matched. It was not. Both passes do record `threads` 4 and
  `interop_threads` 4, set through the torch API, and the control came back at
  exactly zero over 2,500 recordings, so nothing here turns on it. The claim
  was still wider than the record.
- **The runner changed between the two passes.** `runner_sha256` is
  sha256 `46b73bc1476d73df` for the patch pass and sha256 `b12753e1f6a9ad11`
  for the release
  pass, because the release path and the cache-key fix were committed between
  them. The diff over that range is 140 insertions and 3 deletions, all of it
  the release path except one counting function that reads a live runtime's
  counters for the progress line. No feature computation of the patch path is
  touched. The cache keys differ by `"implementation": "release"`, so neither
  pass could have read the other's vectors, which was worth checking because a
  bitwise identity is exactly what a shared cache would also produce.

## Files

- `comparison.json`, the record, written by `contrib/X2/sdpa_compare.py`
- `compare.log`, the run, which is on the evidence branch at the same path
- `check_figures.py`, which derives every figure above from the record and
  refuses a note of zeroes against a record that holds a difference

