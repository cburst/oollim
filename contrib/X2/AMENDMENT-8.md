## Amendment 8, 1 December 2026

Recorded after every measurement this module has filed and before the next one.
It changes no target, no arm, no measure and no decision rule. It records that
the measuring host changed, fixes what that does to the figures already filed,
and names one thing the change breaks that has to be settled before the next
cost measurement.

### What changed in the machine, and what did not

Read by `contrib/X2/host.py` on 1 December 2026 into
`contrib/X2/results/HOST-2026-12-01.json`, beside the block of 18 November in
`contrib/X2/results/HOST.json`, which is unchanged and stays where it is.

| fact | 18 November 2026 | 1 December 2026 |
|---|---|---|
| processor | Intel Core i5-10400F, 1 socket, 6 cores, 12 threads | the same |
| instruction sets | avx, avx2, f16c, fma present. avx512f, avx512_vnni, avx_vnni absent | the same |
| memory | 15.52 GiB | 23.37 GiB |
| swap | 11.88 GiB | 13.84 GiB |
| card | NVIDIA GeForce GTX 1660 SUPER, 6144 MiB, capability 7.5 | NVIDIA GeForce RTX 5060 Ti, 16311 MiB, capability 12.0 |
| driver | 610.57.04 | the same |
| kernel | Linux 6.18.44-1-lts | the same |
| host digest | `6f52df7545d5ad66` | `82f98147e720227c` |

The driver is the same string in both blocks, so the card changed under a driver
that did not. The processor is the identical part, down to the absent instruction
sets. So the
reading this module has about those instructions, that dynamic int8
quantization costs 73.3 per cent more time per recording on a host with avx and
avx2 and no VNNI, is a reading of this processor and it did not move.

### No cost figure crosses between the two hosts, and the reason is the memory

A figure of one host and a figure of the other do not go in one table, and that
holds for a peak and for a time alike. The reason is not the processor, which is
the same, it is the memory, and it is specific rather than a precaution.

Every peak this module reports rests on an argument about how close the host sat
to its limit. `results/HOST-NOTE.md` and `results/A1A3-REDO-NOTE.md` state it: a
high water mark read while the kernel is reclaiming is a lower bound and not a
peak, so a peak is only a peak on a quiet machine with room to spare. How much
room there was is a fact about a 15.52 GiB host. The same run on a 23.37 GiB
host is further from the limit, so the suppression that argument guards against
is less likely, and a figure that is less suppressed is not comparable with one
that is more suppressed. That is a difference in the measurement and not in the
option.

Time follows the memory here and not the processor. The same note records that
four readings of the same 120 s test on the old host spanned 27.0 s, about 17
per cent, with the order by thread count inverting between passes. A machine
with 7.85 GiB more of memory pages differently, and the span of a time on this
host is itself unmeasured.

So any new cost measurement of this module starts with a baseline of arm A0 read
on this host, the six protocol durations from 15 to 120 s at four threads on a
quiet machine, and every option after it is read against that baseline and not
against the one of 18 November.

### The ceiling keeps its value and loses its meaning

The process ceiling stays what it was, `systemd-run --user --scope -p
MemoryMax=11G -p MemorySwapMax=0`, and this amendment does not change it. What
changed is what it is a ceiling of. On the old host 11 GiB was 71 per cent of
the machine, so a run that approached it also crowded the host, which is what
the ceiling existed to stop: on 19 November a run without it took the machine to
zero available and destroyed an hour of queue. On this host 11 GiB is 47 per
cent, so a run that fits inside it leaves 12 GiB untouched and cannot crowd the
host at all.

One figure already filed changes status because of this. `results/no-hook-arm/
NO-HOOK-NOTE.md` reports that the release without the memory hook does not
complete a 120 s call under the ceiling, against the option completing at 5.631
GiB. That exit 137 was a fact about the ceiling and not about the machine on the
old host too, and the note says the ceiling is why. On this host it is more
visibly so, because 23.37 GiB might hold what 11 GiB refused. The figure stands
as what it is, a kill at a stated ceiling, and the comparison it carries stands
with it. What does not follow from it is a claim that the baseline cannot score a
120 s recording on this hardware, and nothing in this module has ever claimed
that.

No new arm runs without the ceiling. A measurement taken with more headroom than
another is the problem this amendment is about, so the ceiling is what keeps the
two hosts measuring the same thing, and it is now the only thing that does.

### The determinism of the notes is unchanged, measured and not assumed

The work that produces features rather than costs is bitwise determined, so it
does transfer, and it was tested on this host before this amendment was written
rather than after.

The store probe of 19 November was run again, byte for byte the same except for
its output directory. Arm A0 agrees with the X4 store in 24 readings of exactly
0.0, four blocks on each of six recordings, with no failure, in
`results/store-probe-2026-12-01/probe-A0-report.json`. The control arm, A1
forced onto the four blocks including the three it reaches, stopped at the first
recording with 1.907e-06 on `xeus`, in
`results/store-probe-2026-12-01/probe-A1-caught.log`.

That control figure is the same digit as the one of 19 November, in
`results/store-probe/probe-A1-caught.log`, on the same recording and the same
block. So the instrument still detects, and what it detects did not move with
the hardware, which is what an identical processor running identical arithmetic
should give. A check that cannot fail is not a check, and this one was shown to
fail on this machine before any pass was allowed to rest on it.

### What this breaks, which is not settled here

The guard that ties a result to its host now refuses on this machine, and that
is the guard working. `host.refuse_unless_committed` reads the host and refuses
unless the committed block is this one, and the block it is pointed at is the
one of 18 November:

    the host digest reads 82f98147e720227c and the facts of
    contrib/X2/results/HOST.json give 6f52df7545d5ad66, so a result written
    here does not belong under that block

Two callers name that path directly, `contrib/X2/persistent_timing.py` line 141
and `contrib/X13/gpu_timing.py` line 410. Both refuse at second zero on this
machine as they stand. Passing the dated block to the same function is accepted,
which was tested, so the block is in the form the guard expects and the problem
is only which block a caller asks for.

This amendment does not choose between the two ways to settle that, because
either is a change to code that has already produced filed results and neither
is needed until the next cost measurement runs.

- Point each caller at the dated block. One line each, and the next host change
  needs the same edit again.
- Let the guard select among the committed blocks of a module and refuse when
  none of them is this host. The refusal property is kept, the old block stays
  as the block of the machine that produced the old results, and a host change
  then adds a file instead of editing code. It is a change to `host.py`, which
  is the same file byte for byte in X2, X13 and X18, so it lands in three
  modules at once and its self-check gains the two cases.

Until one of them is taken, no cost measurement of this module can be filed, and
that is the correct behaviour rather than an obstacle.

### Nothing already filed changes

No result file, no log, no note and no figure of 18 or 19 November is altered by
this amendment. The block of that host stays at `contrib/X2/results/HOST.json`
and every figure filed under it keeps naming it. This amendment adds a second
block, a second store probe and this text, and changes nothing else.
