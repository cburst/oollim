# Retaking the configuration 2 cost figures on configuration 1

Written on 4 December 2026 and corrected on 5 December 2026, in both cases
**before the window opens and before any figure of this retake exists**. The
corrections are listed at the end, because this file was committed and pushed
in its wrong form and a protocol that is quietly rewritten is not a protocol.

Nine of this module's fifty nine cost files are attributed to configuration 2,
an RTX 5060 Ti host with 23.37 GiB of memory, digest `82f98147`. **Eight of the
nine are cost records and are what this retake replaces.** The ninth is
`results/HOST-2026-12-01.json`, the host block of that machine itself, which is
not retaken and not deleted: it is the evidence of what the eight were measured
on, and configuration 1 already has its own block in `results/HOST.json`, whose
digest the returned card reproduced bit for bit. Every other cost figure of the
module is from configuration 1, a GTX 1660 SUPER host with 15.52 GiB, digest
`6f52df75`. `COST-FIGURE-HOSTS.md` carries the attribution of all fifty nine.

The point of the retake is not the verdict, which holds either way and is
argued in that note. It is the table: the module would stop carrying a two host
cost table at all.

## What the two hosts share, which is why this is a retake and not a new study

Both hosts have the same processor, an i5-10400F with 6 cores and 12 threads,
read from `results/HOST.json` and `results/HOST-2026-12-01.json`. Every one of
these passes is CPU float32 and records `device: cpu`, so the card does not
enter the arithmetic. What differs is the installed memory, 15.52 GiB against
23.37, and the card, which these passes do not use.

## The arms, matched to the figures being replaced

Six durations, 15 30 45 60 90 120 seconds, four threads, a 15 s warmup call
made and discarded, one ladder at a time and never two at once.

**Seven of the eight ran under `MemoryMax=11G` with `MemorySwapMax=0` and one
did not.** `cost-A0-no-ceiling.json` records `cgroup_memory_max: max` and is
the no-ceiling arm by name and by purpose, so it is retaken **without** the
ceiling. Running it under one would not be a retake of it, and the arm it
belongs to would be gone from the table.

| arm | replicates | ceiling | figure being replaced |
|---|---|---|---|
| A0, the release with E1 applied | 2 | 11 GiB, swap denied | `results/a0-baseline-2026-12-02/cost-A0{,-b}.json` |
| A0, the same ladder with no ceiling | 1 | **none** | `results/a0-baseline-2026-12-02/cost-A0-no-ceiling.json` |
| A0 without E1 | 1 | 11 GiB, swap denied | `results/ladders-2026-12-02/cost-A0-no-e1.json` |
| A1 | 2 | 11 GiB, swap denied | `results/ladders-2026-12-02/cost-A1{,-b}.json` |
| A3 | 2 | 11 GiB, swap denied | `results/ladders-2026-12-02/cost-A3{,-b}.json` |

The no-ceiling arm is run last of the eight. Without a ceiling nothing bounds
it but the installed memory, and on configuration 1 that is 15.52 GiB against
the 23.37 it had when it peaked at 8.225 GiB, so it is the one arm of the eight
that could reach for more than the machine has. It is run when nothing else of
mine is in flight and when the other job's window has not yet been handed
back.

**The swap cap is in none of the eight records.** `options.environment()` read
`memory.max` and not `memory.swap.max`, so a record under `MemorySwapMax=0`
and a record under the default looked the same. That it was denied in the
configuration 2 window is stated in the prose of
`a0-baseline-2026-12-02/BASELINE-NOTE.md` and
`ladders-2026-12-02/LADDERS-NOTE.md`, which is where it has to be read from for
those eight. For the retake it is read from the cgroup and recorded: the
environment now carries `cgroup_memory_swap_max`, which reads `0` under the
ceiling and `max` without one, so the two are no longer indistinguishable in
the record. The change is to `options.py`, which is not in the extraction cache
key, so it invalidates nothing.

The command, per arm, with the replicate label changed:

    systemd-run --user --scope -p MemoryMax=11G -p MemorySwapMax=0 \
      python contrib/X2/cost_run.py --option A1 \
        --recordings <repo>/work/E1/recordings \
        --record <repo>/work/E1/recordings/recordings.json \
        --resources <repo>/speech/resources \
        --seconds 15 30 45 60 90 120 --threads 4 \
        --replicate A1 --output <out>

`cost_run.py` refuses to run unless one of the committed host blocks is this
machine, so a figure cannot be filed against the wrong host by mistake. The
exact flag spelling is confirmed at the start of the window by one pass at
`--seconds 15` whose record is marked as not a measurement, because a protocol
that names a flag the runner does not have is a protocol that was never run.

## What it costs, read from the records rather than estimated

Summed pass by pass over the eight records being replaced, the measured work is
**4,463.9 s, 74.4 minutes**, warmups included. Eight ladders of six durations
each, except the A0-without-E1 arm which completed four, so a ladder is about
10.5 minutes and not the 5 that a count of figures divided by a count of arms
suggests.

| arm | passes | compute s | warmup s |
|---|---|---|---|
| A0 | 6 | 608.7 | 37.5 |
| A0 b | 6 | 593.5 | 37.5 |
| A0 no-e1 | 4 | 238.5 | 36.3 |
| A1 | 6 | 505.8 | 36.7 |
| A1 b | 6 | 491.5 | 38.5 |
| A3 | 6 | 574.1 | 44.1 |
| A3 b | 6 | 549.4 | 43.1 |
| A0 no-ceiling | 6 | 591.6 | 37.1 |

With the per-arm overhead of loading torch and installing the hook eight times,
the retake is about **1 hour 25**, and the A3 persistent rate is after that and
not in the figure. The window asked for is therefore two hours. An earlier
figure of 2,594 s appeared in this job's own notes and in a message to the
other job, and it was wrong: it counted nine figures as one block rather
than eight ladders of six.

## How the hourly event in the window is handled

The other job on this machine has to check a remote pod once an hour, at
the minute :00, which is an `ssh` of two or three seconds. Two rules follow and
the second replaces an earlier one.

- **No arm is scheduled around it.** With ladders of 10.5 minutes, refusing to
  start one between :57 and :02 would push the window past two and a half
  hours for an event of three seconds.
- **The start and end of every duration is recorded, not only of every arm.**
  After the window, the durations that contained a :00 are computed and **only
  those durations are measured again**, at a cost of at most 200 s each. A
  duration that contained the event and was not redone is not reported.

The earlier rule in this file's first form was to discard and redo a whole arm.
Redoing one duration of six is the same guarantee at a fifteenth of the cost,
and the guarantee is what matters: no figure of this retake shares a table with
a figure that had an event of unknown length inside it.

If that job has to **act** on an anomaly rather than only read one, that is
not an instant and the rule does not cover it. It says it will warn, and what
is then redone is every duration that overlaps its work.

## The flag spelling is confirmed, and the window does not have to pay for it

Run at 01:07 on 5 December 2026, before the window, with
`--option A0 --replicate not-a-measurement --seconds 15`. It **refused**, and
the refusal is the confirmation:

    the machine is not clean enough to measure A0 at [15] s on:
      MemAvailable would be 9.28 GiB without this process, under the 10 GiB
      this allows. A peak of 7 to 8 GiB does not fit in that with room for the
      page cache the run needs.

To reach that message the runner had already parsed every flag this protocol
names and had already found this machine among the committed host blocks. So
the two things the pre-window pass existed to check are checked, and neither
costs window time. What is not yet exercised is the recording verification and
a measured pass, both of which come after the guard.

**The quietness of the window is enforced by the runner and not only by
agreement.** `machine.refuse_unless_clean` refuses under 10 GiB of
MemAvailable, and samples the paging rate before deciding. At 01:08 this
machine has 9.23 GiB available with the other job's training resident, so
the retake cannot start early even by mistake, and a figure cannot be produced
on a machine that was not quiet. That is worth more here than a pass would have
been: the agreement with the other job is now backed by a refusal.

## The predictions

Written now so a wrong one is a failed prediction and not a surprise.

| # | prediction | what would falsify it |
|---|---|---|
| 1 | Every `vector_sha256` of the retake equals the one the configuration 2 pass recorded for the same arm and duration | any differing digest |
| 2 | A1 peaks stay under 7.4506 GiB, so A1 is eligible under both readings of the 8 GB target | a peak at or above 7.4506 GiB |
| 3 | A3 peaks stay above 8.0000 GiB, so A3 fails under both readings | a peak at or below 8.0000 GiB |
| 4 | The release arm stays above 8.0000 GiB | a peak at or below 8.0000 GiB, which puts it in amendment 9's band |
| 5 | No peak reads **higher** than its configuration 2 counterpart by more than 0.1 GiB | any peak higher by more | 
| 6 | Every `seconds_per_minute_of_audio` is within 10 per cent of its configuration 2 counterpart | a difference over 10 per cent |
| 7 | The A0-without-E1 arm again loses 90 s and 120 s to the cgroup OOM killer and completes four durations | either long duration completing |

Prediction 1 is the one the whole retake rests on, and it is not a guess. The
release attention store of this module was encoded across the card swap, 2,403
vectors on configuration 2 and 97 on configuration 1, and six of the
configuration 2 recordings were encoded again on configuration 1 and compared
bit for bit: six of six identical, by `host_split_check.py`. If prediction 1
fails, the two hosts do not compute the same thing, no figure of either may be
compared with the other, and the retake stops being a retake.

Prediction 5 is the direction argued in `COST-FIGURE-HOSTS.md`, and it is there
in its corrected form. With swap denied to the cgroup its anonymous pages cannot
be evicted, so the anonymous part of a peak cannot be lowered by reclaim. What
can be evicted is file backed, the mapped weights above all, which total 5.473
GiB on disk, and configuration 1 leaves about 4 GiB outside an 11 GiB cgroup
where configuration 2 leaves about 12. So the retake should read equal or lower.
A peak that reads materially **higher** means that argument is wrong, and it
will be reported as a failed prediction rather than absorbed.

Prediction 7 is not a hedge against a failure, it is the arm's known behaviour.
`cost-A0-no-e1.json` completed four durations and records why the other two are
missing: at 90 s the arm passes the 11 GiB ceiling and the cgroup OOM killer
ends it, with anon-rss 11508612 kB at the kill while the machine itself was 78
per cent free. Configuration 1 has less memory, not more, so the kill is
expected again and the kill is contained by the cgroup rather than by the
machine. The retake passes the same `--reason-for-missing` text, and a 90 s or
120 s figure that completes would mean the arm's footprint changed between the
hosts, which is prediction 5 failing in the other direction.

Prediction 4 is the exposed one and is expected to be the interesting result if
any prediction fails. The release arm sits at 8.2246, 8.2410 and 8.2572 GiB,
which is 0.22 GiB above 8.0000, and amendment 9's ambiguity band is
[7.4506, 8.0000] GiB. A retake reading lower by that much lands the release
inside the band, where its own eligibility depends on whether 8 GB is read as
8 GiB or as 8 x 10^9 bytes. Amendment 9 records that this has happened once
before to this module, on the host of 13 November.

## Conditions the window has to meet, and what is not measured

A cost figure needs a quiet machine. The window is exclusive and arranged in
advance with the other job on this machine, which stops both of its
background loops for its duration, the thirty minute copy because it writes to
disk and the five minute remote check because it is periodic and would land
inside a timed pass without my knowing which arm it landed in.

The graphical environment stays on, idle, holding about 540 MiB of the card.
That is deliberate. The figures these replace were taken on this same machine
with the desktop up and idle, on 18 and 19 November, and what the retake needs
is not silence but the **same** condition as the figures it will share a table
with.

The A3 persistent rate, which is also owed and is also a cost measurement, is
measured in the same window so that one window closes everything of this kind.
Nothing else runs in it.

## What was corrected on 5 December 2026, and how it was caught

Before the window opened the eight records were read for the flags they were
actually measured under, rather than for what this file assumed they shared.
Four things were wrong.

- This file said nine cost figures. Nine **files** are attributed to
  configuration 2 and one of them is the host block, so there are eight cost
  records to retake. The count came from the attribution table without reading
  what each row was.
- It said the 11 GiB ceiling with swap denied "is the ceiling the figures being
  replaced were measured under and is recorded in each of them". One of the
  eight is the no-ceiling arm, records `cgroup_memory_max: max`, and had been
  put in the table as an ordinary A0 replicate. Retaking it under a ceiling
  would have destroyed the arm while appearing to reproduce it.
- It said the swap cap is recorded. It is not recorded in any of the eight,
  because the environment read `memory.max` alone. The claim was read off the
  prose of the result notes and then reported as a property of the records.
- It had no prediction for the A0-without-E1 arm's two missing durations, so a
  retake that lost 90 s and 120 s would have looked like a failure of the
  retake rather than the arm doing again what it is recorded as doing.

A fifth was found later the same night, after the four above were committed:
the price. This file carried no total and the job's notes carried 2,594 s,
which is 43 minutes, against the 74.4 the records actually sum to. The wrong
figure had been used to ask the other job for an hour to an hour and a
half, which would have run out mid-retake and expired its two hour fallback.
Summing the records took one command and should have come before the request.

The first and third were caught by the same question, which is what a record
holds against what a note says about it. The second was caught by reading the
eight records rather than the table of eight filenames, and the file name
`cost-A0-no-ceiling.json` said so all along.
