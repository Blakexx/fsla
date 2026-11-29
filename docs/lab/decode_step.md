# `decode_step`

Mirrors `measure/lab/experiments/decode_step.cu`, an experiment of the lab
([`docs/internals/tools/lab.md`](../internals/tools/lab.md)).

What does the LIBRARY's decode step -- its prologue, its walk at `G = 1` and its finish, composed as the library
composes them ([`../internals/decode/decode_kernel.md#components`](../internals/decode/decode_kernel.md#components)) -- cost a step
on the H100, against the step's floor and against the prediction its components' measured prices make? The file
compiles the library's device code (`decode/decode_kernel.cuh`) and runs `Step::run`, the composition -- the body
`decode_step_kernel` is ([`../internals/decode/decode_kernel.md#run`](../internals/decode/decode_kernel.md#run)) -- under
a clock, its tracer stamping each visit's phases (prologue, walk, finish); the grid and the visits are the launch function's
(`plan::decode_grid`). The plane holds small integers (an s16 hi at exponent -8, a zero lo, a mass of 1 to 8), every
live digit is 255 under a scale of 1 (an amplitude of exactly 1) and the value integers, so every sum is exact and
order-free: the check compares every query head's bf16 output with the host's bit for bit and every leaf the first head
wrote byte for byte. A row is the launch's time by events, in microseconds a step, at `d_v` 64 and 32, each untraced
and with every warp's phases stamped (its twin, the stamps' own cost); and the LAUNCH alone, the step's launch shape with
an empty body, at one CTA and at the 64-head cells' grid.

RUN ONCE, at the composition before the takes and the lone visit (fsla `848479eb`, [below](#measured)); the composition
as it is now is desk-built and its rows are owed to the next H100 session ([the second run](#second-run)).

## The rows, their floors, and the prices each prediction rests on (the first run's predictions)

The bytes are the work function's at the device's 64-byte grain
([`../internals/decode/decode_floor.md`](../internals/decode/decode_floor.md), from `decode_ring`'s counters record,
sample `20261128T100741Z-556521-1c50af33`): a whole written atom 3,168 B read and 3,168 written, a scattered read-only
leaf 272 B. The FLOOR is the written bytes at the copy stream (2,899 GB/s, both directions) plus the read-only bytes at
the read stream (3,218 GB/s), warpline's `h100-80gb-hbm3` rates. The PREDICTION takes each side at the fraction of its
floor `decode_ring`'s PIECES rows measured (timing sample `20261128T101237Z-308146-858cf01b`: WRITE_ALL at `G = 1`
0.89, READ_ONE re-based on 64-byte blocks 0.80), plus a SETUP of 6 us -- a launch and a visit's prologue and finish,
not measured when this was written (the floor page then took 3 to 8 us; the prologue's budget ~1,300 cycles, about 0.7 us: one L2 round
trip in the stage, the lists' chunk loads independent, the terms' inverses a table read --
[`../internals/decode/decode_kernel.md#components`](../internals/decode/decode_kernel.md#components)). The `d_v` 32
rows' prices are `decode_ring`'s `d_v` 32 rows, measured at `G = 8` alone (WRITE_ALL PIECES 1,570 GB/s, READ_ONE
PIECES 1,117 GB/s of their declared bytes): an upper bound on a `G = 1` row's time.

| row (`d_v` 64) | touched, a head | floor | predicted | band | rests on |
|---|---|---|---|---|---|
| ALTERNATING 1/16, (256, 256), 64 heads | 256 whole written atoms, 3,840 scattered read leaves | 56.6 us | 72 us | 1.3x: 56-94 us | WRITE_ALL 0.89, READ_ONE 0.80, the setup |
| DENSE, (256, 256), 64 heads | 4,096 whole written atoms | 573 us | 650 us | 615-745 us | WRITE_ALL 0.89 |
| SCATTERED READS, (256, 256), 64 heads | 4,096 scattered read leaves (one a run) | 22.2 us | 34 us | 26-44 us | READ_ONE 0.80, the setup |
| ALTERNATING 1/16, (256, 256), one head | as the first row's, over 64 visits | 1.8 us at 64 SMs | 9 us | 5-12 us | the setup; latency-bound (a warp's 1-2 items) |
| SETUP, (16, 16), one head | 4 scattered read leaves, 2 written | the launch alone | 6 us | 3-8 us | the setup alone: this row MEASURES it |

| row (`d_v` 32) | floor | predicted (a bound from `G = 8` prices) |
|---|---|---|
| ALTERNATING 1/16 | 34.8 us | at most 68 us |
| DENSE | 292 us | at most 540 us |
| SCATTERED READS | 17.6 us | at most 36 us |

WHAT A MISS STOPS (the amendment's rule: a miss stops the rows whose predictions rest on its price). The setup row is
independent of every byte price and runs first; a missed setup re-prices every row's additive 6 us and nothing else.
A missed DENSE names the written atom's composed price against `decode_ring`'s WRITE_ALL (the composition's cost: the
claims, the cursor, the header); it stops ALTERNATING, whose written side rests on the same price, and not SCATTERED
READS. A missed SCATTERED READS stops ALTERNATING's read side and nothing at DENSE. The traced twins are within 5% of
their rows or the stamps' cost is the finding.

## <a id="measured"></a>The first run, measured

NVIDIA H100 80GB HBM3, driver 580.196.07, 2026-11-29, the experiment at fsla `848479eb`, 7 repetitions, every row's
check exact (0 outputs and 0 written bytes differ). The timed and stamped run: sample `20261129T161342Z-756727-1d3be61b`;
the DRAM bytes (`-- ncu`, `dram__bytes_read.sum`, `dram__bytes_write.sum`, three launches a row): sample
`20261129T161052Z-509066-472a4e7a`, at `181d5a77`, whose walk moves the bytes `848479eb`'s does (the commits between
rewrote `open`'s instructions only). The stamps' clock is 1.99 GHz (the record's ties); the stamped CTAs are CTA 0 and
CTA `ctas / 2` (the 64-head cells' grid: 128 CTAs, two visits a head, one visit a CTA; one head: 64; the setup: one).

| row (`d_v` 64) | floor | predicted | measured (stamped twin) | DRAM bytes against the work function's |
|---|---|---|---|---|
| ALTERNATING 1/16, 64 heads | 56.6 us | 72 us | 119.3 us (117.9): MISSED, 1.66x | read 1.001x, written 1.000x |
| DENSE, 64 heads | 573 us | 650 us | 666.9 us (669.1): HELD | read 1.000x, written 0.97x |
| SCATTERED READS, 64 heads | 22.2 us | 34 us | 87.3 us (87.5): MISSED, 2.57x | read 1.002x |
| ALTERNATING 1/16, one head | 1.8 us | 9 us | 14.5 us (15.1): MISSED, 1.61x | -- |
| SETUP, (16, 16), one head | the launch | 6 us | 13.0 us (12.8): MISSED, 2.17x | -- |

| row (`d_v` 32) | predicted | measured |
|---|---|---|
| ALTERNATING 1/16 | at most 68 us | 76.6 us (76.4): MISSED |
| DENSE | at most 540 us | 393.5 us (394.1, unstable): HELD |
| SCATTERED READS | at most 36 us | 55.7 us (56.3): MISSED |

THE BYTES ARE THE DESIGN'S: every miss moves the right bytes, slower (the alternating cell 118.9 MB read against the work
function's 118.8, 51.9 written against 51.9; the scattered 71.4 against 71.3). The stamped twins lie within 2% of their
rows: the stamps cost nothing to see.

THE PHASES (cycles a warp, the median over the two stamped CTAs' 32 warps; the finish as stamped runs from the warp's
own walk's end, so it holds the wait at the finish's first barrier for the CTA's slowest walk, and its minimum is the
finish itself):

| row (`d_v` 64) | entry to the prologue | prologue | walk (median, slowest) | finish (median, itself) | the CTA's span | events |
|---|---|---|---|---|---|---|
| SETUP | 1,842 | 2,028 | 2,180, 7,300 | 11,483, 6,352 | 17.5K (8.8 us) | 13.0 us |
| SCATTERED READS | 1,870 | 2,825 | 151,435, 152,683 | 12,119, 6,414 | 163.7K (82.3 us) | 87.3 us |
| ALTERNATING, 64 heads | 1,968 | 2,989 | 197,698, 199,929 | 11,561, 5,733 | 210.8K (106 us) | 119.3 us |
| DENSE | 1,879 | 2,822 | 1,237,033, 1,238,045 | 22,917, 9,358 | 1,252K (629 us) | 666.9 us |
| ALTERNATING, one head | 1,991 | 2,238 | 6,235, 6,794 | 5,218, 5,098 | 16.0K (8.0 us) | 14.5 us |

WHAT EACH MISS IS.
- SCATTERED READS: a warp's 32 positions (one item each, four leaves of 1,088 bytes) take 151K cycles: 4.7K a trip, and
  at `d_v` 32 (16 positions of eight leaves) 5.6K a trip -- the same trip whatever its bytes, 3.7 bytes a cycle an SM
  (0.29 of the read stream). A ring of `K = 4` holding three items in flight would bind only at a loaded latency of 14K
  cycles (7 us): it is not the ring. THE CLAIM: the composition's SASS (`timed<64, 2, 0>`) shows the one-lane `inc` with
  no limit aggregated by ptxas, its broadcast `SHFL.IDX` waiting on the atomic's scoreboard four instructions after it:
  every trip waited a whole global-atomic round trip, which its line priced "hidden: used a position later". The
  unloaded round trip is ~700 cycles (the setup's warps with no position: a walk of 1,632 cycles, two round trips and
  three empty trips); the 64-head rows' trip of 4.7K is that round trip loaded and the trip's own chain, their shares
  unstamped.
- ALTERNATING: the same walk (its 960 pieces positions a head at the scattered cell's trip are ~71 of its 99 us walk), its
  256 written atoms a head the rest. THE ONE HEAD: 1,024 warps on 1,216 positions, its time the fixed parts below.
- THE SETUP'S 13.0 US: 8.8 us inside the kernel -- 0.93 entry to the prologue (the ticket's atomic round trip, the
  geometry, a barrier), 1.02 the prologue, 3.67 the slowest warp's walk (three claims waited whole: its first, its
  position's and the invalid one's, beside four written items), 3.19 the finish (five to six round trips in turn: the
  adds' fence, the join's atomic, the last visit's fence and its reads, the next ticket, the exit's fence and count) --
  and 4.2 us outside the stamps: the event pair, the launch and the CTA's dispatch (the row's timed lambda launches the
  kernel and nothing else: no host work of the library's entry is in it). The prediction's 6 us held the launch and a
  1,300-cycle prologue and priced none of the round trips.
- THE 64-HEAD ROWS' OUTSIDE SHARE (the stamped twin's events less its stamped CTAs' span): 5.2 us scattered, 12.0
  alternating, 39.7 dense -- the launch and the later ends of CTAs not stamped (a head's two visits share its positions; heads do not share).

THE PRICES CORRECTED ([`../internals/tools/budgets.md#ledger`](../internals/tools/budgets.md#ledger)): a one-lane
global `add` exposes its round trip at once (the aggregation's shuffle), wherever the source reads it; the finish's
line is its round trips in turn, not one; the prologue's line ~1,300 measures 2,000 to 3,000 cycles.

## <a id="second-run"></a>The second run: the composition with its takes and its lone visit, predicted

THE FIXES (desk-built; [`../internals/decode/decode_kernel.md#claim`](../internals/decode/decode_kernel.md#claim),
[`../internals/decode/decode.md#queue`](../internals/decode/decode.md#queue)): (1) positions are TAKEN in blocks (4 at the
64-head cells, one at the last two a warp) by an `inc` with a limit, which ptxas does not aggregate, each read when the
next block opens: a round trip a block, under its trips, and the visit's first take under its prologue; (2) a CTA's first
visit is its own index, so a one-wave grid takes no ticket and no exit count (two round trips and a fence gone from every
visit, one from its entry); (3) a head of one visit writes its outputs from its CTA's fold, with no sums in L2 and no join
(three round trips gone); (4) the fences acquire-release (`fence.acq_rel.gpu` for `fence.sc.gpu`), priced as the sequentially consistent form was: a fence a wait of at most a round trip ([`../internals/tools/budgets.md#prices`](../internals/tools/budgets.md#prices)), the forms' difference predicted at nothing. PREDICTED before the run, each row's fixed parts from the first run's stamps less the round trips removed
(~700 cycles each), the walk at its stream's measured fraction:

| row | first run | predicted | band | rests on |
|---|---|---|---|---|
| LAUNCH, one CTA (`d_v` 64) | -- | 4 us | 3-5 us | the setup's 4.2 us outside its stamps |
| LAUNCH, the 64-head grid | -- | 4.2 us | 3-5.5 us | the same, and 128 CTAs' dispatch |
| SETUP, `d_v` 64 and 32 | 13.0, 13.0 us | 8.8 us | 7-11 us | LAUNCH; in the kernel 4.6 us: entry 0.55 (no ticket), prologue 1.0, slowest walk 2.6 (no take waited), finish 0.45 (no join, no ticket, no exit) |
| SCATTERED READS, `d_v` 64 | 87.3 us | 39 us | 32-50 us | READ_ONE 0.80 (the walk 27.7 us, its ramp and its tail 2); entry 0.6, prologue 1.4, finish 2.2 (the join's three round trips kept: two visits a head); outside 5 |
| SCATTERED READS, `d_v` 32 | 55.7 us | 37 us | at most 41 us | READ_ONE at `d_v` 32 between G = 8's 0.59 and `d_v` 64's 0.80 (the walk 22 to 30 us); the fixed parts as `d_v` 64's |
| ALTERNATING 1/16, 64 heads, `d_v` 64 | 119.3 us | 80 us | 70-100 us | WRITE_ALL 0.89 (40.2 us), READ_ONE 0.80 (26.0 us), the fixed parts 4.3, its ramp and tail 2, outside 7 |
| ALTERNATING 1/16, 64 heads, `d_v` 32 | 76.6 us | 60 us | 51-70 us | `d_v` 32's prices between G = 8's (WRITE_ALL 0.56, READ_ONE 0.59) and `d_v` 64's |
| DENSE, `d_v` 64 | 666.9 us | 662 us | 640-680 us | WRITE_ALL's composed 0.87 (the first run); bound by bytes, the takes' time hidden behind them |
| DENSE, `d_v` 32 | 393.5 us | 390 us | 370-410 us | the same |
| ALTERNATING 1/16, one head, `d_v` 64 and 32 | 14.5, 13.6 us | 12.6, 11.7 us | 10.5-14.5 us | the entry's ticket and the finish's next ticket and exit gone (1.4 us), half the walk's waited claims (0.5 us); its 64 visits keep the join |

THE STAMPED TWINS within 5% of their rows. WHAT A MISS STOPS: LAUNCH is independent of every other price and re-prices
every row's outside share. A missed SCATTERED READS whose stamped walk still takes ~4.7K cycles a trip says the trip was
not the claim: its chain is then the next price to stamp (the walk's trip phases), and it stops ALTERNATING's read side,
not DENSE. A missed SETUP with its stamped finish over ~1,000 cycles names the finish's fences (the acquire-release
fence's price); with its walk over ~5,500 the written pieces' items.

THE DEVICE ROWS OWED (the next H100 session; none run here):

| target | what it measures | the card's minutes, predicted |
|---|---|---|
| `bazel build //measure/lab:decode_step.store` | the 22 rows above, timed and stamped, stored | 10 (the build from the cache, then 22 rows of 7 repetitions) |
| `bazel build //measure/lab:decode_step.counters.store` | every launch's DRAM bytes: the walk's bytes unchanged (within 1% of the first run's) | 6 |
| `bazel test //tests:oracle` | the composition's correctness on the card: `tests/oracle/test_decode_vs_oracle.py` (forced CTA counts 1, 3, 7, 200 run the cursor's and the one-wave paths, a lone visit and a head of several; the queue's words reset) | 15 |
