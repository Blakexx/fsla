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
and with every warp's phases stamped (its twin, the stamps' own cost).

NOT RUN: the rows are written and the experiment desk-built (its SASS expectations hold); they run in the routed H100
session, `bazel run //measure/lab:decode_step.run` (about 10 minutes of the card: the build from the cache, then 20
rows of 7 repetitions).

## The rows, their floors, and the prices each prediction rests on

The bytes are the work function's at the device's 64-byte grain
([`../internals/decode/decode_floor.md`](../internals/decode/decode_floor.md), from `decode_ring`'s counters record,
sample `20261128T100741Z-556521-1c50af33`): a whole written atom 3,168 B read and 3,168 written, a scattered read-only
leaf 272 B. The FLOOR is the written bytes at the copy stream (2,899 GB/s, both directions) plus the read-only bytes at
the read stream (3,218 GB/s), warpline's `h100-80gb-hbm3` rates. The PREDICTION takes each side at the fraction of its
floor `decode_ring`'s PIECES rows measured (timing sample `20261128T101237Z-308146-858cf01b`: WRITE_ALL at `G = 1`
0.89, READ_ONE re-based on 64-byte blocks 0.80), plus a SETUP of 6 us -- a launch and a visit's prologue and finish,
NOT MEASURED on the H100 (the floor page's 3 to 8 us; the prologue's budget ~1,300 cycles, about 0.7 us: one L2 round
trip in the stage where it was two, the lists' chunk loads independent, the terms' inverses a table read and not a division --
[`../internals/decode/decode_kernel.md#components`](../internals/decode/decode_kernel.md#components); it was ~2,000 cycles,
and the setup's 6 us, inside its 3-8 us band either way, stands). The `d_v` 32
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
