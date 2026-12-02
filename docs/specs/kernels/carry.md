---
id: kernels/carry
spec: The carry computes the inter-window term: per window, the readout of the state as of the window's start, then the fold of the window's writes, a CTA owning a box of leaves of one batch-head for the whole call.
applies-to:
  - "csrc/fsla/src/carry/**"
  - "fsla/ops/carry.py"
  - "csrc/fsla/src/common/plan/carry_work.h"
---
## What

A window at a time, global to every CTA: THE READOUT of the state as of the window's start by the window's readers into
`num` and `den`, then THE FOLD of the window's writes into the state. There are NO GROUPS: no side has a group size, a
leaf group, a set or a least set; a CTA owns a BOX and each side executes it by its own execution tile
([execution tile](carry-execution-tile.md)). Each side has its own loop order over the levels, by its own densities: the
fold's by the write side's, the readout's by the read side's, and the image a fold publishes is laid in the readout's.

THE LAUNCH SHAPE: one CTA a multiprocessor, a CTA a (box, batch-head), its registers the multiprocessor's whole file:
two FOLD warpgroups each holding half the box's fp32 state in its accumulators for the call; one READOUT warpgroup over
both halves' images; a light SUPPLY of four warps ([supply](carry-supply.md)). A warpgroup's registers are set once, at
its role's head: a fold thread 184, a readout thread 80, a supply thread 64 (the split Blake confirmed, adjustable where a
form needs it). Where a call has more CTAs than the card has multiprocessors they run in waves, the carve pricing the
tail; carry CTAs meet only at the output's adds. A CTA loads its box from the state's plane at entry and stores what it
wrote at exit. The window is the card's, global to every CTA.

A WINDOW: (1) each fold warpgroup publishes its half of the state as of the window's start, bf16, in the readout's loop
order, behind the readout's read of the window before (the IMAGE, the readout's B); (2) the readout takes a read tile at
a time ([readout](carry-readout.md)); (3) the fold takes a fold tile at a time, its slots in order as the supply lands
them, the next step's coefficients expanded into the second A buffer while this step runs, the steps on the slot's value
lines into the box's accumulators. A slot is a tenant the copies write and the steps read: its completion edge is its
barrier and its release edge the step's commit that last reads it. A ring's depth is the slots its named tile holds of
what the CTA's budget leaves after the image and the tables, never a literal ([pipelines](../../rules/kernels/pipelines.md#depth)). THE TWO FOLD WARPGROUPS DO NOT TAKE TURNS on the
tensor pipe: each warp pipelines itself, its next operands preloaded while its steps run.

THE TARGET is this design's hardware floor with every unit perfectly overlapped -- the shared-memory pipe, the issue
slots, the output's adds, the tensor pipe -- read from the floor at the run's clock; the climb removes what keeps the
units from overlapping, never changes the design to go under it.

THE EXPANSION is one form at every depth, the levels addressed at compile time: a coefficient's bytes are multiplied in
pairs as integers (a pair under 2^16, so `2^23 +` the pair is one float's bits), the first pair's float times the
token's scales' product by one fused multiply-add, each further pair's float multiplied in, the result narrowed to bf16.
At depth 1 and 2 it is one pair: a byte load a level, an integer multiply-add (an add at depth 1) and a fused
multiply-add a coefficient; at depth 3 and 4 the second pair adds an integer multiply-add (an add for a lone byte), an
add and a multiply. A depth-2 form apart from the generic one is built only where it is meaningfully better, to justify
its upkeep.

FREE AXES, answered in the kernel by measurement: the expansion's form at depth 3 and 4, and the reuse of a partial
product of the levels a thread's rows (or a k-step's leaves) share; the mapping of a fold warp's rows on its tile
(square or along the tile's inner level); whether a readout warp's adds overlap its next block's steps; the memory
path's budget shared by the value lines', bytes' and scales' copies and the output's adds; which CTAs run together.
Reader lists written once a head by another kernel are no fallback the build may take: that is Blake's to decide.

## Why

Blake (2026-12-02), on the registers: "thats ok, we can adjust if needed"; on the expansion at depth 3 and 4: "i dont care,
this is a free axis, but it must follow my rulings (generic with depth) ... i dont mind D > 2 having a different expansion
algorithm as long as the D=2 is actually better than the generic one in a meaningful way to justify the maintenance
overhead". Blake (2026-11-29): "we need to drop the concept of groups"; "ideally that is handled by each warp pipelining itself and
preloading it snext operand instead o actual ping pong"; (2026-11-25) "Obviously each side has its own loop order. That's
why publish has to order the smem state in a different orientation than the registers"; (2026-11-15) "we want to hit the
floor of the current design's hardware when perfectly overlapped, as close as possible"; (2026-11-23) "if we run into
that you need to stop nad let me know before doing it".
