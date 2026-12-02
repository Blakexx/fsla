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

<a id="launch-shape"></a>THE LAUNCH SHAPE: one CTA a multiprocessor, a CTA a (box, slice of the head's channels, batch-head: [channel share](carry-carve.md#channel-share)), its registers the multiprocessor's whole file:
two FOLD warpgroups each holding half the box's fp32 state in its accumulators for the call; one READOUT warpgroup over
both halves' images; a light SUPPLY of four warps ([supply](carry-supply.md)). A warpgroup's registers are set once, at
its role's head: <a id="register-split"></a>184 a thread for each fold, 80 for the readout and 64 for the supply, adjustable
if needed, the folds' accumulators set aside before anything else of a fold is written, so that every other component is
built against what is left. Where a call has more CTAs than the card has multiprocessors they run in waves, the carve pricing the
tail; carry CTAs meet only at the output's adds. A CTA loads its box from the state's plane at entry and stores what it
wrote at exit. The window is the card's, global to every CTA.

A WINDOW: (1) each fold warpgroup publishes its half of the state as of the window's start, bf16, in the readout's loop
order, behind the readout's read of the window before (the IMAGE, the readout's B); (2) the readout takes a read tile at
a time ([readout](carry-readout.md)); (3) the fold takes a fold tile at a time, its slots in order as the supply lands
them, the next step's coefficients expanded into the second A buffer while this step runs, the steps on the slot's value
lines into the box's accumulators. A slot is a tenant the copies write and the steps read: its completion edge is its
barrier and its release edge the step's commit that last reads it. <a id="ring-depth"></a>A ring's depth is the stages its
named tile holds of what the CTA's budget leaves after the image and the tables, never a literal
([pipelines](../../rules/kernels/pipelines.md#depth)). <a id="self-pipelined"></a>THE TWO FOLD WARPGROUPS DO NOT TAKE TURNS on the
tensor pipe: each warp pipelines itself, its next operands preloaded while its steps run.

<a id="budget"></a>THE BUDGET is `tools/budgets/carry.json`: each component's SASS instructions in each arm's kernel by warpline's classes, read from
the shipped build, and who runs each line how often. THE STAMPS (docs/specs/measurement/stamps.md): in the stamped variant each warp stamps its
role's phase (`fold`, `read`, `supply`) after the plan is read and parks its cursor in the tables' slack across the role's body, so the cursor holds
no register at the folds' 184.

<a id="platform-features"></a>THE PLATFORM'S STANDARD FEATURES are design lines, each priced in the budget: waits for fewer
groups (a wait_group of N above 0) so the next work overlaps the steps in flight; L2 cache policies on the copies (a
read-once stream evict-first, a reused table kept); programmatic dependent launch across a call's chain of kernels.

<a id="target"></a>THE TARGET is this design's hardware floor with every unit perfectly overlapped -- the shared-memory pipe, the issue
slots, the output's adds, the tensor pipe -- read from the floor at the run's clock; the climb removes what keeps the
units from overlapping, never changes the design to go under it.

<a id="expansion-form"></a>THE EXPANSION AS BUILT is one form at every depth: a coefficient's bytes multiplied in pairs as integers (a pair
under 2^16, so `2^23 +` the pair is one float's bits), the first pair's float times the token's scales' product by one
fused multiply-add, the second pair's float multiplied in, narrowed to bf16 -- at depth 1 and 2 a byte load a level, an
integer multiply-add and a fused multiply-add a coefficient, at depth 3 and 4 an integer multiply-add (an add for a lone
byte), an add and a multiply more.

FREE AXES, answered in the kernel by measurement: the reuse of a partial product of the levels a thread's rows (or a
k-step's leaves) share; the mapping of a fold warp's rows on its tile (square or along the
tile's inner level); whether a readout warp's adds overlap its next block's steps; the memory path's budget shared by the
value lines', bytes' and scales' copies and the output's adds; which CTAs run together. Reader lists written once a head
by another kernel are no fallback the build may take: that is Blake's to decide.
<a id="expansion-by-depth"></a>The coefficients' expansion at depth 3 and 4 is a free axis inside the
generic-with-depth form (a uniform switch on the depth into code computing the same thing); a D = 2 expansion apart from
the generic one is kept only where it is meaningfully better, to justify its upkeep.

## Why

Blake (2026-11-29): "we need to drop the concept of groups"; "ideally that is handled by each warp pipelining itself and
preloading it snext operand instead o actual ping pong"; (2026-11-25) "Obviously each side has its own loop order. That's
why publish has to order the smem state in a different orientation than the registers"; (2026-11-15) "we want to hit the
floor of the current design's hardware when perfectly overlapped, as close as possible"; (2026-11-23) "if we run into
that you need to stop nad let me know before doing it".

Blake (2026-11-22): "many of the featurers you list i feel we plan to use or absolutely should be using, like wait group N, l2
management, Programmatic dependent launch"; (2026-11-25) "Should we pre allocate the accumulator registers before
writing anything else so we know what we are working with"; (2026-12-02) on the register split, "thats ok, we can
adjust if needed"; on the expansion, "i dont mind D > 2 having a different expansion algorithm as long as the D=2 is
actually better than the generic one in a meaningful way to justify the maintenance overhead".
