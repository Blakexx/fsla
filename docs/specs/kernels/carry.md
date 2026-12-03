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
its role's head: <a id="register-split"></a>184 a thread for each fold, 80 for the readout and 64 for the supply at the
64-channel share; at the 32-channel share 192, 64 and 64 (the readout's sums half as many, a fold's den twice: its blocks;
`carry_entry.cuh`'s `Split`), adjustable if needed, the folds' accumulators set aside before anything else of a fold is
written, so that every other component is built against what is left. <a id="register-budget"></a>THE REGISTER BUDGET A
PHASE, a thread's peak live against its role's line, the line being the split: a FOLD holds the box's state for the call
(128 accumulators, and the den's 2 a block where the slice computes it: 8 at the 64-channel share, 16 at 32), two A
fragments (8), its lanes' offsets (4 at depth 1-2, 7 at 3-4), the slot's descriptor and control (about 12) and the
expansion's temporaries; its ENTRY loads a block's values at a time (the next block's facts read after the block before's
values, `ops::after`), its EXIT stores a block a trip of a rolled loop. The READOUT holds a block's sums (16 or 32, the den
step's 4), a tile's facts (its levels' bytes and shapes two levels a word), two A fragments and the expansion's pairs. The
SUPPLY holds its ring's counts and words, its form's step a constant (a uniform switch on the folds' share) and the
batch's products formed at a slot's close. No shipped arm keeps a spill or a stack frame
(`//:ratchet_gate_gaps`' `shipped_arm_keeps_local_memory`); an arm that cannot yet is declared beside the kernel with the
phase that passes its line (csrc/fsla/src/carry/arms.bzl). Where a call has more CTAs than the card has multiprocessors they run in waves, the carve pricing the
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

<a id="budget"></a>THE BUDGET is `tools/budgets/carry.json`: each component's SASS instructions in each arm's kernel by warpline's classes, read
from the shipped build, and who runs each line how often. <a id="the-stamps"></a>THE STAMPS (docs/specs/measurement/stamps.md): in the stamped
variant each warp stamps the CTA's prologue, its role's phase (`fold`, `read`, `supply`) after the plan is read and, inside the phase, in the call's
middle eight windows (a record of every window is too heavy to store), a window at a time, its regions, waits and arrivals: a fold's setup, entry
and exit, its wait at the image read, its publish, and a slot's wait at its full barrier and the slot; the readout's wait at the image ready, and a
slot's wait, the slot and its adds; a supply warp's waits at its slots' empty barriers (its consumer's releases), its waits for its copies (every
copy it committed: the next range words and the slots' copies before them), and a slot's close and its hand-over. The cursor is parked in the
tables' slack across the role's body and each group of stamps takes it back and parks it again (the probe, carry_stamps.cuh), so the cursor holds no
register at the folds' 184; a group the row has no room for is not stamped, the launch's end kept. The shipped build compiles no probe call
(`FSLA_CARRY_STAMP`): even a call that does nothing moves ptxas's allocation. The sites, names and barriers are carry_stamps.cuh's.

<a id="platform-features"></a>THE PLATFORM'S STANDARD FEATURES are design lines, each priced in the budget: waits for fewer
groups (a wait_group of N above 0) so the next work overlaps the steps in flight; programmatic dependent launch
across a call's chain of kernels. The copies carry no L2 policy: evict-first on a window's lines was measured to
re-fetch from HBM the lines the window's later CTAs share.

<a id="target"></a>THE TARGET is this design's hardware floor with every unit perfectly overlapped -- the shared-memory pipe, the issue
slots, the output's adds, the tensor pipe -- read from the floor at the run's clock; the climb removes what keeps the
units from overlapping, never changes the design to go under it.

<a id="expansion-form"></a>THE EXPANSION AS BUILT is one form at every depth: a coefficient's bytes multiplied in pairs as integers (a pair
under 2^16, so `2^23 +` the pair is one float's bits), the first pair's float times the token's FACTOR by one fused
multiply-add, the second pair's float multiplied in, narrowed to bf16 -- at depth 1 and 2 a byte load a level, an integer
multiply-add and a fused multiply-add a coefficient, at depth 3 and 4 an integer multiply-add (an add for a lone byte), an
add and a multiply more. A writer's factor is its scales' product times the DIGITS' UNIT `255^-D` (the rows unit-max, a
digit `1 / 255` of its row's scale, [operands](../interface/operands.md); the host forms it to the call's depth, rounded
to fp32 once), a multiply a token where its scales are read; a reader's factor is the unit alone, the reader factor left
out ([scales](carry-readout.md#scales)). So every write coefficient, the state, its mass and the image are in the
operands' units, the units the entry's state is loaded in, and `num` and `den` are in them over the reader factor.

FREE AXES, answered in the kernel by measurement: the reuse of a partial product of the levels a thread's rows (or a
k-step's leaves) share; the mapping of a fold warp's rows on its tile (square or along the
tile's inner level); whether a readout warp's adds overlap its next block's steps; the memory path's budget shared by the
value lines', bytes' and scales' copies and the output's adds; which CTAs run together. Reader lists written once a head
by another kernel are no fallback the build may take: that is Blake's to decide.
<a id="expansion-by-depth"></a>The coefficients' expansion at depth 3 and 4 is a free axis inside the
generic-with-depth form (a uniform switch on the depth into code computing the same thing); a D = 2 expansion apart from
the generic one is kept only where it is meaningfully better, to justify its upkeep.

<a id="oracle-rule"></a>THE ORACLE'S RULE, derived from the arithmetic as built, not measured, and ruled
(`tests/oracle/tolerances.py`'s `CARRY_NUM`, `CARRY_DEN` and `CARRY_STATE`). Each output, against the fp64 inter term on the
bundle's own dequantized operands, is off by at most a share of its OPERAND MAGNITUDE: the same inter term on `|v|` and the
entry's `|S|` (`tests/oracle/fixtures.py`'s `carry_rule_cells`), every weight being a nonnegative product of levels. In
units of `u = 2^-24`, one fp32 rounding, and `2^-8`, one bf16 round to nearest, at depth `D` up to 4:

- A COEFFICIENT, either side, is its bytes' integer product (exact) times its fp32 factor (a writer's the scales'
  product, `D - 1` roundings, times the digits' unit, itself rounded once: two more; a reader's the unit alone) by one
  fused multiply-add, the second pair multiplied in (one), narrowed to bf16 once: within `2^-8 + 20 u` of the
  reference's product of levels (each level `byte / 255 x scale` in fp32, two roundings; a reader's over the reader
  factor, the comparison's fp32 product of it, `D - 1`, counted in the `20 u`). A value is bf16 and a tensor step's
  products are exact.
- THE FOLD: the entry loads exactly (an s24 mantissa times a power of two). A step takes 16 of a (tile, window)'s listed
  tokens, the supply compacting 64 a slot, so an accumulator takes at most `W / 16` steps a window, `T / 16` a call; each
  leaves it within one unit in the last place (`2^-23`, a truncation) of its running magnitude. A leaf-channel of the
  state is within `2^-8 + 20 u + (T / 16) 2^-23` of its magnitude, and the mass (the fp32 sum of the same bf16
  coefficients: four adds a step, two across the row's threads) within `2^-8 + 20 u + (T / 16 + 4) u`.
- THE IMAGE and the den plane round it to bf16 once: `2^-8`.
- THE READOUT: the read coefficient (`2^-8 + 20 u`), then a step per 16 of a read tile's leaves and one fp32 add a tile
  at the output line, at most `N / 16` of each over the state's `N` leaves, every box's: `(N / 16) 3 u`.

So `num` and `den` take three bf16 roundings and their sums, `3 2^-8 + 60 u + (T / 16) 2^-23 + (N / 16) 3 u` and the
products' second order (under `2^-14`): under `2^-6` (`CARRY_MAGNITUDE`) of their magnitudes for `T <= 2^18` tokens and
`N <= 2^16` leaves. The exit state takes one bf16 rounding and the fold's sums, `2^-8 + 24 u + (T / 16) 2^-23`: under
`2^-7` (`CARRY_STATE_MAGNITUDE`) of its magnitude for `T <= 2^18`. Its store rounds each leaf-channel once at the group's
exponent from the fp32 group maximum, within the oracle state's s24 quantum `q` (the kernel's quantum is at most `2 q`
where the maximum crosses a power of two), charged `2 q` as the decode's state is; the mass is stored fp32. The prefill
hands back this state, so its rule's share is the same. ASSUMED, and what the device margins (`--oracle-margins`) test: a
tensor step sums its 16 exact products and its accumulator within one unit of the fp32 result.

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
actually better than the generic one in a meaningful way to justify the maintenance overhead"; (2026-12-02) on the
oracle's rule, derived values taken as ruled: "just take my preapproval here, ill ask about them later if i care".
