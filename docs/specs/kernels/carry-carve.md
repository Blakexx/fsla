---
id: kernels/carry-carve
spec: A carry CTA's box is chosen by one cost model: the host's matcher picks the arm -- the channel share, the head padded to its 32-channel group matched 1:1 up to 64 and split into slices of 64 above -- and the grid, and an exhaustive search over the budget-filling box shapes inside that arm runs on the device once a call.
applies-to:
  - "csrc/fsla/src/common/plan/carry_work.h"
  - "csrc/fsla/src/carry_plan/**"
  - "csrc/fsla/src/common/plan/prefill_launch.h"
---
## What

THE BOX: each CTA owns a carve of the state -- an extent a level and a channel share -- in its fold warpgroups' accumulator
registers for the call. The state is leaves x channels, so THE LEAF BUDGET IS THE ACCUMULATORS OVER THE CTA'S CHANNEL
SHARE, and the leaves a CTA owns adjust with `d_v`: at a 64-channel share the two folds' 2 x 128 threads x 128 accumulator
registers are 512 leaves, at 32 channels 1,024. <a id="channels-on-n"></a>The value width is on the step's N: the kernel takes the caller's
`d_v` ([true d_v](../interface/two-contracts.md#true-d-v)) and its tile is the share's, `d_v` to its 32-channel group (the state's stored
width, [format](../state/format.md#stored-width)) inside the CTA; a share's channels past `d_v` (the pad of a 40-channel head to 64, the
second slice of a 96-channel head past its 32) are zeros in shared memory, never copied, added or stored. The storage-innermost level gets at least 16 digits, so a CTA's leaves are
whole pages.

<a id="cost-model"></a>THE CARVE IS THE CARRY'S ONE COST MODEL, split by what each decision needs.
<a id="channel-share"></a>THE MATCHER (the host) maps the descriptor -- the hardware facts and the user's shape -- to the arm and
THE CHANNEL SHARE, initially simple (ruled 2026-12-02): `d_v` padded to the 32-channel group is matched 1:1 -- share 32 up
to 32 channels, share 64 up to 64 -- and a head above 64 is split into slices of 64 (a 96-channel head padded to 128, two
slices); one width a launch, the grid's x a head's boxes of slice 0, then of slice 1 (a shift and a mask at the entry); only slice 0 computes
and adds the den (a uniform switch on the slice index: the folds' den, its image plane, the readout's den step and add, the
state's mass), with a CTA's leaves and the grid. The compiled shares are 32 and 64; a share chosen among more by the arms'
compiled facts (register split, shared-memory footprint, least ring depth) is a later form. THE DEVICE then runs an exhaustive search inside that arm over the budget-filling box shapes
-- the extents' product the leaf budget, the storage-innermost level at least 16 digits -- each shape priced with its
sides' execution tiles by the carry's WORK FUNCTION on the card's facts, the least floor taken, the wave tail included.
The work function is one C++ text compiled for host and device (`csrc/fsla/src/common/plan/carry_work.h`); the search
runs on the device once a call, in the planning launch ([planning launch](planning-launch.md)), into the workspace the
kernels read with uniform branches; the floor gate prices the same function through warpline, so a measured miss
corrects the carve and the floor together. THE WORK FUNCTION COUNTS USAGE AND WARPLINE PRICES IT (Blake, 2026-12-02): a
tile's work is its usage of the card's resources -- the steps' MMA warp instructions (in one warpgroup's dependent
chain, the situation the tile rule sums steps in), the shared pipe's bytes read and written, the warp instructions, the
output's fp32 reductions (by the instruction that issues them, into lines of the CTA's own or, in a call of more boxes, lines every CTA shares), the bytes the copies land at the shared port (by the copy), the L2 bytes its CTAs share at the table's footprint -- and warpline's
pricing primitive (`include/warpline/pricing.hpp`, over the card's generated facts header) prices it: the carve's
streams are the rows it prices. fsla keeps no rate and no cost. A price is linear in its usage, so the compiler prices
one unit of each usage with warpline's own function (a `constexpr` evaluation) and the search, which prices thousands of
tiles on the device, scales the units by the counts; the host's call floor calls `price` itself. The card's measured
costs are usage kinds of the primitive (`shared.port`, `global.reduce`: warpline T283), so the carve's streams are the seven rows they and the measured rates make -- tensor, shared read, shared write, issue, the shared L2, the reduce drain and the shared port -- and a copy's landing is a shared port byte (`cp.async.cg`, `cp.async.ca`: the carry issues no `ld.global.cg`), the output's channels `red.global.add.v2.f32` bytes and a reader's den `red.global.add.f32` bytes; a table below the smallest L2 footprint the card measured is priced by warpline's pricing, which holds it at the smallest row's. The planning launch's table is one double a stream an entry: a tile's share is its levels' factors multiplied and a key without a sum has its side's whole binomial, so neither is stored, and the codes the table admits stay where seven doubles an entry put them.
<a id="search-split"></a>The host's half is the arm, a CTA's leaves and the grid (`prefill_launch.h`); the host reads no
density.

<a id="one-tile-a-call"></a>ONE EXECUTION TILE A CALL FOR EVERY CTA in the initial design: a per-CTA tile may help in some situations
but is too complex for the initial paper design.

<a id="full-budget"></a>THE BOX STAYS AT THE CARD'S FULL ACCUMULATOR BUDGET: fitting the kernel on a card spends everything else
first -- the channel share against the leaf count at the same product, the rings' depths down to their least, the
staging, the tile sizes -- and a smaller box is the last resort, the registers it leaves accepted as the failure case it
is. A card short of shared memory gives way in that order and is never refused short of the degenerate floor.

## Why

Blake (2026-12-02), on the channel share: "what about just keeping it simple, and saying initially we will just match the
padded d_v 1:1, or split if its bigger (128) ... ok".

Blake (2026-11-29): "that sounds good to me, and the floor tests also keep us honest and ensure our model is actually
accurate, which makes the carve work better"; "then its fine for us to use those in our descriptor system"; (2026-11-28)
"the inner level must always get at least 16 carve"; (2026-12-01) the number of leaves per CTA adjusts with `d_v`.

Blake (2026-11-12): "we can adjust the box to fix the card as a last resort when we cant reduce depth anymore. it will hurt,
but its a literal gradual degredation, just like we said we wanted"; (2026-11-29) "to be clear, reducing leafs * d_V
per cta should be a last resort of fitting our kernel on a device"; (2026-11-30) "anyway 64 max dv per cta is fine
initially"; (2026-12-02) on a per-CTA tile, "may help in some situations, but its overly complex for an initial paper design"; (2026-11-29) on the search split, "\"Record the search split\" ok".
