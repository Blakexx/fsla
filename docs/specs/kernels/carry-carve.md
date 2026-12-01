---
id: kernels/carry-carve
spec: A carry CTA's box is chosen by one cost model: an exhaustive search over the budget-filling box shapes, the leaf share and the channel share both its axes, run on the device once a call.
applies-to:
  - "csrc/fsla/src/common/plan/carry_work.h"
  - "csrc/fsla/src/carry_plan/**"
  - "csrc/fsla/src/common/plan/prefill_launch.h"
---
## What

THE BOX: each CTA owns a carve of the state -- an extent a level and a channel share -- in its fold warpgroups' accumulator
registers for the call. The state is leaves x channels, so THE LEAF BUDGET IS THE ACCUMULATORS OVER THE CTA'S CHANNEL
SHARE, and the leaves a CTA owns adjust with `d_v`: at a 64-channel share the two folds' 2 x 128 threads x 128 accumulator
registers are 512 leaves, at 32 channels 1,024. The value width is on the step's N, whose granule is 8, so `d_v` is any
multiple of 8 with no zeroed channels. The storage-innermost level gets at least 16 digits, so a CTA's leaves are whole
pages.

THE CARVE IS THE CARRY'S ONE COST MODEL: an exhaustive search over the budget-filling box shapes -- the extents' product
the leaf budget, the storage-innermost level at least 16 digits -- with the leaf share and the channel share both its axes
(a head wider than the share runs as slices of it), each shape priced with its sides' execution tiles by the carry's WORK
FUNCTION on the card's facts, the least floor taken, the wave tail included. A channel share that does not fit shared
memory (128 channels) gives way to 64 with more leaves. The work function is one C++ text compiled for host and device
(`csrc/fsla/src/common/plan/carry_work.h`); the search runs on the device once a call, in the planning launch
([planning launch](planning-launch.md)); the floor gate prices the same function through warpline, so a measured miss
corrects the carve and the floor together. The card's facts reach the work function from warpline's facts through fsla's
hardware descriptor. The host's half is the arm, a CTA's leaves and the grid (`prefill_launch.h`); the host reads no
density.

## Why

Blake (2026-11-29): "that sounds good to me, and the floor tests also keep us honest and ensure our model is actually
accurate, which makes the carve work better"; "then its fine for us to use those in our descriptor system"; (2026-11-28)
"the inner level must always get at least 16 carve"; (2026-12-01) the number of leaves per CTA adjusts with `d_v`.
