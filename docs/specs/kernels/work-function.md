---
id: kernels/work-function
spec: A kernel's work function models its design as a black box: what enters and leaves a CTA at each memory level and the compute it must do, as a function of the cell.
applies-to:
  - "measure/floors/*_work.py"
  - "csrc/fsla/src/common/plan/carry_work.h"
---
## What

A kernel's design states its WORK FUNCTION -- the bytes at each memory level that enter and leave a CTA and the compute the
design requires of it, as a function of the cell -- and the internal rulings it fixes. Inside the CTA is the hill climb's free
axis, bounded by those rulings and by the qualities every free choice keeps; the climb's objective is a CTA that matches the
function's expected counters and comes within the floor's bound ([floors](../../guides/floors.md)).

<a id="component-costs"></a>A component's cost -- a byte expansion, a sum across warps, a ring's fill, a role's readout, the
state's image and moves, the launch gap -- is computed by the work function from the design against warpline's facts,
never stored as a measured price. <a id="output-write-back"></a>The output plane's write-back is HBM traffic, counted in the
carve's model and the floor alike.

## Why

Blake (2026-11-28): "the function mapping from cell to resources is basically modeling the design WRT what goes in and out
of the cta, and black boxing what happens in the cta. the hill climber has to get the cta to match what the design
expects, within whatever bounds are given on how the cta should behave internally when i am opinionated".

Blake (2026-12-01): "that should be something the floor model computes from its understanding of the kernel design against
the hardware facts"; (2026-12-02) "yes, its part of HBM traffic? we should be measuring things related to that
(atomic throughput, etc) in warpline and counting it".
