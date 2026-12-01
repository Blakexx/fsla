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

## Why

Blake (2026-11-28): "the function mapping from cell to resources is basically modeling the design WRT what goes in and out
of the cta, and black boxing what happens in the cta. the hill climber has to get the cta to match what the design
expects, within whatever bounds are given on how the cta should behave internally when i am opinionated".
