# Registers

How a kernel's registers are held, budgeted and moved between roles. The rule is
[`rules/kernels/registers.md`](../rules/kernels/registers.md); fragments are [mma](mma.md).

## Budgeted per phase

A budget states each component's peak live registers (`registers`) under the allocation the design's warps a scheduler
give; `tools/life_ranges.py --budget` reads the peak live at each program point (`nvdisasm --print-life-ranges`) against
the line and reds a component past it or without one. A budget argument cites the peak live at the program point, never
the allocation. Allocation is in eights a thread against a scheduler's register partition, so the warps a scheduler a
count buys is arithmetic.

Hoisting by frequency stops at the register line: a value whose hoisting would pass a phase's line is re-derived at its
use (`ops::opaque` keeps ptxas from hoisting it back), a few instructions there instead of a register held across the
window. A re-derivation is a priced line of the budget, beside the register it saves. A spill is never the signal (the
SASS gate reds it); the line is.

## What turns registers into local memory

- A run-time index into a register array or a struct member array (a layout struct indexed by a run-time level); a
  `constexpr` helper called with a run-time argument; a capturing lambda that was not inlined (its `[&]` captures go
  through memory). Static indices only, compile-time arguments to constexpr helpers, lambdas only where inlining is
  verified, a kernel parameter captured by reference `const __grid_constant__`.
- A loop of global accesses at distinct addresses unrolled whole: every access's 64-bit address is formed ahead and held.
  Roll it over its batches (`#pragma unroll 1`), a batch's few accesses unrolled inside.
- Batches alternating two register halves chosen by a rolled loop's index: a run-time index into registers. Roll the
  outer loop in steps of two, the half an unrolled inner index.
- A role's 64-bit clock start held across its span: two registers for the whole span; store the start as it is read.

## Moving registers between roles

`setmaxnreg` moves registers between a CTA's warpgroups: one count a whole warpgroup, first in the role's branch, each
role's whole body in its own branch (whatever follows a join is compiled at the lower count). The counts sum to what the
kernel enters with, which goes by whole warpgroups. `setmaxnreg` is ignored in a kernel that states no register count at
entry: its `__launch_bounds__` states one, as the build's `-maxrregcount` does. Two counts inside one warpgroup compile
clean and hang the CTA on the device. A trade costs a couple of hundred cycles a warp, once; a state folded before a trade
is read out exactly after it.
