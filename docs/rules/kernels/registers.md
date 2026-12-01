---
id: kernels/registers
rule: Register-resident state is fragments indexed at compile time, and registers are budgeted per phase.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: the library's SASS gate (local memory, a stack frame); review: a nest's body count
guide: docs/guides/registers.md
---
## Good

A static_for nest over m-tiles x n-tiles x k-steps, its body count stated as a function of the arm.

## Bad

A loop indexing a register array by a run-time level; a nest unrolled per leaf.
