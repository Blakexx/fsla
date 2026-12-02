---
id: kernels/registers
rule: Register-resident state is fragments indexed at compile time, and registers are budgeted per phase.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: the library's SASS gate (local memory, a stack frame), //:ratchet_gate_gaps (shipped_arm_keeps_local_memory: a declaration of either in a shipped arm); review: a nest's body count
guide: docs/guides/registers.md
---
## Good

A static_for nest over m-tiles x n-tiles x k-steps, its body count stated as a function of the arm.

## Bad

A loop indexing a register array by a run-time level; a nest unrolled per leaf.

## Under pressure

A role over its register budget is fitted first by reordering its loops and by uniform switches, then by registers saved
from its other phases, and only then by moving state to shared memory.

Blake (2026-11-25): "If we hit register issues we should first try loop re ordering, uniform switches, etc and then try
seeing if we can save registers from other phases, before going to smem".
