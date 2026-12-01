---
id: precision/accumulation
spec: The carried state accumulates in fp32, never a narrower format.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/_state.py"
---
## What

The fold's state, the mass, the readout's and the den's sums and the output's sum accumulate in fp32 (or an exact
integer). The stored state between calls is the page's s24 at a group exponent ([page](../state/page.md)), each written
element updated in fp32 and rounded once to its group's unit. Decay dials accumulate in fp32 as well (`1 - rate` near 1
cancels inside a narrow product). A precision change is gated before it lands by a length-scaling arm (`T` in {512, 2048,
8192}) that halts on a monotone trend, and the gate is shown capable of failing.

## Why

Blake's fp32 accumulation; its why (approved 2026-12-01): a narrower stored state is rounded again on every write, so its
error grows with the number of writes and is carried across calls for the sequence's whole life, where no per-call
reference can see it.
