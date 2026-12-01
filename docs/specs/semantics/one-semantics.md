---
id: semantics/one-semantics
spec: One reference defines the output on every GPU; a port changes instructions, never the math.
applies-to:
  - "fsla/ops/naive.py"
  - "csrc/fsla/src/common/atoms/**"
  - "tests/oracle/**"
---
## What

What the oracle defines is the same on every architecture. A primitive's body may differ by instruction (an atom, where
it is defined) or by structure (a family's schedule, [families](../kernels/families.md)), and every form is gated against
the same fp64 reference.

## Why

Blake (approved 2026-12-01): "One reference defines the output on every GPU: a port changes instructions, never the
math."
