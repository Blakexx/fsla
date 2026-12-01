---
id: semantics/factored-representation
spec: Per-leaf objects are kept as their per-level factors and expanded only where they are used, never written to memory.
applies-to:
  - "csrc/fsla/src/**"
  - "fsla/ops/**"
---
## What

Every per-leaf quantity is a product over levels of a per-digit quantity (`W`, `R`, `rate`; a leaf's digit is a pure
function of its index). What is stored is the `sum_l B_l` factors; the `prod_l B_l` expansion -- a routing matrix, a
support bitmap, a schedule -- exists only inside the consumer that needs it, in registers or shared memory, for as long as
one tile takes.

## Why

Blake (approved 2026-12-01): "Never write a tokens-by-leaves object to memory: keep the per-level factors and expand them
where they're used."
