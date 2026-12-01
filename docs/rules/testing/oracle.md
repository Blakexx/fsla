---
id: testing/oracle
rule: The fp64 oracle is the truth and the spec of what is built; it and the kernel-vs-oracle tests are protected, written plainly, and changed only by the dual run.
applies-to:
  - "fsla/ops/naive.py"
  - "fsla/routing/reference.py"
  - "tests/oracle/**"
enforced-by: review: an oracle change's dual-run record
---
Bit-identity against a previous binary is a refactor instrument, never a design constraint.

## Good

An oracle change runs the old and the new oracle on every cell and records where they differ and why.

## Bad

A second fast reference written to check a kernel; a tolerance widened to pass a new kernel.
