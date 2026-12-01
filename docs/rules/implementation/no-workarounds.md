---
id: implementation/no-workarounds
rule: A problem the kernel can solve is solved in the kernel at its root -- never a band-aid, a capability shim, a padding hack or for-now residue.
applies-to:
  - "csrc/**"
  - "fsla/**"
  - "hardware/**"
  - "measure/**"
  - "tools/**"
  - "bazel/**"
enforced-by: review: whether a fix is at the root is judgment
---
## Good

A misaligned copy is fixed by the layout that makes every copy aligned.

## Bad

Host-side padding added so the kernel never sees the shape it mishandles.
