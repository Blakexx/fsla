---
id: kernels/process
rule: A kernel's first pass implements Blake's approved design and these rules, never a design pick of its own and never a form known to be slow; then it is hill-climbed with warpline to its floor.
applies-to:
  - "csrc/fsla/src/**"
enforced-by: review: whether a choice is the design's is read against the kernel's spec
guide: docs/guides/building-with-warpline.md
---
Occupancy, warp counts, specialization, tiling and register splits are design picks, stated in the kernel's spec. The hill climb reads each change in the kernel's stamped run against warpline's floor until the floor is reached.

## Good

The kernel is built to its spec's launch shape and roles; an optimization beyond them is taken in the first pass only by priority and return, the rest noted for the hill climb.

## Bad

An agent changes a kernel's warp count and occupancy because it measured faster, without the design changing.
