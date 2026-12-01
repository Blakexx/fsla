---
id: kernels/producer
spec: The producer is one launch a call from a stretch of tokens to the bundle -- every level's projection, its exact solve, its unit-max rows, the write gain and the values -- with or without a gradient.
applies-to:
  - "csrc/fsla/src/produce/**"
  - "fsla/ops/produce.py"
---
## What

ONE LAUNCH (`produce_forward`, `csrc/fsla/src/produce/produce.cu`), compiled from the layer's declared `Routing` so every
width, kind and offset is a run-time field and the family is one instantiation a (lo plane, CTAs an SM) pair. Its CTA is a
sequence's 128-token tile and a write head: two math warpgroups of `wgmma` m64nNk16 over a TMA-fed FULL/EMPTY ring of
mbarriers (its depth from the card's budget), a loader warpgroup whose registers are traded to the math warpgroups by
`setmaxnreg`, the job table a `__grid_constant__` plan, a ticket joining the density. It writes each plane in the layout its
readers want (the rows tile-major, the scales head-major, the values token-major), the masks and the density beside them.
With a gradient on it also writes the lo plane ([lo plane](../precision/lo-plane.md)). The torch composition behind the
same call (`fsla.ops.produce.produce_prefill`, `produce_decode`) is the fp64 reference.

## Why

Blake (2026-11-27): one fused forward for inference and training; (2026-11-13) the order of a plane's bytes follows its
readers' measured access.
