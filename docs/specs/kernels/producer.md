---
id: kernels/producer
spec: The producer is one launch a call from a stretch of tokens to the bundle -- every level's projection, its exact solve, its unit-max rows, the write gain and the values -- with or without a gradient.
applies-to:
  - "csrc/fsla/src/produce/**"
  - "fsla/ops/produce.py"
---
## What

ONE LAUNCH (`produce_forward`, `csrc/fsla/src/produce/produce.cu`), compiled from the layer's declared `Routing` so every
width, kind and offset is a run-time field. <a id="aligned"></a>IT WRITES THE ALIGNED TOPOLOGY ([two topologies](../state/format.md#two-topologies)): a level of
any logical width from 1 to 256 is projected and solved at that width (`solve.cuh`'s `pad` sets its columns from there to
the width class, so no threshold counts them and no exponent sums them, and each solves to a zero digit) and written at
its aligned width, its width class -- every 16-digit block and every mask column of it; the density counts the live digits over the
aligned width (a level with no mask is its logical width's digits live of it) and the family is one instantiation a (lo plane, CTAs an SM) pair. Its CTA is a
sequence's 128-token tile and a write head: two math warpgroups of `wgmma` m64nNk16 over a TMA-fed FULL/EMPTY ring of
mbarriers (its depth from the card's budget), a loader warpgroup whose registers are traded to the math warpgroups by
`setmaxnreg`, the job table a `__grid_constant__` plan, a ticket joining the density. It writes each plane in the layout its
readers want (the rows tile-major, the scales head-major, the values token-major), the masks and the density beside them.
With a gradient on it also writes the lo plane ([lo plane](../precision/lo-plane.md)). The torch composition behind the
same call (`fsla.ops.produce.produce_prefill`, `produce_decode`) is the fp64 reference.

<a id="solve-method"></a>THE SOLVE'S METHOD is a free axis -- Newton, Halley, bisection, a sorted or bracketed hybrid, packed
half precision -- chosen by measured speed and held to the producer's accuracy against the fp64 oracle; it has its own
floor, its instruction count from the design over the issue rate. <a id="decode-grid"></a>At decode's small write-head counts
the producer's grid underfills the card, and that is accepted; a split of its reduction is opened only by a decode
measurement showing the producer binding the step.

<a id="the-solve"></a>THE SOLVE'S PASS CAP IS ITS PRECISION DIAL (16 today): a row the cap ends keeps its last bound, a valid bound near tau but not exact, with no refusal.

## Owed

- THE SOLVE'S PASSES ON A CARD. The floor (`measure/floors/produce_work.py`) prices the solve's issue from the passes its host
  model (`measure/floors/produce_solve.py`: the jump in numpy, each warp its slowest row's passes) gives on the floor cell's
  logits as the host draws them; the device's check of each row's pass against the solve body on the device's draw
  (`tests/unit/test_produce_solve_device.py`) is owed to an H100: `bazel test //tests:unit_cuda
  --test_filter=test_produce_solve_device`.
- THE SOLVE'S AND THE EPILOGUE'S OVERLAP, the owner's question. They run alone today (both math warpgroups solve, then store,
  at once, the tensor pipe idle), and the floor declares them serial. An overlapped form fits the registers: the two math
  warpgroups out of phase (FlashAttention 3's ping-pong), one's solve and epilogue under the other's steps, each holding one
  job's accumulators (128 at the 256 class) and peaking at the solve's 232 as now. Its cost is the ring: each stage is read by
  the two warpgroups a solve apart, so it lives a job's steps longer, and the H100's 4 stages of 51,200 bytes are one level
  job's at hidden 256. The form a warpgroup's own next job's steps under its solve needs two jobs' accumulators (256 at the
  256 class) and does not fit.

## Why

Blake (2026-11-27): one fused forward for inference and training; (2026-11-13) the order of a plane's bytes follows its
readers' measured access.

Blake (2026-11-28): "i dont really care about the method as long as its fast and relatively precise"; (2026-11-27) the decode
producer's underfilled grid, accepted; (2026-12-02) "valid bound near τ, but not exact" is fine, "that can be our precision dial, and today its just 16".
