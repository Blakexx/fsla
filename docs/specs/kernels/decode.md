---
id: kernels/decode
spec: Decode is its own kernel, one launch a step: a sparse gather-GEMV over the state's pages, a wave of resident CTAs visiting write heads from a work queue, deposit before readout.
applies-to:
  - "csrc/fsla/src/decode/**"
  - "fsla/ops/decode.py"
  - "csrc/fsla/src/common/plan/decode_launch.h"
---
## What

At `T = 1` every tiling decision is degenerate. <a id="arm"></a>An arm is `(d_v, D, G)` (`csrc/fsla/src/decode/arms.bzl`); the widths, the
state's level order and the operand storage types are run-time addressing. Its operands are read from the bundle's own
views by the step itself; <a id="no-masks"></a>it takes no mask and no density: the step ballots its digits. One wave of resident CTAs VISITS
write heads from a work queue: a visit stages its write head's and its `G` read heads' digits, <a id="touched-set"></a>enumerates the touched set
(the union of the write and the read supports) over the state's level order as an exact mixed radix, and walks the touched
pages update-then-read -- the deposit lands before the readout reads the row, which is the semantics -- and a head's
finish writes its `G` query heads' `y` from global atomics into the head's sums. A read-only leaf pulls its record alone (its read window: its hi line and its pair's
tails, [`format.md`](../state/format.md#value-layout)), a written one its lo line too.
The step updates the state's plane in place. <a id="launch-shape"></a><a id="the-launch"></a>Its launch shape is one CTA a multiprocessor
of the warps the card's register file holds at the arm's registers a lane (`decode_threads(regs_per_sm, group)`,
`csrc/fsla/src/common/plan/decode_launch.h`: the one function the compiled plan, the launch arguments and the grid read,
so template, launch shape and layout agree): sixteen warps of up to 128 registers at `G` 1 to 4, eight of up to 255 at
`G = 8`, whose eight heads' accumulators and walk pass 128. A warp's ring is the slots the budget leaves over the CTA's
warps, so eight warps hold at least twice the slots a warp sixteen do. A measurement-only switch, `--//:decode_eight_warps` (the gate refuses
it, a binary's build record names it), builds every arm at eight warps: the 8-against-16-warps comparison at `G` 1 and 4. Its binary is held to its own declarations
(`DECODE_EIGHT_WARPS_DECLARATIONS`, `arms.bzl`: at eight warps the arms of `G` 1 and 2 and of `G` 4 at `d_v` 32 keep loads of a trip behind
another load's wait, 18 and 27 at most, and the shipped `load_in_trip` stays only at `G` 8 and `G` 4 at `d_v` 64), measured, never a shipped
arm's. The comparison runs as two perf-cell rows, `decode_step_g1` and `decode_step_g4` (`measure/floors/BUILD.bazel`), each timing the
shipped build and this one in one session, the twins' times interleaved, the eight-warps records stored at `<row>.perf_run.decode_eight_warps`
([`floors.md`](../../guides/floors.md#the-runs)).

### <a id="its-cells"></a>Its cells

The step is measured and priced on DECODE CELLS, a cell kind of their own in fsla-devtools' registry (`decode.json`):
one step's input -- the token's routing at a stated density on each level-side (`dense`, or `k<n>` live digits), its
depth, its write heads and the `G` read heads a write head, its value width -- and the state it steps from (`fresh`, the
empty state, or `carried`, a drawn one). Its work function prices a decode cell (`measure/floors/decode_step_work.py`: its
HBM, L2 and shared bytes from the page's geometry, its instructions and wavefronts from its budget, `tools/budgets/decode.json`,
each component's SASS a trip), its record names a visit's prologue, walk and finish and, inside them, each CTA barrier's
wait (a rendezvous of the CTA's warps), the walk's copies and the ring wait that learns them done, its take reads and items
computed, and the geometry's and the fences' spans (`decode_stamps.cuh`), its
timing entries run on every decode cell (`measure/subjects.py`'s `decode_step`, the cell's operands and state built by
`measure/cells/decode.py`), and its perf-cell row and floor gate are on `decode-alt-k4-256x256-carried-h4`
(`measure/floors/BUILD.bazel`). A layer cell's decoded token is the layer's (`layer_decode`), not the step's.

## Why

Blake (2026-11-24): "decode doesn't need it, once again it has its own design"; (2026-11-27) decode takes no mask, its step
ballots the digits it loads.
Blake (2026-12-02): decode gets brand-new cells, a decode cell kind in the shared registry (`G`, depth, `d_v`, the routing
and density, the state it steps from), so its work function prices it and the bench can time it. (2026-12-02) The `G = 8`
arm runs 8 warps of 255 registers: the registers a thread are a function of the arm, shared by the compiled plan and the
matcher's launch arguments so template, launch shape and layout agree; 8 against 16 warps, measured at `G` 1 and 4,
decides whether every arm moves to 8.
