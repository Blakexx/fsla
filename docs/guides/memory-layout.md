# Shared-memory layout and staging

How a shared-memory tile gets its layout, and when a value goes through shared memory at all. The rule is
[`rules/kernels/memory-layout.md`](../rules/kernels/memory-layout.md); conflicts are [bank conflicts](bank-conflicts.md).

## Copy atoms, swizzles by composition, transposition as a layout

- A matrix load (`ldmatrix`, both variants) is a declared copy atom, its architecture's form chosen at the atom, never
  inline PTX at a call site (FlashAttention-2's `kernel_traits.h`: `SM75_U32x4_LDSM_N`, `SM75_U16x8_LDSM_T`).
- The transposed atom feeds V as the B operand with no transpose pass; the copy's and the MMA's thread mappings are
  derived from the same tiled MMA (`make_tiled_copy_B(..., tiled_mma)`), so they cannot drift.
- A conflict-free layout is a swizzle composed with a small atom and tiled to shape (`composition(Swizzle<kSwizzle,3,3>{},
  Layout<Shape<_8, kBlockKSmem>>)`), the swizzle parameter derived from the row width. A transposed view is a
  composition of the same layout -- zero data movement.

Every shared tile has a named layout with its swizzle derived from its access pattern (its writers' and readers'), and a
round-trip test proving it bit-exact and conflict-free. Changing an access pattern re-derives the swizzle and re-runs the
test. The layout is the kernel's: its tenants are sized at compile time from the card's budget through the kernel's one
layout function, which the launch reads too ([`rules/kernels/facts-in-template.md`](../rules/kernels/facts-in-template.md)).

## Data stays in registers unless something stages it

Shared memory is a pipe a kernel can bind on, so nothing passes through it without a reason. A value is staged in shared
memory only when:

1. other warps read it (a stream's stage, a panel);
2. it must be rearranged on the way (a transpose or relayout an MMA operand needs);
3. it must be buffered beyond what the warp's registers hold (a ring deep enough to cover a stream's latency); or
4. the MMA reads it from shared memory (wgmma's B operand, by descriptor).

Otherwise it stays in the registers that produce and consume it (wgmma's A operand where it is the warp's own
accumulators: [mma](mma.md#an-accumulator-becomes-the-next-operand-by-relayout)).

## Global rows into shared memory

- Contiguous global rows: an asynchronous copy (`cp.async.cg`, or TMA on Hopper).
- Scattered rows, each its own request: warps' own loads, 16 bytes a lane and four rows an instruction, then stores; the
  bulk copy engine, one request a row, is several times slower a row.
- A warp's copy tasks are contiguous in memory across its lanes (one request a copy otherwise); coalescing is read from
  `l1tex__t_requests` per sector, not assumed.
- A stream's per-step scalars ride the stage copy in the record, read lane-ready; a pad in a stream is not copied when its
  zero coefficient cancels the stale row.
