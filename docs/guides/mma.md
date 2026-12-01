# Tensor steps: fragments, relayout, step width

How register-resident MMA state is held and handed on. The rule is [`rules/kernels/mma.md`](../rules/kernels/mma.md);
the register side is [registers](registers.md). References are the local copies of FlashAttention, CUTLASS and
ThunderKittens.

## Register state is fragments

The tensor core's unit in registers is the fragment: one MMA tile spread across a warp's (or warpgroup's) lanes in a
fixed thread-to-value layout. Anything held in registers across a loop is a stack of fragments, addressed by fragment
modes -- never by element, never by leaf.

- FlashAttention-2 allocates the accumulator as a fragment shaped by the tiled MMA and keeps it across the whole K loop
  (`flash_fwd_kernel.h`, `partition_fragment_C(tiled_mma, ...)`); its only inner loop is over a fragment mode
  (`utils.h`, `for (i < size<2>(tCrA)) ... cute::gemm(...)`), and softmax touches the accumulator through fragment modes
  only.
- CuTe states the principle: an MMA atom is three thread-value layouts (`media/docs/cpp/cute/0t_mma_atom.md`); per-thread
  views fall out of the layout (`include/cute/atom/mma_atom.hpp`).
- ThunderKittens makes it a type: a register tile is a 2-D array of MMA-shaped base tiles (`include/types/register/rt.cuh`),
  and user code never writes element loops.

A `static_for` or `#pragma unroll` nest over register-resident state iterates fragments (m-tiles x n-tiles x k-steps),
with any finer index (leaf to slot, channel to row) folded into constexpr address math. The nest's body count is stated
as a function of the arm in the code's declaration block and is O(fragments): a nest unrolled per leaf x atom x channel
group reaches thousands of bodies, an hour's compile and a compiler out of memory.

## An accumulator becomes the next operand by relayout

Where one GEMM's fp32 accumulator is the next GEMM's A operand in the same warpgroup, it becomes it by reinterpreting its
layout in place and narrowing the type -- no store, no shuffle (FlashAttention-2's
`convert_layout_acc_Aregs<TiledMma>(rP.layout())` into `gemm_rs`; FlashAttention-3's
`hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`, with an explicit register permute for fp8). wgmma's `m64nN` accumulator is
already its register operand A's layout, so the narrowing is one instruction a bf16 pair with no relayout.

Where the next GEMM is another role's, the accumulator is narrowed as it is stored to shared memory and the other role
reads it there through the step's descriptor; it is never moved between roles in registers. A store published for
another warpgroup's step picks the tile's major so a 16-byte line is one thread's own values, packed by `PRMT` (K-major
for a fold's accumulators): four stores a thread a tile group, where a line of eight lanes' values costs eight 2-byte
stores.

## Step width and grouping

A tensor step is never wider than 64 columns: a wgmma step's shape pins its accumulator's registers, and past 64 columns
a wider step buys no tensor time on the H100 (`//:wgmma_width` refuses a wider one in the source).

- Several asynchronous steps with register operands: every step's operand in its own registers, all written before the
  group's first step. A register written between two steps that read it makes the later wait out the earlier (the steps
  serialize); too few registers for the sets serializes them all (ptxas's C7512).
- An accumulator's first step of a trip writes it whole (its add flag off); nothing is cleared. A cleared accumulator
  inside a role's branch serializes the steps that follow (C7520).
- Two register sets reused (depth 2) is the default ring for a digit's steps, one commit group each; deeper rings only
  where no other role can use the registers they hold.
