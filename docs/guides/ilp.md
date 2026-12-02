# Instruction-level parallelism and the shape of a step

What ptxas does to a step's source, and the source shapes that keep a step one scheduled block with its latencies
hidden. The rules are [`rules/kernels/mma.md`](../rules/kernels/mma.md) and
[`rules/kernels/instruction-budget.md`](../rules/kernels/instruction-budget.md). Each compiler fact here was read off
SASS; a new toolkit or architecture re-reads it from its own build (`bazel build //csrc/fsla:<unit>_sass`).

## The compiler's scheduling

1. THE EMITTED DISTANCE IS THE LATENCY BUDGET. ptxas sets an instruction's stall count to the producer's latency minus
   the instructions it placed between producer and first consumer (Huerta et al. 2025, section 4), so a dependence is
   hidden only by what sits between its ends in the SASS, never by anything in the source.
2. ORDER BY DEPENDENCY. There is no scheduling knob (nvcc's guide) and no supported ordering; the one
   sanctioned device is a data dependency, one primitive in a common header (`ops::after`, [atoms](atoms.md)). No fence for ordering (it orders memory
   operations and costs run time), no clock trick; `asm volatile` orders nothing below ptxas.
3. LOADS FIRST, ALL OF THEM, THEN THE ARITHMETIC ON THEM. The canonical hand schedule spaces the loads and pushes the
   stores down (Gray's SGEMM); a good attention kernel keeps about eight instructions between an `ldmatrix` and its
   consumer, a bad one one or two, the cause being register pressure.
4. REGISTERS ARE THE PIPELINING BUDGET. Allocation is in eights a thread against a scheduler's register partition, so
   the warps a scheduler a count buys is arithmetic; a component states its live-register cost.
5. CONTROL BITS ARE THE COMPILER'S. ptxas schedules the interleave itself; nothing below ptxas is patched unless a
   reading shows the order right and only the bits wrong, and then as a measured artifact under the same gate.
6. A KERNEL'S SASS DEPENDS ON ITS TRANSLATION-UNIT NEIGHBOURS: byte-identity is a claim about a partition, not a body;
   one arm a unit makes each body canonical.

## A step is one block

A step's body is one basic block: ptxas schedules within a block and does not speculate a memory operation, so
`in ? load : 0`, `if (lane) atomic` and a predicated atomic in inline assembly each compile to a branch with a
convergence barrier, and a run-time `switch` selecting register-resident state, or an `if` around a prefetch, splits the
block between the next step's loads and this step's MMAs.

1. No branch between a stage's prefetch and its MMAs, nor around its adds. A padded entry is made safe -- its slot a
   real row, its value masked to zero -- never skipped by a branch.
2. A lane-conditional side effect is a masked value: never an `if` around a load, store or atomic, and never a
   predicated memory operation (ptxas turns those into branches too).
3. Register-resident state is indexed only at compile time: the loop over the indexing dimension is unrolled; never a
   run-time `switch` to select registers.
4. A register ring of depth D lives at fixed registers: its stages are unrolled by D (or the whole sequence, when its
   length is compile-time); never rotated by copies in a rolled loop.
5. The outer dynamic loop is `#pragma unroll 1` and its body is the unrolled stages: a remainder is padded to the ring
   period with a masked step, or peeled outside the steady-state block.
6. An interleave is a property of the SASS: read it there, never from the source.

The library's SASS gate refuses a convergence barrier or a forward conditional branch in the innermost loop that issues
MMAs, on every function of every build ([ptxas signatures](ptxas-signatures.md#a-branch-inside-a-step)).

## Decide coarsely, burst statically

A phase that issues MMAs is split in the source into a DECIDE tier (everything data-dependent, run at a boundary into a
list and a count) and a BURST tier (a counted loop over the list with no vote, wait or data branch inside it). On Hopper
the split is the hardware's -- asynchronous `wgmma`, TMA and mbarriers: producer warps decide and stage, a consumer
warpgroup issues. Sparsity is a shorter list, never a skip; a decision needed mid-way is two loops with the decision
between them; the list is built by the lanes at once, never by a serial scan. `tools/lint/burst_tier.py` holds the
source side: a function marked `//: @burst` holds no vote, warp sync, shared-memory barrier, rendezvous, `while`,
non-`constexpr` `if` or `#pragma unroll 1`. Precedent: CUTLASS's tile scheduler against its collective mainloop;
FlashAttention-2's unrolled, branch-free KV loop with masking by predication; ThunderKittens' producer and consumer
warpgroups.

## What ptxas adds, prevented at the source

- A lane's constants are held in registers (an empty `asm volatile`, the value in and out); ptxas otherwise re-derives
  them from `S2R` at every use.
- Every branch on loaded data is a vote (`__any_sync`), so ptxas sees it warp-uniform and puts no convergence barrier
  around the collectives it guards; a loop whose trip count is data is bottom-tested on a vote, its entry test outside.
- A prefetch is issued unconditionally into a pad past the last window, never under a guard; data a few lanes need
  travels inside what every lane copies.
- Inside any loop, no loop sits inside a lane-divergent region and no exit tests a value read from shared memory without
  a vote: ptxas then cannot prove the warp converged at the enclosing back-edge, and every collective of the body
  compiles guarded.
- An address is a base plus a compile-time offset: the base computed once at its level, each access an immediate or one
  add; a swizzle folded into the base or applied by one XOR with a lane constant. Padding is routed by a base, once: a
  pad token's base is the lane's dummy row.
- An fp32-to-integer conversion is one FFMA adding 1.5 x 2^23 (the rounded integer in the low bits), a pair packed by
  one PRMT; a conversion-unit instruction in a step is declared (`step_conversion`) where a measurement on the card
  puts it ahead of the float-pipe form.
- One large body instantiated for several variants is outlined into a subroutine and spills; one body with the variant
  a run-time value, its register chosen by a select (`hsel ? y[j][2] : y[j][0]`, never an index), stays one copy.
