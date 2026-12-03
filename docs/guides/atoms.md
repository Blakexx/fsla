# The atoms

The device operations every kernel executes through, `csrc/fsla/src/common/atoms/*.cuh`, all included by
`csrc/fsla/src/common/ops.cuh`. The rule is [`rules/kernels/atoms.md`](../rules/kernels/atoms.md): each primitive wrapped
once, in its concern's atom, one primitive a job.

## Operations with contracts

Every operation is defined by WHAT THE ALGORITHM NEEDS, never by what an instruction does: "stage this tile and tell me
when it is visible", not "issue a cp.async". At the wrong level the abstraction leaks on the first new architecture -- TMA
cannot implement "issue a cp.async", but it can implement "stage this tile". A kernel names no instruction: it calls the
atoms, and a family's schedule is where its structure differs ([families](../specs/kernels/families.md)).

| atom | its concern |
|---|---|
| `address.cuh` | shared addresses, gathered and pinned bases |
| `copy.cuh` | global to shared without the issuing thread, the copies' groups and waits, the tensor copy (TMA) |
| `tensor.cuh` | the Hopper tensor step, its operands and edges, a warpgroup's registers |
| `barrier.cuh` | the CTA's and named rendezvous, the mbarrier's phases, the warp's edge, the publish fence |
| `warp.cuh` | lane votes and their readings, the warp-uniform index, the lane prefix, broadcast, exchanges and reductions (every warp intrinsic, wrapped here), the controls ptxas cannot see through |
| `memory.cuh` | shared and global accesses addressed rather than indexed, plain and predicated in the instruction |
| `reduce.cuh` | contributions into an accumulator others also add into |
| `clock.cuh` | the SM's cycle counter |
| `math.cuh` | the special-function unit's roots, reciprocals and powers, byte selects and packs, bf16 pair arithmetic, sums past a bound under one predicate |

## Facts the atoms rest on

- A GATHERED ROW'S ADDRESS is a 64-bit base formed once plus a 32-bit byte displacement zero-extended, not multiplied out:
  at element type the compiler re-derives `base + index` as a widening multiply per access. `base + index * stride` as one
  widening multiply-add (`mad.wide.u32`) is the form without a 32-bit bound. A gathered base is asserted GLOBAL: a generic
  pointer turns a reduction into an atomic read-modify-write and every gathered load into a generic one.
- A PINNED BASE is a value ptxas cannot see through: under register pressure a compiler drops a live base and recomputes
  it in the loop, the widening multiply moved rather than removed.
- SHARED ACCESSES ARE ADDRESSED, NOT INDEXED: `dst[k++]` through a typed pointer re-derives a widening multiply every
  iteration; a 32-bit shared address advanced by the element size costs one add. A store or load a lane may not need is
  predicated in the instruction (`@p STS`, `@p LDS`); an `if (live) x[i] = v` inside a step compiles to a branch and a
  convergence barrier. A read-modify-write whose store is predicated off predicates its load too.
- A FAN-IN ADD (`red.global.add.f32`) returns nothing, and that is the substance: a returning atomic keeps the issuing
  thread waiting. An `atomicAdd` with an unused result is only sometimes lowered to a reduction, and a generic `atomicAdd`
  on a pinned base lowers to an address-space probe and a returning atomic; the address is converted to the global window
  first. `red.global.add.v2.f32` fills a 32-byte sector from four lanes' pairs, unpredicated (a predicate on it compiles to
  a branch). No order across contributors is defined.
- A JOIN ACROSS CTAS is one thread's acquire-release count after the CTA's barrier (`atom_global_add_acq_rel_if`), never
  every thread's fence: the barrier orders the CTA's adds before the count's release, and the CTA's next barrier hands
  the count's acquire on to every thread (the PTX model's causality through `bar.sync`; CUTLASS's semaphore). A count
  every lane of a warp adds into, its result used, is aggregated by ptxas into a lane scan and a shuffle around the
  atomic; a count one lane takes is predicated in the instruction.
- AN ADDRESS ORDERED AFTER A HELD VALUE (`after(at, held)`, `address.cuh`) is the one ordering below the compiler
  ([ilp](ilp.md)): `at` plus `held` less itself truncated to an integer (+0 or NaN, 0 either way),
  so what is read from it issues only once `held` is. ptxas moves loads across an empty `asm volatile` and across a warp's
  barrier (`bar.warp.sync`), and issues every block's loads of a once-a-call phase at once: the carry's state load orders a
  block's facts after the largest of the block before's values, a block's loads in flight and no more.
- A CLOCK READ is ordered only by a dependency: ptxas deletes a clock read whose value is unused, so `cycles_after(after)`
  takes `after` as an input it does not use.
- `sqrt.approx.f32` is one special-function instruction; the IEEE `sqrtf` compiles to a range check and a slow-path
  subroutine whose calling convention spills a register-full body. `ex2.approx.ftz.f32` gives `2^x` within two ulps,
  `2^-inf = 0`. `rcp.approx.ftz.f32`, `rcp.approx.ftz.f64` and `rsqrt.approx.ftz.f64` are one special-function
  instruction each with no slow path: a double's approximations seed Newton steps (the carry's carve, which runs the same
  text on the host, where the division and the root are the library's). `rcp_rn_normal` is the approximation and one Newton
  step in two fused multiply-adds, the IEEE reciprocal's fast path: rounded to nearest wherever the reciprocal is normal, the
  range its caller states (the prefill's readout, whose denominator is at least the readout's eps).
- A SUM PAST A BOUND (`sum_past_least`, `sum_past_greatest`) is one compare and its adds in one `asm`, each add predicated
  in the instruction on the compare: a value's count, sum, square and running extreme cost no select and no branch.
- `prmt.b32` picks four of two words' eight bytes by a selector nibble each: an int8 operand row from four gathered words
  without shifts or masks; an fp32's top half is its bf16 truncation, one `prmt` (selector `0x7632`), which truncates where
  `pack_bf16x2` rounds to nearest even. A register array is never address-taken (one `&run[i]` puts the whole run in local
  memory).
- THE LOCKSTEP UNIT IS 32 LANES, not the MMA's unit: a warpgroup issues one MMA across 128 threads and still votes in lanes
  of 32. `threadIdx.x >> 5` is per-thread to ptxas's analysis, and a loop bounded by it is divergent, after which every
  shuffle is fenced and outlined; `uniform_warp` gives the warp's index as a value ptxas knows is warp-uniform.
- `opaque(v)` makes a value opaque at one use (a `mov` in an `asm volatile`), so nothing derived from it is computed before
  it or shared with another use: an offset is formed where it is used instead of a register held across the window.
- AN MBARRIER completes a phase at `count` arrivals and flips its parity; a thread's own arrive releases its prior shared
  stores and a wait acquires. A copy-landed arrive (`cp.async.mbarrier.arrive.noinc`) does not raise the pending count and
  releases no plain store: a word stored beside the copies goes behind a plain arrive. A role with nothing to do until
  another arrives waits by `try_wait`, which may suspend; a `test_wait` loop issues every trip. A named barrier
  (`rendezvous_group(id, n)`, sixteen on sm_90, id 0 the CTA's) hands one role's stores to another: an arrive synchronizes
  with the sync on the same barrier.
- AN ASYNCHRONOUS COPY's group is every copy since the last commit; a wait means the issuing thread's groups landed, and
  CTA-wide visibility needs a following rendezvous. A predicated copy zero-fills a dead quantum and reads nothing, so a
  partial tile is the same code as a full one; a run shorter than 16 bytes is one access, never a padded 16-byte one.
- A TENSOR STEP'S SHARED OPERAND is the instruction's 64-bit descriptor: the tile's first 16-byte line and two offsets in
  lines, K-major or M|N-major as the step's form says. An operand of 16 rows, each one K entry's 64 values in 128
  contiguous bytes (a token's value line as it lies in global memory), is read through the descriptor's 128-byte swizzle
  (piece `j` of a row at `j ^ ((row >> 7) & 7)`), and starts on a 1,024-byte boundary; a step computes from such rows what
  it computes from bricks, in the same cycles. A row of 32 values, 64 bytes, is read through the 64-byte swizzle the same way
  (piece `j` at `j ^ ((row >> 7) & 3)`, an 8-row group 512 bytes): `RowsForm<32>`.
