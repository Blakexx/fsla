# `common/atoms/reduce.cuh` — the reductions

Mirrors `csrc/fsla/src/common/atoms/reduce.cuh`, a concern of the baseline operations ([`../ops.md`](../ops.md)): contributions into an accumulator others also add into, in global or shared memory.

- <a id="fan-in-add"></a>`fan_in_add(p, x)`: ONE contribution into an accumulator other units also contribute to,
  fire and forget. Nothing is returned, and that is the substance: a returning atomic keeps the issuing thread
  waiting, and the point of a reduction is that nothing waits. No order across contributors is defined, so a caller
  that needs a reproducible summation order needs another operation. Stated as `red.global.add.f32`, because an
  `atomicAdd` with an unused result is only sometimes lowered to a reduction; the SASS gate checks the non-returning
  form.

- <a id="red-global"></a>`red_global_add_f32`: the same with the address converted to the global window first. A
  generic `atomicAdd` on a pinned base lowers to an address-space probe, a shared-memory CAS spin and a local fallback
  beside a RETURNING atomic, whose round trip the next branch waits on (measured: 30% of a dense window's stall
  samples on those branches). `red_global_add_f32_if` is the same predicated in the instruction (`@p RED`).
- <a id="red-global-v2"></a>`red_global_add_v2_f32`: two adjacent fp32 adds in one vector reduction (sm_90's `red.global.add.v2.f32`): four lanes' pairs
  fill a 32-byte sector (unpredicated: a predicate on it compiles to a branch and a convergence region an add, the carry's readout's build), the carry's readout's adds ([`../../carry/carry_read.md`](../../carry/carry_read.md#adds)).

- <a id="or-shared-u32"></a>`or_shared_u32`: one contribution into a shared bitset, fire and forget -- the fan-in's
  contract over the bitwise monoid (no shipped caller). <a id="redsharedaddu32"></a>`red_shared_add_u32`: the same
  over the counting monoid, an arrival count whose incrementer never learns the total; `red_shared_add_f32` over fp32.

- <a id="atom-shared-add"></a>`atom_shared_add_u32`: `atom.shared.add.u32` with the old value returned -- a shared
  counter's take. Stated shared, so ptxas emits no address-space probe.

- <a id="atom-global-add-lead"></a>`atom_global_add_lead(p, v, lead)`: a global counter's take by one lane of a warp,
  its old value returned: an `atom.global.add` every lane issues, adding `v` where `lead` and 0 elsewhere, so the
  instruction is the converged warp's. The assembler aggregates the warp's lanes into one atomic behind a convergence
  region and broadcasts its value by a shuffle that waits on the round trip at once (a price,
  [`../../tools/budgets.md#prices`](../../tools/budgets.md#prices)): the decode step's ticket and its join, whose value
  is read at once anyway.

- <a id="atom-global-inc-if"></a>`atom_global_inc_if(p, limit, live, old)`: an `atom.global.inc` wrapping past `limit`,
  predicated in the instruction, its old value written into `old`'s register (kept where not `live`). An increment with a
  limit is not associative, so the assembler cannot aggregate it: it branches the lane around the atomic and nothing
  reads the value before the source does, so its round trip is waited on only where the value is read. Passing the
  register the caller carries as `old` keeps the value in it (a separate output would be a move that waits at once):
  the decode step's takes, read a block later ([`../../decode/decode_kernel.md#claim`](../../decode/decode_kernel.md#claim)).
